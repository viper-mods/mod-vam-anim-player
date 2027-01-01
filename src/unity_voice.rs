//! Pure-Rust `#![no_std]` UnityFS AssetBundle (`.voicebundle`) & FMOD `FSB5` audio extractor
//! for Virt-A-Mate `VAMMoan` (e.g. `hazmhox.vammoan.25.var`) voice packs!
//!
//! - Unpacks Unity `UnityFS` v6/v7 bundles with `None`, `LZ4`/`LZ4HC`, and `LZMA` compression.
//! - Indexes `CAB-*` SerializedFiles to recover `AudioClip` names even when `FSB5` omits its
//!   name table, and parses `voice.jsondb` category hints when present.
//! - Reconstructs FMOD `FSB5` Vorbis (`format = 15`) streams into standard Ogg Vorbis (`.ogg`)
//!   using the public FMOD Vorbis setup-header lookup table (derived from `fsbex 0.3.0` /
//!   `vgmstream`, MIT/Apache-2.0, stored compressed in `fmod_vorbis_headers.deflate`), wraps
//!   `FSB5` PCM (`1..=5`) as `.wav`, and passes `FSB5` MPEG (`11`) directly as `.mp3`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use lzma_rust2::{LzmaReader, Read as LzmaRead};

/// Compressed binary table of all 161 standard FMOD Vorbis setup headers (`MIT OR Apache-2.0`,
/// derived from `fsbex 0.3.0` / `vgmstream`), sorted ascending by `crc32: u32`.
static FMOD_VORBIS_HEADERS_DEFLATE: &[u8] = include_bytes!("fmod_vorbis_headers.deflate");

const MAX_UNITYFS_UNCOMP_BYTES: usize = 192 * 1024 * 1024;
const MAX_SINGLE_BLOCK_BYTES: usize = 64 * 1024 * 1024;
const FSB5_SAMPLE_RATES: [u32; 11] = [
    4000, 8000, 11000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 96000,
];

/// Inflated FMOD Vorbis setup-header lookup table (`(crc32, setup_header_bytes)` sorted by `crc32`).
pub struct FmodVorbisTable {
    entries: Vec<(u32, Vec<u8>)>,
}

impl FmodVorbisTable {
    pub fn load() -> Option<Self> {
        let raw = miniz_oxide::inflate::decompress_to_vec(FMOD_VORBIS_HEADERS_DEFLATE).ok()?;
        if raw.len() < 4 {
            return None;
        }
        let count = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let mut entries = Vec::with_capacity(count.min(512));
        let mut pos = 4usize;
        for _ in 0..count {
            if pos + 8 > raw.len() {
                break;
            }
            let crc = u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]);
            let len =
                u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
            pos += 8;
            if pos + len > raw.len() {
                break;
            }
            entries.push((crc, raw[pos..pos + len].to_vec()));
            pos += len;
        }
        Some(Self { entries })
    }

    pub fn lookup(&self, crc32: u32) -> Option<&[u8]> {
        self.entries
            .binary_search_by_key(&crc32, |&(c, _)| c)
            .ok()
            .map(|i| self.entries[i].1.as_slice())
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

// =================================================================================================
// 1. Pure-Rust LZ4 Block & Unity LZMA1 Decompressors
// =================================================================================================

/// Pure-Rust LZ4 / LZ4HC raw block decompressor with strict bounds validation.
pub fn decompress_lz4_block(src: &[u8], expected_uncomp: usize) -> Option<Vec<u8>> {
    if expected_uncomp > MAX_SINGLE_BLOCK_BYTES {
        return None;
    }
    let mut out = Vec::with_capacity(expected_uncomp);
    let mut i = 0usize;
    while i < src.len() {
        let token = src[i];
        i += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                if i >= src.len() {
                    return None;
                }
                let b = src[i] as usize;
                i += 1;
                lit_len = lit_len.checked_add(b)?;
                if b != 255 {
                    break;
                }
            }
        }
        if i.checked_add(lit_len)? > src.len() || out.len().checked_add(lit_len)? > expected_uncomp {
            return None;
        }
        out.extend_from_slice(&src[i..i + lit_len]);
        i += lit_len;

        if i >= src.len() {
            break;
        }
        if i + 2 > src.len() {
            return None;
        }
        let offset = u16::from_le_bytes([src[i], src[i + 1]]) as usize;
        i += 2;
        if offset == 0 || offset > out.len() {
            return None;
        }

        let mut match_len = ((token & 0x0F) as usize) + 4;
        if (token & 0x0F) == 15 {
            loop {
                if i >= src.len() {
                    return None;
                }
                let b = src[i] as usize;
                i += 1;
                match_len = match_len.checked_add(b)?;
                if b != 255 {
                    break;
                }
            }
        }
        if out.len().checked_add(match_len)? > expected_uncomp {
            return None;
        }
        for _ in 0..match_len {
            let b = out[out.len() - offset];
            out.push(b);
        }
    }
    if out.len() == expected_uncomp {
        Some(out)
    } else {
        None
    }
}

/// Decompresses a UnityFS LZMA1 block (5-byte `[props: u8, dict_size: u32 LE]` header followed by
/// raw LZMA stream, uncompressed size provided by the UnityFS block table).
pub fn decompress_lzma_unity(src: &[u8], expected_uncomp: usize) -> Option<Vec<u8>> {
    if src.len() < 5 || expected_uncomp > MAX_SINGLE_BLOCK_BYTES {
        return None;
    }
    let props = src[0];
    let dict_size = u32::from_le_bytes([src[1], src[2], src[3], src[4]]);
    // Guard against absurd dict_size allocating > 64 MB on corrupt input.
    if dict_size > 64 * 1024 * 1024 {
        return None;
    }
    let mut reader =
        LzmaReader::new_with_props(&src[5..], expected_uncomp as u64, props, dict_size, None).ok()?;
    let mut out = Vec::with_capacity(expected_uncomp);
    let mut buf = [0u8; 4096];
    while out.len() < expected_uncomp {
        let want = (expected_uncomp - out.len()).min(buf.len());
        match reader.read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(_) => return None,
        }
    }
    (out.len() == expected_uncomp).then_some(out)
}

fn decompress_unity_chunk(comp_type: u8, src: &[u8], uncomp_size: usize) -> Option<Vec<u8>> {
    match comp_type {
        0 => (src.len() >= uncomp_size).then(|| src[..uncomp_size].to_vec()),
        1 => decompress_lzma_unity(src, uncomp_size),
        2 | 3 => decompress_lz4_block(src, uncomp_size),
        _ => None,
    }
}

// =================================================================================================
// 2. UnityFS v6/v7 AssetBundle Unpacker
// =================================================================================================

#[inline]
fn rd_be_u16(b: &[u8], p: &mut usize) -> Option<u16> {
    if *p + 2 > b.len() {
        return None;
    }
    let v = u16::from_be_bytes([b[*p], b[*p + 1]]);
    *p += 2;
    Some(v)
}

#[inline]
fn rd_be_u32(b: &[u8], p: &mut usize) -> Option<u32> {
    if *p + 4 > b.len() {
        return None;
    }
    let v = u32::from_be_bytes([b[*p], b[*p + 1], b[*p + 2], b[*p + 3]]);
    *p += 4;
    Some(v)
}

#[inline]
fn rd_be_u64(b: &[u8], p: &mut usize) -> Option<u64> {
    if *p + 8 > b.len() {
        return None;
    }
    let v = u64::from_be_bytes([
        b[*p],
        b[*p + 1],
        b[*p + 2],
        b[*p + 3],
        b[*p + 4],
        b[*p + 5],
        b[*p + 6],
        b[*p + 7],
    ]);
    *p += 8;
    Some(v)
}

fn rd_cstr(b: &[u8], p: &mut usize) -> Option<String> {
    let start = *p;
    while *p < b.len() && b[*p] != 0 {
        *p += 1;
    }
    if *p >= b.len() {
        return None;
    }
    let s = core::str::from_utf8(&b[start..*p]).ok()?.into();
    *p += 1;
    Some(s)
}

/// Unpacks a `UnityFS` AssetBundle (`.voicebundle` / `.assetbundle`) into `(node_path, bytes)`!
pub fn unpack_unityfs(data: &[u8]) -> Option<Vec<(String, Vec<u8>)>> {
    if !data.starts_with(b"UnityFS\0") {
        return None;
    }
    let mut p = 0usize;
    let _sig = rd_cstr(data, &mut p)?;
    let version = rd_be_u32(data, &mut p)?;
    let _unity_ver = rd_cstr(data, &mut p)?;
    let _unity_rev = rd_cstr(data, &mut p)?;
    let _total_size = rd_be_u64(data, &mut p)?;
    let comp_info_size = rd_be_u32(data, &mut p)? as usize;
    let uncomp_info_size = rd_be_u32(data, &mut p)? as usize;
    let flags = rd_be_u32(data, &mut p)?;

    if version >= 7 {
        p = (p + 15) & !15;
    }

    let info_comp_type = (flags & 0x3F) as u8;
    let info_at_end = (flags & 0x80) != 0;
    let align_after_info = (flags & 0x200) != 0;

    let (info_raw, blocks_start) = if info_at_end {
        if comp_info_size > data.len() || p > data.len() - comp_info_size {
            return None;
        }
        (&data[data.len() - comp_info_size..], p)
    } else {
        if p + comp_info_size > data.len() {
            return None;
        }
        let mut bs = p + comp_info_size;
        if align_after_info {
            bs = (bs + 15) & !15;
        }
        (&data[p..p + comp_info_size], bs)
    };

    let info = decompress_unity_chunk(info_comp_type, info_raw, uncomp_info_size)?;
    let mut ip = 16usize; // skip 16-byte uncompressedDataHash
    if ip > info.len() {
        return None;
    }
    let block_count = rd_be_u32(&info, &mut ip)? as usize;
    if block_count == 0 || block_count > 65_536 {
        return None;
    }
    let mut blocks = Vec::with_capacity(block_count);
    let mut total_uncomp = 0usize;
    for _ in 0..block_count {
        let usz = rd_be_u32(&info, &mut ip)? as usize;
        let csz = rd_be_u32(&info, &mut ip)? as usize;
        let bflags = rd_be_u16(&info, &mut ip)?;
        total_uncomp = total_uncomp.checked_add(usz)?;
        if total_uncomp > MAX_UNITYFS_UNCOMP_BYTES {
            return None;
        }
        blocks.push((usz, csz, (bflags & 0x3F) as u8));
    }

    let node_count = rd_be_u32(&info, &mut ip)? as usize;
    if node_count == 0 || node_count > 4096 {
        return None;
    }
    let mut nodes = Vec::with_capacity(node_count);
    for _ in 0..node_count {
        let off = rd_be_u64(&info, &mut ip)? as usize;
        let sz = rd_be_u64(&info, &mut ip)? as usize;
        let _nflags = rd_be_u32(&info, &mut ip)?;
        let path = rd_cstr(&info, &mut ip)?;
        nodes.push((off, sz, path));
    }

    // Decompress all storage blocks into one contiguous virtual archive stream.
    let mut stream = Vec::with_capacity(total_uncomp);
    let mut bp = blocks_start;
    let blocks_end = if info_at_end {
        data.len().saturating_sub(comp_info_size)
    } else {
        data.len()
    };
    for (usz, csz, ctype) in blocks {
        if bp.checked_add(csz)? > blocks_end {
            return None;
        }
        let dec = decompress_unity_chunk(ctype, &data[bp..bp + csz], usz)?;
        stream.extend_from_slice(&dec);
        bp += csz;
    }

    let mut out = Vec::with_capacity(nodes.len());
    for (off, sz, path) in nodes {
        if let Some(end) = off.checked_add(sz) {
            if end <= stream.len() {
                out.push((path, stream[off..end].to_vec()));
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

// =================================================================================================
// 3. `CAB-*` AudioClip Resource Name Indexer, Persona Classifier & `voice.jsondb` Hint Parser
// =================================================================================================

/// High-level persona voice type so default auto-selection ALWAYS picks a single natural Female
/// voice (never mixing Male `m-*` or Robot/Synthetic voices into Lucia's vocal pool!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PersonaKind {
    Female,
    Male,
    Robot,
    SharedSfx,
}

impl PersonaKind {
    pub const fn short_tag(self) -> &'static str {
        match self {
            Self::Female => "F",
            Self::Male => "M",
            Self::Robot => "FX",
            Self::SharedSfx => "SFX",
        }
    }

    pub const fn sort_rank(self) -> u8 {
        match self {
            Self::Female => 0,
            Self::Male => 1,
            Self::Robot => 2,
            Self::SharedSfx => 3,
        }
    }
}

/// Parsed metadata hint from VAMMoan `voice.jsondb` / `voices.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceHint {
    pub stem: String,
    pub category: String,
    pub persona: String,
}

fn contains_ascii_word(haystack_lo: &str, word: &str) -> bool {
    let hb = haystack_lo.as_bytes();
    let wb = word.as_bytes();
    if wb.is_empty() || wb.len() > hb.len() {
        return false;
    }
    let mut i = 0usize;
    while i + wb.len() <= hb.len() {
        if &hb[i..i + wb.len()] == wb {
            let left_ok = i == 0 || !hb[i - 1].is_ascii_alphanumeric();
            let right_ok = i + wb.len() == hb.len() || !hb[i + wb.len()].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Returns `true` when a clip stem or path denotes non-vocal slap/spank/squish SFX
/// (`psl*`, `spk*`, `sq*`/`sqp*`, slap/spank/fap/wet/impact — carefully excluding shared
/// blowjob/kissing clips inside `assets/vammoan2/_sfx/` like `f_bj_0_36.ogg` or `f-k0-05.ogg`!).
pub fn is_sfx_clip_path(path_or_name: &str) -> bool {
    let l = path_or_name.replace('\\', "/").to_ascii_lowercase();
    let stem = stem_lower(&l);
    let sb = stem.as_bytes();
    // Shared oral / kissing clips inside `/_sfx/` are NOT slap/squish!
    let is_oral_or_kiss_stem = stem.starts_with("f_bj")
        || stem.starts_with("f-bj")
        || stem.starts_with("m_bj")
        || stem.starts_with("m-bj")
        || stem.starts_with("bj")
        || stem.starts_with("f_k")
        || stem.starts_with("f-k")
        || stem.starts_with("m_k")
        || stem.starts_with("m-k")
        || l.contains("blowjob")
        || l.contains("kiss");
    if is_oral_or_kiss_stem {
        return false;
    }
    let stem_is_sfx = stem.starts_with("psl")
        || stem.starts_with("spk")
        || stem.starts_with("asl")
        || stem.starts_with("bsl")
        || stem.starts_with("slp")
        || stem.starts_with("sl_")
        || stem.starts_with("sl-")
        || stem.starts_with("spl")
        || (stem.starts_with("sqp")
            && (sb.len() == 3 || sb[3].is_ascii_digit() || sb[3] == b'_' || sb[3] == b'-'))
        || (stem.starts_with("sq")
            && (sb.len() >= 3 && (sb[2].is_ascii_digit() || sb[2] == b'_' || sb[2] == b'-')))
        || (stem.starts_with("fp")
            && (sb.len() >= 3 && (sb[2].is_ascii_digit() || sb[2] == b'_' || sb[2] == b'-')));
    stem_is_sfx
        || l.contains("squish")
        || l.contains("squelch")
        || l.contains("slap")
        || l.contains("spank")
        || l.contains("smack")
        || l.contains("plap")
        || l.contains("fap")
        || l.contains("/sfx/")
        || l.contains("/_sfx/")
        || l.contains("/fx/")
        || l.contains("soundfx")
}

/// Formats a raw persona folder/JSON token cleanly (e.g. `"skye_v1"` -> `"Skye v1"`).
pub fn clean_persona_display_name(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches(|c| c == '_' || c == '-' || c == '/');
    if trimmed.is_empty() {
        return String::from("Default");
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut cap_next = true;
    for ch in trimmed.chars() {
        if ch == '_' || ch == '-' {
            if !out.ends_with(' ') {
                out.push(' ');
            }
            cap_next = true;
        } else if cap_next && ch.is_ascii_lowercase() {
            out.push(ch.to_ascii_uppercase());
            cap_next = false;
        } else {
            out.push(ch);
            cap_next = ch == ' ';
        }
    }
    if out.is_empty() {
        String::from("Default")
    } else {
        out
    }
}

/// Classifies a voice persona + clip path into `Female`, `Male`, `Robot`, or `SharedSfx`.
pub fn classify_persona_kind(persona_name: &str, full_path: &str) -> PersonaKind {
    let p_lo = persona_name.to_ascii_lowercase();
    let path_lo = full_path.replace('\\', "/").to_ascii_lowercase();
    let stem = stem_lower(&path_lo);

    if p_lo == "shared sfx" || p_lo == "sfx" || is_sfx_clip_path(&path_lo) {
        return PersonaKind::SharedSfx;
    }

    // Robot / Synthetic / Fantasy FX voices MUST never be picked as default natural Female!
    for kw in [
        "robot",
        "robo",
        "android",
        "ghost",
        "synth",
        "cyber",
        "droid",
        "mech",
        "vocoder",
        "electronic",
        "glados",
        "monster",
        "alien",
        "creature",
        "demon",
        "beast",
        "zombie",
        "orc",
        "goblin",
        "tentacle",
        "tts",
    ] {
        if p_lo.contains(kw) || path_lo.contains(kw) {
            return PersonaKind::Robot;
        }
    }
    if contains_ascii_word(&p_lo, "ai")
        || contains_ascii_word(&p_lo, "bot")
        || path_lo.contains("/ai/")
        || path_lo.contains("/bot/")
    {
        return PersonaKind::Robot;
    }

    // Male voices: filename prefixes `m-bj*`, `m_bj*`, `m-k*`, `male_*`, word-bounded male
    // indicators, and known VAMMoan male voice personas (e.g. `Seth` in `hazmhox.vammoan.25.var`)!
    if stem.starts_with("m-")
        || stem.starts_with("m_bj")
        || stem.starts_with("m_k")
        || stem.starts_with("male_")
        || stem.starts_with("male-")
        || p_lo.starts_with("m ")
        || p_lo.starts_with("m-")
    {
        return PersonaKind::Male;
    }
    for kw in [
        "male", "man", "men", "guy", "dude", "boy", "masc", "baritone", "bass",
        "seth", "adam", "brad", "chris", "david", "eric", "jack", "jake", "james",
        "jason", "john", "josh", "kevin", "luke", "mark", "matt", "mike", "nick",
        "paul", "ryan", "tom", "tyler",
    ] {
        if contains_ascii_word(&p_lo, kw) || contains_ascii_word(&path_lo, kw) {
            return PersonaKind::Male;
        }
    }

    PersonaKind::Female
}

fn is_non_persona_segment(seg_lo: &str) -> bool {
    if seg_lo.is_empty() || seg_lo.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    matches!(
        seg_lo,
        "assets"
            | "custom"
            | "scripts"
            | "vammoan"
            | "vammoan1"
            | "vammoan2"
            | "vammoan2teaser"
            | "vamm2"
            | "vamm2teaser"
            | "audio"
            | "audios"
            | "sound"
            | "sounds"
            | "voice"
            | "voices"
            | "voicebank"
            | "voicebanks"
            | "clips"
            | "clip"
            | "samples"
            | "resources"
            | "data"
            | "media"
            | "ogg"
            | "wav"
            | "mp3"
            | "default"
            | "base"
            | "pack"
            | "packs"
            | "bundle"
            | "bundles"
            | "breathing"
            | "breath"
            | "breaths"
            | "pant"
            | "panting"
            | "kiss"
            | "kissing"
            | "kisses"
            | "bj"
            | "blowjob"
            | "oral"
            | "orgasm"
            | "orgasms"
            | "climax"
            | "squish"
            | "squishes"
            | "slap"
            | "slaps"
            | "spank"
            | "sfx"
            | "fx"
            | "shared"
            | "moan"
            | "moans"
            | "intensity"
            | "intensity0"
            | "intensity1"
            | "intensity2"
            | "intensity3"
            | "intensity4"
            | "intensity_0"
            | "intensity_1"
            | "intensity_2"
            | "intensity_3"
            | "intensity_4"
            | "int0"
            | "int1"
            | "int2"
            | "int3"
            | "int4"
            | "level0"
            | "level1"
            | "level2"
            | "level3"
            | "level4"
            | "i0"
            | "i1"
            | "i2"
            | "i3"
            | "i4"
            | "low"
            | "med"
            | "medium"
            | "high"
            | "heavy"
            | "soft"
            | "hard"
            | "idle"
            | "loop"
            | "loops"
            | "oneshot"
            | "oneshots"
            | "vocals"
            | "vocal"
            | "mouth"
            | "nose"
            | "_sfx"
            | "all"
            | "spanks"
            | "oneliner"
            | "oneliners"
            | "reaction"
            | "reactions"
            | "moaning"
            | "orgasms_perpetual"
            | "moaning_breathing_nose"
            | "moaning_breathing_mouth"
            | "breathing_idle_nose"
            | "breathing_idle_mouth"
            | "post_orgasm"
            | "postorgasm"
    )
}

/// Extracts `(persona_display_name, PersonaKind)` from a Unity `m_Container` path, filename, and
/// optional `voice.jsondb` persona hint, isolating every voice persona cleanly!
pub fn extract_persona_from_path_or_name(
    full_path: &str,
    hint_persona: Option<&str>,
    is_shared_bundle: bool,
) -> (String, PersonaKind) {
    let norm = full_path.replace('\\', "/");
    let norm_lo = norm.to_ascii_lowercase();
    let stem = stem_lower(&norm);

    if is_sfx_clip_path(&norm) {
        return (String::from("Shared SFX"), PersonaKind::SharedSfx);
    }

    // 1. VAMMoan 2 `/_sfx/` shared subtree (e.g. `assets/vammoan2/_sfx/.../f_bj_0_36.ogg`):
    //    keep shared female/male oral & kissing clips tagged as Shared Female/Male!
    let in_shared_tree = is_shared_bundle || norm_lo.contains("/_sfx/") || norm_lo.contains("/shared/");
    if in_shared_tree {
        if stem.starts_with("m-") || stem.starts_with("m_") || stem.starts_with("male_") || stem.starts_with("male-") {
            return (String::from("Shared Male"), PersonaKind::Male);
        }
        if stem.starts_with("f-") || stem.starts_with("f_") || stem.starts_with("female_") || stem.starts_with("female-") {
            return (String::from("Shared Female"), PersonaKind::Female);
        }
        return (String::from("Shared SFX"), PersonaKind::SharedSfx);
    }

    // 2. Explicit `voice.jsondb` persona hint takes priority for non-shared vocal clips!
    if let Some(hp) = hint_persona {
        let hp_t = hp.trim();
        if !hp_t.is_empty() && !is_non_persona_segment(&hp_t.to_ascii_lowercase()) {
            let disp = clean_persona_display_name(hp_t);
            let kind = classify_persona_kind(&disp, &norm);
            return (disp, kind);
        }
    }

    // 3. Parse Unity `m_Container` directory hierarchy:
    //    - VAMMoan 1: `assets/vammoan/<persona>/<clip>.ogg`
    //    - VAMMoan 2: `assets/vammoan2/<persona>/<category>/<tier>/<clip>.ogg`
    //    Take the FIRST non-structural/non-category directory segment so `<category>` subfolders
    //    like `oneliners` / `moaning_breathing_nose` NEVER overwrite `<persona>` (`amy`, `rebecca`)!
    let segs: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
    let dir_segs = if segs.len() >= 2 { &segs[..segs.len() - 1] } else { &[] };
    let mut gender_seg: Option<&str> = None;
    let mut specific_seg: Option<&str> = None;
    for &seg in dir_segs {
        let slo = seg.to_ascii_lowercase();
        if slo.ends_with(".voicebundle")
            || slo.ends_with(".audiobundle")
            || slo.ends_with(".assetbundle")
            || slo.ends_with(".var")
        {
            continue;
        }
        if is_non_persona_segment(&slo) {
            continue;
        }
        if matches!(slo.as_str(), "female" | "male" | "woman" | "man" | "girl" | "guy") {
            if gender_seg.is_none() {
                gender_seg = Some(seg);
            }
        } else if specific_seg.is_none() {
            specific_seg = Some(seg);
            break;
        }
    }
    if let Some(sp) = specific_seg {
        let disp = clean_persona_display_name(sp);
        let kind = classify_persona_kind(&disp, &norm);
        return (disp, kind);
    }
    if let Some(gs) = gender_seg {
        let disp = clean_persona_display_name(gs);
        let kind = classify_persona_kind(&disp, &norm);
        return (disp, kind);
    }

    // 4. Filename-level gender prefix (`f-bj0-05` -> Female, `m-bj0-50` -> Male) or named prefix
    //    (`skye_br_01` -> Skye, skipping terse category codes like `mbm`, `mbn`, `ol`, `m0`, `bj`).
    if stem.starts_with("m-") || stem.starts_with("male_") || stem.starts_with("male-") {
        return (String::from("Male"), PersonaKind::Male);
    }
    if stem.starts_with("f-") || stem.starts_with("female_") || stem.starts_with("female-") {
        return (String::from("Female"), PersonaKind::Female);
    }
    if let Some((first, _)) = stem.split_once(['_', '-']) {
        let looks_like_code = first.len() <= 3
            || first.bytes().any(|b| b.is_ascii_digit())
            || is_non_persona_segment(first)
            || matches!(first, "mbm" | "mbn" | "ol" | "psl" | "sq" | "sqp" | "clip");
        if !looks_like_code {
            let disp = clean_persona_display_name(first);
            let kind = classify_persona_kind(&disp, &norm);
            return (disp, kind);
        }
    }

    let kind = classify_persona_kind("Default", &norm);
    let label = match kind {
        PersonaKind::Female => "Default Female",
        PersonaKind::Male => "Default Male",
        PersonaKind::Robot => "Robot FX",
        PersonaKind::SharedSfx => "Shared SFX",
    };
    (String::from(label), kind)
}

/// Parses Unity `SerializedFile` v17..=21 `ObjectInfo` table `(abs_byte_start, abs_byte_end, path_id)`
/// so EVERY `AudioClip` resolves its exact `AssetBundle.m_Container` path even when multiple voice
/// personas contain clips with identical stems (e.g. `Alice/m0-08.ogg` & `Robot/m0-08.ogg`)!
fn parse_cab_object_table(cab: &[u8]) -> Vec<(usize, usize, i64)> {
    if cab.len() < 32 {
        return Vec::new();
    }
    let _meta_sz = u32::from_be_bytes([cab[0], cab[1], cab[2], cab[3]]) as usize;
    let file_sz = u32::from_be_bytes([cab[4], cab[5], cab[6], cab[7]]) as usize;
    let version = u32::from_be_bytes([cab[8], cab[9], cab[10], cab[11]]);
    let data_off = u32::from_be_bytes([cab[12], cab[13], cab[14], cab[15]]) as usize;
    let big_endian = cab[16] != 0;
    if !(17..=21).contains(&version) || big_endian || data_off < 24 || data_off >= cab.len() {
        return Vec::new();
    }
    if file_sz > cab.len() + 64 {
        return Vec::new();
    }

    let mut p = 20usize;
    // unity_version C-string
    while p < data_off && cab[p] != 0 {
        p += 1;
    }
    if p >= data_off {
        return Vec::new();
    }
    p += 1;
    if p + 9 > data_off {
        return Vec::new();
    }
    // target_platform: i32, enable_type_tree: u8, type_count: i32
    p += 4;
    let enable_tt = cab[p] != 0;
    p += 1;
    let type_count = i32::from_le_bytes([cab[p], cab[p + 1], cab[p + 2], cab[p + 3]]);
    p += 4;
    if type_count < 0 || type_count > 4096 {
        return Vec::new();
    }
    for _ in 0..(type_count as usize) {
        if p + 7 > data_off {
            return Vec::new();
        }
        let class_id = i32::from_le_bytes([cab[p], cab[p + 1], cab[p + 2], cab[p + 3]]);
        p += 4; // class_id
        p += 1; // is_stripped
        p += 2; // script_type_index
        if class_id == 114 {
            p += 16; // script_id
        }
        p += 16; // old_type_hash
        if p > data_off {
            return Vec::new();
        }
        if enable_tt {
            if p + 8 > data_off {
                return Vec::new();
            }
            let node_cnt = i32::from_le_bytes([cab[p], cab[p + 1], cab[p + 2], cab[p + 3]]);
            let str_len = i32::from_le_bytes([cab[p + 4], cab[p + 5], cab[p + 6], cab[p + 7]]);
            p += 8;
            if node_cnt < 0 || str_len < 0 || node_cnt > 100_000 || str_len > 4_000_000 {
                return Vec::new();
            }
            let node_sz = if version >= 19 { 32usize } else { 24usize };
            let skip = (node_cnt as usize)
                .saturating_mul(node_sz)
                .saturating_add(str_len as usize);
            if p.saturating_add(skip) > data_off {
                return Vec::new();
            }
            p += skip;
            if version >= 21 {
                if p + 4 > data_off {
                    return Vec::new();
                }
                let dep_cnt = i32::from_le_bytes([cab[p], cab[p + 1], cab[p + 2], cab[p + 3]]);
                p += 4;
                if dep_cnt < 0 || dep_cnt > 100_000 {
                    return Vec::new();
                }
                p = p.saturating_add((dep_cnt as usize).saturating_mul(4));
                if p > data_off {
                    return Vec::new();
                }
            }
        }
    }

    if p + 4 > data_off {
        return Vec::new();
    }
    let obj_count = i32::from_le_bytes([cab[p], cab[p + 1], cab[p + 2], cab[p + 3]]);
    p += 4;
    if obj_count <= 0 || obj_count > 200_000 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity((obj_count as usize).min(16_384));
    for _ in 0..(obj_count as usize) {
        p = (p + 3) & !3;
        if p + 20 > data_off {
            return Vec::new();
        }
        let path_id = i64::from_le_bytes([
            cab[p],
            cab[p + 1],
            cab[p + 2],
            cab[p + 3],
            cab[p + 4],
            cab[p + 5],
            cab[p + 6],
            cab[p + 7],
        ]);
        let bstart = u32::from_le_bytes([cab[p + 8], cab[p + 9], cab[p + 10], cab[p + 11]]) as usize;
        let bsize = u32::from_le_bytes([cab[p + 12], cab[p + 13], cab[p + 14], cab[p + 15]]) as usize;
        p += 20; // path_id(8) + byteStart(4) + byteSize(4) + typeID(4)
        let abs_start = data_off.saturating_add(bstart);
        let abs_end = abs_start.saturating_add(bsize);
        if abs_end <= cab.len() && bsize > 0 {
            out.push((abs_start, abs_end, path_id));
        }
    }
    out.sort_by_key(|&(s, _, _)| s);
    out
}

/// Scans a Unity `CAB-*` SerializedFile for `AssetBundle.m_Container` full Unity asset paths
/// (e.g. `assets/vammoan/voices/alice/orgasm/01.ogg` or `assets/vammoan/shared/slap/01.wav`)!
/// Returns `(stem_lower, full_path, optional_path_id)` so even bare numeric `AudioClip.m_Name`
/// values like `"01"` recover their exact persona + category folder!
fn index_cab_container_paths(cab: &[u8]) -> Vec<(String, String, Option<i64>)> {
    let mut out = Vec::new();
    let needle = b"assets/";
    let mut i = 4usize;
    while i + needle.len() + 4 < cab.len() {
        if (cab[i] == b'a' || cab[i] == b'A')
            && cab[i..i + needle.len()].eq_ignore_ascii_case(needle)
        {
            let slen = u32::from_le_bytes([cab[i - 4], cab[i - 3], cab[i - 2], cab[i - 1]]) as usize;
            if slen >= 12 && slen <= 320 && i + slen <= cab.len() {
                if let Ok(path_str) = core::str::from_utf8(&cab[i..i + slen]) {
                    let lo = path_str.to_ascii_lowercase();
                    let is_audio_ext = lo.ends_with(".ogg")
                        || lo.ends_with(".wav")
                        || lo.ends_with(".mp3")
                        || lo.ends_with(".aif")
                        || lo.ends_with(".aiff")
                        || lo.ends_with(".flac")
                        || lo.ends_with(".m4a");
                    if is_audio_ext && path_str.bytes().all(|b| b >= 0x20 && b < 0x7F) {
                        // In Unity `AssetBundle.m_Container`, immediately after the 4-byte-aligned
                        // path string come: `preloadIndex: i32`, `preloadSize: i32`,
                        // `asset.fileID: i32 (== 0)`, `asset.pathID: i64`.
                        let aligned = i + ((slen + 3) & !3);
                        let path_id = if aligned + 20 <= cab.len() {
                            let file_id = i32::from_le_bytes([
                                cab[aligned + 8],
                                cab[aligned + 9],
                                cab[aligned + 10],
                                cab[aligned + 11],
                            ]);
                            let pid = i64::from_le_bytes([
                                cab[aligned + 12],
                                cab[aligned + 13],
                                cab[aligned + 14],
                                cab[aligned + 15],
                                cab[aligned + 16],
                                cab[aligned + 17],
                                cab[aligned + 18],
                                cab[aligned + 19],
                            ]);
                            if file_id == 0 && pid != 0 { Some(pid) } else { None }
                        } else {
                            None
                        };
                        out.push((stem_lower(path_str), String::from(path_str), path_id));
                        i += slen;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    out
}

/// Scans a Unity `CAB-*` SerializedFile for `AudioClip` `m_Resource` descriptors
/// (`archive:/CAB-.../CAB-....resS` + 4-byte-aligned `(m_Offset: u64 LE, m_Size: u64 LE)`),
/// recovers each clip's `m_Name` (at ANY byte alignment, fixing `m_DataOffset % 4 != 0`!), and
/// resolves its exact full `AssetBundle.m_Container` path via `SerializedFile` `pathID` (with
/// 1-to-1 per-stem consumption fallback so duplicate filenames across voices NEVER collide!).
fn index_cab_audioclips(cab: &[u8]) -> (Vec<(u64, u64, String)>, Vec<String>) {
    let container_paths = index_cab_container_paths(cab);
    let sample_containers: Vec<String> = container_paths
        .iter()
        .take(5)
        .map(|(_, full, _)| full.clone())
        .collect();
    let obj_table = parse_cab_object_table(cab);

    // Build sorted `(path_id, container_idx)` lookup for O(log N) exact pathID resolution!
    let mut pid_map: Vec<(i64, usize)> = container_paths
        .iter()
        .enumerate()
        .filter_map(|(idx, (_, _, pid))| pid.map(|id| (id, idx)))
        .collect();
    pid_map.sort_by_key(|&(id, _)| id);

    let mut used_container = alloc::vec![false; container_paths.len()];
    let mut out = Vec::new();
    let needle = b"archive:/";
    let mut i = 0usize;
    while i + needle.len() + 16 < cab.len() {
        if &cab[i..i + needle.len()] == needle {
            if i >= 4 {
                let slen = u32::from_le_bytes([cab[i - 4], cab[i - 3], cab[i - 2], cab[i - 1]])
                    as usize;
                if slen >= 14 && slen <= 256 && i + slen <= cab.len() {
                    if let Ok(src_str) = core::str::from_utf8(&cab[i..i + slen]) {
                        let lo = src_str.to_ascii_lowercase();
                        if lo.ends_with(".ress") || lo.ends_with(".resource") {
                            let aligned = i + ((slen + 3) & !3);
                            if aligned + 16 <= cab.len() {
                                let res_off = u64::from_le_bytes([
                                    cab[aligned],
                                    cab[aligned + 1],
                                    cab[aligned + 2],
                                    cab[aligned + 3],
                                    cab[aligned + 4],
                                    cab[aligned + 5],
                                    cab[aligned + 6],
                                    cab[aligned + 7],
                                ]);
                                let res_sz = u64::from_le_bytes([
                                    cab[aligned + 8],
                                    cab[aligned + 9],
                                    cab[aligned + 10],
                                    cab[aligned + 11],
                                    cab[aligned + 12],
                                    cab[aligned + 13],
                                    cab[aligned + 14],
                                    cab[aligned + 15],
                                ]);
                                if res_sz >= 60 && res_sz <= 64 * 1024 * 1024 {
                                    // 1. Exact `pathID` lookup via Unity SerializedFile ObjectInfo!
                                    let exact_by_pid = if !obj_table.is_empty() && !pid_map.is_empty() {
                                        let pos = obj_table.partition_point(|&(s, _, _)| s <= i);
                                        if pos > 0 {
                                            let (s, e, pid) = obj_table[pos - 1];
                                            if i >= s && i < e {
                                                pid_map
                                                    .binary_search_by_key(&pid, |&(k, _)| k)
                                                    .ok()
                                                    .map(|mi| {
                                                        let cidx = pid_map[mi].1;
                                                        used_container[cidx] = true;
                                                        container_paths[cidx].1.clone()
                                                    })
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };

                                    let enriched = if let Some(exact) = exact_by_pid {
                                        exact
                                    } else {
                                        let raw_name = find_preceding_unity_name(cab, i - 4)
                                            .unwrap_or_else(|| format!("clip_{res_off}"));
                                        let raw_stem = stem_lower(&raw_name);
                                        // 2. Fallback: consume unused matching stem 1-to-1 so
                                        //    duplicate stems across voices don't all map to voice #0!
                                        if let Some(cidx) = container_paths
                                            .iter()
                                            .enumerate()
                                            .find(|&(idx, (s, _, _))| !used_container[idx] && *s == raw_stem)
                                            .map(|(idx, _)| idx)
                                        {
                                            used_container[cidx] = true;
                                            container_paths[cidx].1.clone()
                                        } else if let Some((_, full, _)) =
                                            container_paths.iter().find(|(s, _, _)| *s == raw_stem)
                                        {
                                            full.clone()
                                        } else {
                                            raw_name
                                        }
                                    };
                                    out.push((res_off, res_sz, enriched));
                                }
                            }
                        }
                    }
                }
            }
            i += needle.len();
        } else {
            i += 1;
        }
    }
    (out, sample_containers)
}

fn find_preceding_unity_name(cab: &[u8], resource_len_pos: usize) -> Option<String> {
    // In Unity 2017–2022 AudioClip layout: `m_Name` (4-byte padded relative to object start) is
    // followed by 32 bytes (2018.1 exact) or 16..68 bytes of scalar AudioClip fields right before
    // `m_Resource.m_Source`. Step backward 1 byte at a time so non-4-byte-aligned `m_DataOffset`
    // objects still match 100%!
    let min_pos = resource_len_pos.saturating_sub(220);
    let max_pos = resource_len_pos.saturating_sub(20);
    let mut best_fallback: Option<String> = None;

    let mut p = max_pos;
    loop {
        if p + 4 <= resource_len_pos {
            let len = u32::from_le_bytes([cab[p], cab[p + 1], cab[p + 2], cab[p + 3]]) as usize;
            if len >= 2 && len <= 120 && p + 4 + len <= resource_len_pos {
                let sbytes = &cab[p + 4..p + 4 + len];
                let padded = (len + 3) & !3;
                let aligned_end = p + 4 + padded;
                if aligned_end <= resource_len_pos
                    && sbytes.iter().all(|&b| b >= 0x20 && b < 0x7F)
                    && !sbytes.starts_with(b"archive:/")
                {
                    let gap = resource_len_pos - aligned_end;
                    // Inside a Unity object, fields are 4-byte aligned relative to object start!
                    if (gap & 3) == 0 && gap >= 16 && gap <= 68 {
                        if let Ok(s) = core::str::from_utf8(sbytes) {
                            if s.bytes().any(|b| b.is_ascii_alphanumeric()) {
                                // Exact Unity 2018.1 `AudioClip` scalar gap is 32 bytes!
                                if gap == 32 {
                                    return Some(String::from(s));
                                }
                                if best_fallback.is_none() {
                                    best_fallback = Some(String::from(s));
                                }
                            }
                        }
                    }
                }
            }
        }
        if p <= min_pos {
            break;
        }
        p -= 1;
    }
    best_fallback
}

// =================================================================================================
// 4. Ogg Page Muxer + FSB5 Parser (Vorbis -> Ogg, PCM -> WAV, MPEG -> MP3)
// =================================================================================================

/// Exact Xiph Ogg CRC-32 (polynomial `0x04C11DB7`, MSB-first, unreflected, init 0, xorout 0).
fn ogg_crc32(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in data {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// Appends one or more Ogg pages carrying a single packet `pkt`.
fn write_ogg_packet(
    out: &mut Vec<u8>,
    pkt: &[u8],
    header_type: u8,
    granule_pos: u64,
    serial: u32,
    seq: &mut u32,
) {
    // Split huge packets (> 255 * 255 bytes) across continued Ogg pages if ever needed.
    const MAX_PAGE_PAYLOAD: usize = 250 * 255;
    let mut offset = 0usize;
    let mut first_part = true;
    loop {
        let remaining = pkt.len() - offset;
        let is_last_part = remaining <= MAX_PAGE_PAYLOAD;
        let chunk_len = remaining.min(MAX_PAGE_PAYLOAD);
        let chunk = &pkt[offset..offset + chunk_len];

        let mut lace: Vec<u8> = Vec::with_capacity(chunk_len / 255 + 2);
        let mut left = chunk_len;
        while left >= 255 {
            lace.push(255);
            left -= 255;
        }
        if is_last_part {
            lace.push(left as u8);
        }

        let mut htype = 0u8;
        if !first_part {
            htype |= 0x01; // continued packet
        } else {
            htype |= header_type & 0x02; // BOS
        }
        if is_last_part {
            htype |= header_type & 0x04; // EOS
        }
        let gpos = if is_last_part { granule_pos } else { u64::MAX };

        let page_start = out.len();
        out.extend_from_slice(b"OggS");
        out.push(0); // stream_structure_version
        out.push(htype);
        out.extend_from_slice(&gpos.to_le_bytes());
        out.extend_from_slice(&serial.to_le_bytes());
        out.extend_from_slice(&(*seq).to_le_bytes());
        *seq = seq.wrapping_add(1);
        out.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
        out.push(lace.len() as u8);
        out.extend_from_slice(&lace);
        out.extend_from_slice(chunk);

        let crc = ogg_crc32(&out[page_start..]);
        out[page_start + 22..page_start + 26].copy_from_slice(&crc.to_le_bytes());

        offset += chunk_len;
        first_part = false;
        if is_last_part {
            break;
        }
    }
}

/// Reconstructs a standard `.ogg` Ogg Vorbis stream from FMOD FSB5 packetized Vorbis data!
pub fn rebuild_fsb5_vorbis_to_ogg(
    sample_data: &[u8],
    sample_rate: u32,
    channels: u8,
    num_samples: u32,
    vorbis_crc32: u32,
    table: &FmodVorbisTable,
) -> Option<Vec<u8>> {
    let setup_hdr = table.lookup(vorbis_crc32)?;
    if sample_rate == 0 || channels == 0 || sample_data.len() < 4 {
        return None;
    }

    // 1. Vorbis Identification Header (30 bytes; FMOD always uses blocksize 256 / 2048 -> 0xB8)
    let mut id_hdr = [0u8; 30];
    id_hdr[0] = 1;
    id_hdr[1..7].copy_from_slice(b"vorbis");
    id_hdr[11] = channels;
    id_hdr[12..16].copy_from_slice(&sample_rate.to_le_bytes());
    id_hdr[28] = (11u8 << 4) | 8u8;
    id_hdr[29] = 1;

    // 2. Minimal Vorbis Comment Header (16 bytes)
    let mut comment_hdr = [0u8; 16];
    comment_hdr[0] = 3;
    comment_hdr[1..7].copy_from_slice(b"vorbis");
    comment_hdr[15] = 1;

    // 3. Collect FMOD length-prefixed Vorbis packets (`[u16_le len][bytes]` until 0 or EOF)
    let mut pkts: Vec<&[u8]> = Vec::new();
    let mut p = 0usize;
    while p + 2 <= sample_data.len() {
        let plen = u16::from_le_bytes([sample_data[p], sample_data[p + 1]]) as usize;
        p += 2;
        if plen == 0 || p + plen > sample_data.len() {
            break;
        }
        pkts.push(&sample_data[p..p + plen]);
        p += plen;
    }
    if pkts.is_empty() {
        return None;
    }

    let serial = vorbis_crc32 ^ 0x5641_4D4D; // 'VAMM'
    let mut out = Vec::with_capacity(sample_data.len() + setup_hdr.len() + 2048);
    let mut seq = 0u32;

    write_ogg_packet(&mut out, &id_hdr, 0x02, 0, serial, &mut seq);
    write_ogg_packet(&mut out, &comment_hdr, 0x00, 0, serial, &mut seq);
    write_ogg_packet(&mut out, setup_hdr, 0x00, 0, serial, &mut seq);

    let total_pkts = pkts.len();
    for (idx, pkt) in pkts.into_iter().enumerate() {
        let is_last = idx + 1 == total_pkts;
        let gpos = if is_last {
            num_samples as u64
        } else {
            ((idx as u64 + 1) * (num_samples as u64)) / (total_pkts as u64)
        };
        let htype = if is_last { 0x04 } else { 0x00 };
        write_ogg_packet(&mut out, pkt, htype, gpos, serial, &mut seq);
    }

    Some(out)
}

fn wrap_pcm_to_wav(sample_data: &[u8], sample_rate: u32, channels: u8, format: u32) -> Option<Vec<u8>> {
    let (fmt_tag, bits): (u16, u16) = match format {
        1 => (1, 8),
        2 => (1, 16),
        3 => (1, 24),
        4 => (1, 32),
        5 => (3, 32), // IEEE float
        _ => return None,
    };
    if sample_rate == 0 || channels == 0 || sample_data.is_empty() {
        return None;
    }
    let ch = channels as u16;
    let block_align = ch * (bits / 8);
    let byte_rate = sample_rate.saturating_mul(block_align as u32);
    let data_len = sample_data.len() as u32;
    let mut out = Vec::with_capacity(44 + sample_data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32.saturating_add(data_len)).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&fmt_tag.to_le_bytes());
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(sample_data);
    Some(out)
}

struct Fsb5StreamMeta {
    sample_rate: u32,
    channels: u8,
    data_offset: usize,
    data_size: usize,
    num_samples: u32,
    vorbis_crc32: Option<u32>,
    name: String,
}

/// Parses one `FSB5` container at `blob[0..]` with a pre-filter `accept_name` returning `Option<T>`
/// so skipped clips NEVER allocate Ogg/WAV buffers and accepted clips carry their exact tag `T`!
pub fn parse_fsb5_bank_filtered<T>(
    blob: &[u8],
    fallback_name: &str,
    vorbis_table: &FmodVorbisTable,
    mut accept_name: impl FnMut(&str) -> Option<T>,
) -> Option<(usize, usize, Vec<(String, Vec<u8>, T)>)> {
    if blob.len() < 60 || &blob[0..4] != b"FSB5" {
        return None;
    }
    let version = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]);
    let base_hdr = match version {
        0 => 64usize,
        1 => 60usize,
        _ => return None,
    };
    let num_streams = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]) as usize;
    let shdr_size = u32::from_le_bytes([blob[12], blob[13], blob[14], blob[15]]) as usize;
    let name_size = u32::from_le_bytes([blob[16], blob[17], blob[18], blob[19]]) as usize;
    let data_size = u32::from_le_bytes([blob[20], blob[21], blob[22], blob[23]]) as usize;
    let format = u32::from_le_bytes([blob[24], blob[25], blob[26], blob[27]]);

    if num_streams == 0 || num_streams > 4096 || data_size == 0 {
        return None;
    }
    let name_table_start = base_hdr.checked_add(shdr_size)?;
    let data_start = name_table_start.checked_add(name_size)?;
    let total_size = data_start.checked_add(data_size)?;
    if total_size > blob.len() {
        return None;
    }

    let mut metas: Vec<Fsb5StreamMeta> = Vec::with_capacity(num_streams);
    let mut p = base_hdr;
    for _ in 0..num_streams {
        if p + 8 > name_table_start {
            return None;
        }
        let raw = u64::from_le_bytes([
            blob[p],
            blob[p + 1],
            blob[p + 2],
            blob[p + 3],
            blob[p + 4],
            blob[p + 5],
            blob[p + 6],
            blob[p + 7],
        ]);
        p += 8;

        let has_chunks = (raw & 1) != 0;
        let sr_idx = ((raw >> 1) & 0x0F) as usize;
        let ch_idx = ((raw >> 5) & 0x03) as usize;
        let off_div32 = ((raw >> 7) & 0x07FF_FFFF) as usize;
        let num_samples = ((raw >> 34) & 0x3FFF_FFFF) as u32;

        let mut sample_rate = *FSB5_SAMPLE_RATES.get(sr_idx).unwrap_or(&44_100);
        let mut channels: u8 = match ch_idx {
            0 => 1,
            1 => 2,
            2 => 6,
            _ => 8,
        };
        let mut vorbis_crc32 = None;

        if has_chunks {
            for _ in 0..64 {
                if p + 4 > name_table_start {
                    return None;
                }
                let cw = u32::from_le_bytes([blob[p], blob[p + 1], blob[p + 2], blob[p + 3]]);
                p += 4;
                let more = (cw & 1) != 0;
                let csize = ((cw >> 1) & 0x00FF_FFFF) as usize;
                let ckind = (cw >> 25) & 0x7F;
                if p + csize > name_table_start {
                    return None;
                }
                match ckind {
                    1 if csize >= 1 => {
                        let ch = blob[p];
                        if ch > 0 {
                            channels = ch;
                        }
                    }
                    2 if csize >= 4 => {
                        let sr = u32::from_le_bytes([blob[p], blob[p + 1], blob[p + 2], blob[p + 3]]);
                        if sr > 0 {
                            sample_rate = sr;
                        }
                    }
                    11 if csize >= 4 => {
                        vorbis_crc32 = Some(u32::from_le_bytes([
                            blob[p],
                            blob[p + 1],
                            blob[p + 2],
                            blob[p + 3],
                        ]));
                    }
                    15 if csize >= 4 => {
                        let layers =
                            u32::from_le_bytes([blob[p], blob[p + 1], blob[p + 2], blob[p + 3]]);
                        if layers > 0 && layers <= 8 {
                            channels = channels.saturating_mul(layers as u8);
                        }
                    }
                    _ => {}
                }
                p += csize;
                if !more {
                    break;
                }
            }
        }

        metas.push(Fsb5StreamMeta {
            sample_rate,
            channels,
            data_offset: off_div32.saturating_mul(32),
            data_size: 0,
            num_samples,
            vorbis_crc32,
            name: String::new(),
        });
    }

    for i in 0..metas.len() {
        let next_off = if i + 1 < metas.len() {
            metas[i + 1].data_offset
        } else {
            data_size
        };
        metas[i].data_size = next_off.saturating_sub(metas[i].data_offset);
    }

    // Parse FSB5 embedded name table if present.
    if name_size >= num_streams * 4 {
        for (i, m) in metas.iter_mut().enumerate() {
            let op = name_table_start + i * 4;
            let noff =
                u32::from_le_bytes([blob[op], blob[op + 1], blob[op + 2], blob[op + 3]]) as usize;
            if noff < name_size {
                let s = &blob[name_table_start + noff..data_start];
                let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
                if let Ok(ns) = core::str::from_utf8(&s[..end]) {
                    if !ns.is_empty() {
                        m.name = String::from(ns);
                    }
                }
            }
        }
    }

    let mut out = Vec::new();
    let mut seen = 0usize;
    for (idx, m) in metas.into_iter().enumerate() {
        let s0 = data_start.saturating_add(m.data_offset);
        let s1 = s0.saturating_add(m.data_size);
        if s1 > total_size || m.data_size == 0 {
            continue;
        }
        seen += 1;
        let sample_slice = &blob[s0..s1];
        let base_name = if !m.name.is_empty() {
            // If `fallback_name` has a richer Unity `m_Container` path (contains '/'), preserve its
            // folder prefix alongside `m.name` so category directories are never lost!
            if fallback_name.contains('/') && !m.name.contains('/') {
                if let Some((dir, _)) = fallback_name.rsplit_once('/') {
                    format!("{dir}/{}", m.name)
                } else {
                    m.name
                }
            } else {
                m.name
            }
        } else if num_streams == 1 {
            String::from(fallback_name)
        } else {
            format!("{fallback_name}_{idx}")
        };

        let ext = match format {
            15 => "ogg",
            1..=5 => "wav",
            11 => "mp3",
            _ => continue,
        };
        let full_name = if base_name.to_ascii_lowercase().ends_with(&format!(".{ext}")) {
            base_name
        } else {
            format!("{base_name}.{ext}")
        };
        let Some(tag) = accept_name(&full_name) else {
            continue;
        };

        match format {
            15 => {
                if let Some(crc) = m.vorbis_crc32 {
                    if let Some(ogg) = rebuild_fsb5_vorbis_to_ogg(
                        sample_slice,
                        m.sample_rate,
                        m.channels,
                        m.num_samples,
                        crc,
                        vorbis_table,
                    ) {
                        out.push((full_name, ogg, tag));
                    }
                }
            }
            1..=5 => {
                if let Some(wav) = wrap_pcm_to_wav(sample_slice, m.sample_rate, m.channels, format) {
                    out.push((full_name, wav, tag));
                }
            }
            11 => {
                out.push((full_name, sample_slice.to_vec(), tag));
            }
            _ => {}
        }
    }

    Some((total_size, seen, out))
}

#[allow(dead_code)]
pub fn parse_fsb5_bank(
    blob: &[u8],
    fallback_name: &str,
    vorbis_table: &FmodVorbisTable,
) -> Option<(usize, Vec<(String, Vec<u8>)>)> {
    let (used, _, clips) = parse_fsb5_bank_filtered(blob, fallback_name, vorbis_table, |_| Some(()))?;
    Some((used, clips.into_iter().map(|(n, b, _)| (n, b)).collect()))
}

/// Streaming UnityFS / raw-FSB5 extractor with pre-allocation `accept_name` filter: inspects
/// **ALL** `FSB5` streams (up to `max_scan_clips`, never truncating at 384!) and ONLY rebuilds
/// Ogg/WAV/MP3 bytes when `accept_name(clip_name)` returns `Some(tag)` (zero wasted RAM!).
pub fn extract_voicebundle_clips_filtered<T>(
    bundle_bytes: &[u8],
    bundle_hint: &str,
    vorbis_table: &FmodVorbisTable,
    max_scan_clips: usize,
    mut accept_name: impl FnMut(&str) -> Option<T>,
) -> (usize, Vec<(String, Vec<u8>, T)>) {
    // 0. Direct standalone `FSB5` bank (e.g. `.fsb` / `.bank` in VAMMoan 2 packs)
    if bundle_bytes.len() >= 60 && &bundle_bytes[..4] == b"FSB5" {
        if let Some((_, seen, clips)) =
            parse_fsb5_bank_filtered(bundle_bytes, bundle_hint, vorbis_table, |n| accept_name(n))
        {
            return (seen, clips);
        }
        return (0, Vec::new());
    }

    let Some(nodes) = unpack_unityfs(bundle_bytes) else {
        return (0, Vec::new());
    };

    // 1. Collect AudioClip `(resS_offset, resS_size) -> full_path_or_m_Name` index from all `CAB-*`.
    let mut name_index: Vec<(u64, u64, String)> = Vec::new();
    for (path, bytes) in &nodes {
        let lo = path.to_ascii_lowercase();
        if !lo.ends_with(".ress") && !lo.ends_with(".resource") {
            let (clips_idx, _) = index_cab_audioclips(bytes);
            name_index.extend(clips_idx);
        }
    }
    name_index.sort_by_key(|&(off, _, _)| off);

    // 2. Scan every `.resS` / `.resource` stream (or CAB fallback) for `FSB5` banks!
    let mut out = Vec::new();
    let mut total_seen = 0usize;
    let has_ress = nodes.iter().any(|(p2, _)| {
        let l = p2.to_ascii_lowercase();
        l.ends_with(".ress") || l.ends_with(".resource")
    });
    for (path, bytes) in &nodes {
        if total_seen >= max_scan_clips {
            break;
        }
        let lo = path.to_ascii_lowercase();
        let is_res = lo.ends_with(".ress") || lo.ends_with(".resource");
        if has_ress && !is_res {
            continue;
        }

        let mut i = 0usize;
        while i + 60 <= bytes.len() && total_seen < max_scan_clips {
            if bytes[i] == b'F' && &bytes[i..i + 4] == b"FSB5" {
                let fallback = name_index
                    .binary_search_by_key(&(i as u64), |&(off, _, _)| off)
                    .ok()
                    .map(|idx| name_index[idx].2.as_str())
                    .unwrap_or(bundle_hint);
                if let Some((used, seen, clips)) =
                    parse_fsb5_bank_filtered(&bytes[i..], fallback, vorbis_table, |n| {
                        accept_name(n)
                    })
                {
                    total_seen += seen;
                    out.extend(clips);
                    i += used.max(4);
                    continue;
                }
            }
            i += 1;
        }
    }
    (total_seen, out)
}

/// Fast zero-audio-allocation persona/clip-name discovery pass over a UnityFS bundle (or standalone
/// `FSB5` bank): inspects every `FSB5` stream header + `CAB-*` `m_Container` path without
/// allocating ANY Ogg/WAV audio buffers! Returns `(total_seen, clip_names, sample_container_paths)`.
pub fn scan_voicebundle_names(
    bundle_bytes: &[u8],
    bundle_hint: &str,
    vorbis_table: &FmodVorbisTable,
    max_scan_clips: usize,
) -> (usize, Vec<String>, Vec<String>) {
    let mut names = Vec::new();
    let mut sample_containers = Vec::new();

    if bundle_bytes.len() >= 60 && &bundle_bytes[..4] == b"FSB5" {
        if let Some((_, seen, _)) =
            parse_fsb5_bank_filtered(bundle_bytes, bundle_hint, vorbis_table, |n| {
                names.push(String::from(n));
                None::<()>
            })
        {
            return (seen, names, sample_containers);
        }
        return (0, names, sample_containers);
    }

    let Some(nodes) = unpack_unityfs(bundle_bytes) else {
        return (0, names, sample_containers);
    };

    let mut name_index: Vec<(u64, u64, String)> = Vec::new();
    for (path, bytes) in &nodes {
        let lo = path.to_ascii_lowercase();
        if !lo.ends_with(".ress") && !lo.ends_with(".resource") {
            let (clips_idx, samples) = index_cab_audioclips(bytes);
            if sample_containers.len() < 5 {
                for s in samples {
                    if sample_containers.len() < 5 {
                        sample_containers.push(s);
                    }
                }
            }
            name_index.extend(clips_idx);
        }
    }
    name_index.sort_by_key(|&(off, _, _)| off);

    let mut total_seen = 0usize;
    let has_ress = nodes.iter().any(|(p2, _)| {
        let l = p2.to_ascii_lowercase();
        l.ends_with(".ress") || l.ends_with(".resource")
    });
    for (path, bytes) in &nodes {
        if total_seen >= max_scan_clips {
            break;
        }
        let lo = path.to_ascii_lowercase();
        let is_res = lo.ends_with(".ress") || lo.ends_with(".resource");
        if has_ress && !is_res {
            continue;
        }
        let mut i = 0usize;
        while i + 60 <= bytes.len() && total_seen < max_scan_clips {
            if bytes[i] == b'F' && &bytes[i..i + 4] == b"FSB5" {
                let fallback = name_index
                    .binary_search_by_key(&(i as u64), |&(off, _, _)| off)
                    .ok()
                    .map(|idx| name_index[idx].2.as_str())
                    .unwrap_or(bundle_hint);
                if let Some((used, seen, _)) =
                    parse_fsb5_bank_filtered(&bytes[i..], fallback, vorbis_table, |n| {
                        names.push(String::from(n));
                        None::<()>
                    })
                {
                    total_seen += seen;
                    i += used.max(4);
                    continue;
                }
            }
            i += 1;
        }
    }
    (total_seen, names, sample_containers)
}

/// Extracts playable `(clip_name, audio_bytes)` clips from a UnityFS `.voicebundle` / `.assetbundle`!
#[allow(dead_code)]
pub fn extract_voicebundle_clips(
    bundle_bytes: &[u8],
    bundle_hint: &str,
    vorbis_table: &FmodVorbisTable,
    max_clips: usize,
) -> Vec<(String, Vec<u8>)> {
    let mut count = 0usize;
    let (_, clips) = extract_voicebundle_clips_filtered(
        bundle_bytes,
        bundle_hint,
        vorbis_table,
        max_clips,
        |_| {
            if count < max_clips {
                count += 1;
                Some(())
            } else {
                None
            }
        },
    );
    clips.into_iter().map(|(n, b, _)| (n, b)).collect()
}

/// Token-based JSON hint parser for VAMMoan `voice.jsondb`, `voices.json`, and VAMMoan 2 audio
/// pool manifests! Works on BOTH minified 1-line JSON and pretty-printed multi-line JSON and
/// preserves the enclosing voice **persona** name (e.g. `"Skye"`, `"Alice"`, `"Emma"`, `"Robot"`)
/// so every voice persona stays strictly isolated!
pub fn parse_voice_jsondb_hints_with_persona(json_bytes: &[u8]) -> Vec<VoiceHint> {
    let Ok(txt) = core::str::from_utf8(json_bytes) else {
        return Vec::new();
    };
    let b = txt.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut out: Vec<VoiceHint> = Vec::new();

    // Maintain a stack of `(ctx_key, scope_persona)` for nested `{ ... }` and `[ ... ]` scopes.
    let mut scope_stack: Vec<(String, Option<String>)> = Vec::new();
    let mut pending_key: Option<String> = None;
    let mut expect_value = false;

    let mut obj_clip: Option<String> = None;
    let mut obj_cat: Option<String> = None;
    let mut obj_int: Option<i32> = None;
    let mut obj_arousal: Option<f32> = None;
    let mut obj_persona: Option<String> = None;

    let is_cat_key = |k: &str| -> bool {
        let klo = k.to_ascii_lowercase();
        klo.contains("breath")
            || klo.contains("kiss")
            || klo.contains("bj")
            || klo.contains("blow")
            || klo.contains("oral")
            || klo.contains("squish")
            || klo.contains("slap")
            || klo.contains("spank")
            || klo.contains("smack")
            || klo.contains("orgasm")
            || klo.contains("climax")
            || klo.contains("intens")
            || klo.contains("moan")
            || klo.contains("sigh")
            || klo.contains("pant")
            || klo.contains("sfx")
    };

    let is_structural_key = |k: &str| -> bool {
        let klo = k.to_ascii_lowercase();
        klo.is_empty()
            || is_cat_key(&klo)
            || is_non_persona_segment(&klo)
            || matches!(
                klo.as_str(),
                "meta"
                    | "categories"
                    | "groups"
                    | "pools"
                    | "settings"
                    | "version"
                    | "defaults"
                    | "triggers"
                    | "events"
                    | "list"
                    | "items"
                    | "entries"
                    | "manifest"
                    | "library"
                    | "banks"
                    | "files"
            )
    };

    let resolve_persona = |scope_stack: &[(String, Option<String>)],
                           obj_persona: Option<&str>|
     -> String {
        if let Some(p) = obj_persona {
            if !p.is_empty() {
                return String::from(p);
            }
        }
        for (_, sp) in scope_stack.iter().rev() {
            if let Some(p) = sp {
                if !p.is_empty() {
                    return p.clone();
                }
            }
        }
        String::new()
    };

    let flush_obj = |out: &mut Vec<VoiceHint>,
                     scope_stack: &[(String, Option<String>)],
                     obj_clip: &mut Option<String>,
                     obj_cat: &mut Option<String>,
                     obj_int: &mut Option<i32>,
                     obj_arousal: &mut Option<f32>,
                     obj_persona: &mut Option<String>| {
        if let Some(clip) = obj_clip.take() {
            let cat = obj_cat
                .take()
                .or_else(|| {
                    obj_int.take().map(|lv| {
                        let c = lv.clamp(0, 4);
                        format!("intensity{c}")
                    })
                })
                .or_else(|| {
                    obj_arousal.take().map(|a| {
                        if a >= 0.92 {
                            String::from("orgasm")
                        } else if a >= 0.78 {
                            String::from("intensity4")
                        } else if a >= 0.58 {
                            String::from("intensity3")
                        } else if a >= 0.38 {
                            String::from("intensity2")
                        } else if a >= 0.18 {
                            String::from("intensity1")
                        } else {
                            String::from("intensity0")
                        }
                    })
                })
                .or_else(|| {
                    scope_stack
                        .iter()
                        .rev()
                        .find(|(k, _)| is_cat_key(k))
                        .map(|(k, _)| k.clone())
                });
            if let Some(c) = cat {
                let st = stem_lower(&clip);
                if !st.is_empty() {
                    let persona = resolve_persona(scope_stack, obj_persona.as_deref());
                    out.push(VoiceHint {
                        stem: st,
                        category: c,
                        persona,
                    });
                }
            }
        }
        *obj_cat = None;
        *obj_int = None;
        *obj_arousal = None;
        *obj_persona = None;
    };

    while i < n {
        match b[i] {
            b' ' | b'\t' | b'\r' | b'\n' => {
                i += 1;
            }
            b'{' => {
                let ctx = pending_key.take().unwrap_or_default();
                let key_persona = if !is_structural_key(&ctx) {
                    Some(ctx.clone())
                } else {
                    None
                };
                scope_stack.push((ctx, key_persona));
                expect_value = false;
                obj_clip = None;
                obj_cat = None;
                obj_int = None;
                obj_arousal = None;
                obj_persona = None;
                i += 1;
            }
            b'}' => {
                flush_obj(
                    &mut out,
                    &scope_stack,
                    &mut obj_clip,
                    &mut obj_cat,
                    &mut obj_int,
                    &mut obj_arousal,
                    &mut obj_persona,
                );
                let _ = scope_stack.pop();
                pending_key = None;
                expect_value = false;
                i += 1;
            }
            b'[' => {
                let ctx = pending_key.take().unwrap_or_default();
                scope_stack.push((ctx, None));
                expect_value = false;
                i += 1;
            }
            b']' => {
                let _ = scope_stack.pop();
                pending_key = None;
                expect_value = false;
                i += 1;
            }
            b':' => {
                expect_value = true;
                i += 1;
            }
            b',' => {
                pending_key = None;
                expect_value = false;
                i += 1;
            }
            b'"' => {
                i += 1;
                let start = i;
                while i < n {
                    if b[i] == b'\\' && i + 1 < n {
                        i += 2;
                        continue;
                    }
                    if b[i] == b'"' {
                        break;
                    }
                    i += 1;
                }
                let raw = &txt[start..i.min(n)];
                if i < n && b[i] == b'"' {
                    i += 1;
                }
                let mut j = i;
                while j < n && matches!(b[j], b' ' | b'\t' | b'\r' | b'\n') {
                    j += 1;
                }
                if j < n && b[j] == b':' {
                    pending_key = Some(String::from(raw));
                    expect_value = false;
                } else if expect_value {
                    if let Some(pk) = pending_key.take() {
                        let klo = pk.to_ascii_lowercase();
                        if matches!(
                            klo.as_str(),
                            "voice" | "voicename" | "voiceid" | "persona" | "character" | "actor" | "speaker"
                        ) && !raw.is_empty()
                        {
                            let p_str = String::from(raw);
                            obj_persona = Some(p_str.clone());
                            if let Some(top) = scope_stack.last_mut() {
                                top.1 = Some(p_str);
                            }
                        } else if matches!(
                            klo.as_str(),
                            "path" | "clip" | "clipname" | "audio" | "audioclip" | "file" | "filename" | "asset" | "name" | "id"
                        ) {
                            let looks_like_clip = klo != "name" && klo != "id"
                                || raw.contains('/')
                                || raw.contains('\\')
                                || raw.contains('.')
                                || raw.contains('_')
                                || raw.bytes().any(|c| c.is_ascii_digit());
                            if looks_like_clip && !raw.is_empty() {
                                obj_clip = Some(String::from(raw));
                            }
                            // Any object-level `"name"` / `"id"` without a path/audio extension
                            // (e.g. `{"name": "Skye", "clips": [...]}` or `{"name": "Robot_V2", "clips": [...]}`)
                            // also seeds the enclosing scope's persona for nested clip objects!
                            let looks_like_audio_file = raw.contains('/')
                                || raw.contains('\\')
                                || raw.to_ascii_lowercase().ends_with(".ogg")
                                || raw.to_ascii_lowercase().ends_with(".wav")
                                || raw.to_ascii_lowercase().ends_with(".mp3");
                            if (klo == "name" || klo == "id")
                                && !raw.is_empty()
                                && !looks_like_audio_file
                                && !is_structural_key(raw)
                            {
                                let p_str = String::from(raw);
                                if let Some(top) = scope_stack.last_mut() {
                                    if top.1.is_none() {
                                        top.1 = Some(p_str);
                                    }
                                }
                            }
                        } else if matches!(
                            klo.as_str(),
                            "category" | "type" | "state" | "group" | "pool" | "tag" | "emotion" | "trigger"
                        ) && !raw.is_empty()
                        {
                            obj_cat = Some(String::from(raw));
                        } else if klo == "intensity" || klo == "level" {
                            if let Ok(v) = raw.parse::<i32>() {
                                obj_int = Some(v);
                            } else if !raw.is_empty() {
                                obj_cat = Some(String::from(raw));
                            }
                        } else if klo == "minarousal" || klo == "arousal" {
                            if let Ok(f) = raw.parse::<f32>() {
                                obj_arousal = Some(if f > 1.5 { f / 100.0 } else { f });
                            }
                        }
                    }
                    expect_value = false;
                } else {
                    // Bare string element inside an array (e.g. `"breathing": ["skye_br_01", ...]`)!
                    if let Some((cat, _)) = scope_stack.iter().rev().find(|(k, _)| is_cat_key(k)) {
                        let st = stem_lower(raw);
                        if !st.is_empty() {
                            let persona = resolve_persona(&scope_stack, None);
                            out.push(VoiceHint {
                                stem: st,
                                category: cat.clone(),
                                persona,
                            });
                        }
                    }
                }
            }
            b'0'..=b'9' | b'-' => {
                let start = i;
                while i < n
                    && matches!(b[i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                {
                    i += 1;
                }
                if expect_value {
                    if let Some(pk) = pending_key.take() {
                        let num_s = &txt[start..i];
                        let klo = pk.to_ascii_lowercase();
                        if klo == "intensity" || klo == "level" {
                            if let Ok(v) = num_s.parse::<i32>() {
                                obj_int = Some(v);
                            }
                        } else if klo == "minarousal" || klo == "arousal" {
                            if let Ok(f) = num_s.parse::<f32>() {
                                obj_arousal = Some(if f > 1.5 { f / 100.0 } else { f });
                            }
                        }
                    }
                    expect_value = false;
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    out
}

#[allow(dead_code)]
pub fn parse_voice_jsondb_hints(json_bytes: &[u8]) -> Vec<(String, String)> {
    parse_voice_jsondb_hints_with_persona(json_bytes)
        .into_iter()
        .map(|h| (h.stem, h.category))
        .collect()
}

fn stem_lower(path: &str) -> String {
    let base = path.rsplit(['/', '\\', ':']).next().unwrap_or(path);
    let stem = base.rsplit_once('.').map(|(s, _)| s).unwrap_or(base);
    stem.to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_fsb5_pcm16(name: &str, sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let mut raw_pcm = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            raw_pcm.extend_from_slice(&s.to_le_bytes());
        }
        let mut name_tbl = Vec::new();
        name_tbl.extend_from_slice(&4u32.to_le_bytes()); // offset of name[0] = 4 (right after 1 u32 offset)
        name_tbl.extend_from_slice(name.as_bytes());
        name_tbl.push(0);

        let sr_idx = FSB5_SAMPLE_RATES
            .iter()
            .position(|&r| r == sample_rate)
            .unwrap_or(8) as u64;
        // has_chunks=0, sr_idx, channels=0 (mono), data_offset=0, num_samples
        let shdr: u64 = (sr_idx << 1) | ((samples.len() as u64) << 34);

        let mut out = Vec::new();
        out.extend_from_slice(b"FSB5");
        out.extend_from_slice(&1u32.to_le_bytes()); // v1 (60-byte base hdr)
        out.extend_from_slice(&1u32.to_le_bytes()); // num_streams
        out.extend_from_slice(&8u32.to_le_bytes()); // shdr_size
        out.extend_from_slice(&(name_tbl.len() as u32).to_le_bytes());
        out.extend_from_slice(&(raw_pcm.len() as u32).to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes()); // format = PCM16
        out.resize(60, 0);
        out.extend_from_slice(&shdr.to_le_bytes());
        out.extend_from_slice(&name_tbl);
        out.extend_from_slice(&raw_pcm);
        out
    }

    fn build_synthetic_unityfs_bundle(
        nodes: &[(&str, &[u8])],
        use_lz4_info: bool,
    ) -> Vec<u8> {
        let mut stream = Vec::new();
        let mut dir_entries = Vec::new();
        for &(path, bytes) in nodes {
            let off = stream.len() as u64;
            stream.extend_from_slice(bytes);
            dir_entries.push((off, bytes.len() as u64, path));
        }

        let mut info = Vec::new();
        info.extend_from_slice(&[0u8; 16]); // hash
        info.extend_from_slice(&1u32.to_be_bytes()); // 1 block
        info.extend_from_slice(&(stream.len() as u32).to_be_bytes()); // uncomp
        info.extend_from_slice(&(stream.len() as u32).to_be_bytes()); // comp
        info.extend_from_slice(&0u16.to_be_bytes()); // block flags = None
        info.extend_from_slice(&(dir_entries.len() as u32).to_be_bytes());
        for (off, sz, path) in dir_entries {
            info.extend_from_slice(&off.to_be_bytes());
            info.extend_from_slice(&sz.to_be_bytes());
            info.extend_from_slice(&4u32.to_be_bytes());
            info.extend_from_slice(path.as_bytes());
            info.push(0);
        }

        let (info_bytes, flags) = if use_lz4_info {
            // Simple valid literal-only LZ4 block encoding for test
            let mut lz4 = Vec::new();
            let mut len = info.len();
            if len < 15 {
                lz4.push((len as u8) << 4);
            } else {
                lz4.push(0xF0);
                len -= 15;
                while len >= 255 {
                    lz4.push(255);
                    len -= 255;
                }
                lz4.push(len as u8);
            }
            lz4.extend_from_slice(&info);
            (lz4, 0x43u32) // LZ4HC (3) + has_directory_info
        } else {
            (info.clone(), 0x40u32)
        };

        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"UnityFS\0");
        hdr.extend_from_slice(&6u32.to_be_bytes());
        hdr.extend_from_slice(b"5.x.x\0");
        hdr.extend_from_slice(b"2018.1.9f2\0");
        let total = (hdr.len() + 8 + 4 + 4 + 4 + info_bytes.len() + stream.len()) as u64;
        hdr.extend_from_slice(&total.to_be_bytes());
        hdr.extend_from_slice(&(info_bytes.len() as u32).to_be_bytes());
        hdr.extend_from_slice(&(info.len() as u32).to_be_bytes());
        hdr.extend_from_slice(&flags.to_be_bytes());
        hdr.extend_from_slice(&info_bytes);
        hdr.extend_from_slice(&stream);
        hdr
    }

    #[test]
    fn fmod_vorbis_table_inflates_all_161_headers_and_lookup_works() {
        let tbl = FmodVorbisTable::load().expect("inflate FMOD Vorbis setup headers");
        assert_eq!(tbl.len(), 161);
        let hdr = tbl.lookup(0xA722_97FF).expect("known FMOD Vorbis CRC32");
        assert_eq!(&hdr[0..7], b"\x05vorbis");
    }

    #[test]
    fn lz4_block_decompress_handles_literals_and_overlapping_matches() {
        // 4 literals "ABCD" + match offset=4, len=8 (produces "ABCDABCDABCD")
        let lz4 = [0x44u8, b'A', b'B', b'C', b'D', 0x04, 0x00];
        let dec = decompress_lz4_block(&lz4, 12).expect("lz4 decode");
        assert_eq!(&dec, b"ABCDABCDABCD");
    }

    #[test]
    fn unityfs_voicebundle_extracts_fsb5_pcm_and_vorbis_ogg_cleanly() {
        let tbl = FmodVorbisTable::load().expect("table");
        let pcm_samples: Vec<i16> = (0..1024)
            .map(|i| ((i as f32 * 0.1).sin() * 14000.0) as i16)
            .collect();
        let fsb_bj = build_synthetic_fsb5_pcm16("female_bj_01", 44_100, &pcm_samples);
        let fsb_moan = build_synthetic_fsb5_pcm16("intensity3_moan_02", 44_100, &pcm_samples);
        let mut ress = Vec::new();
        ress.extend_from_slice(&fsb_bj);
        while ress.len() % 4 != 0 {
            ress.push(0);
        }
        ress.extend_from_slice(&fsb_moan);

        let bundle = build_synthetic_unityfs_bundle(
            &[("CAB-vammoan", b"dummy"), ("CAB-vammoan.resS", &ress)],
            true,
        );
        let clips = extract_voicebundle_clips(&bundle, "voices", &tbl, 32);
        assert_eq!(clips.len(), 2);
        assert_eq!(clips[0].0, "female_bj_01.wav");
        assert_eq!(&clips[0].1[0..4], b"RIFF");
        assert_eq!(clips[1].0, "intensity3_moan_02.wav");

        // Verify FMOD Vorbis -> Ogg Vorbis packet muxer produces valid OggS pages with matching CRC!
        let fake_pkt = [0x00u8, 0x11, 0x22, 0x33];
        let mut fsb_vorb_data = Vec::new();
        fsb_vorb_data.extend_from_slice(&(fake_pkt.len() as u16).to_le_bytes());
        fsb_vorb_data.extend_from_slice(&fake_pkt);
        fsb_vorb_data.extend_from_slice(&0u16.to_le_bytes());
        let ogg = rebuild_fsb5_vorbis_to_ogg(&fsb_vorb_data, 44_100, 1, 1024, 0xA722_97FF, &tbl)
            .expect("rebuild ogg");
        assert_eq!(&ogg[0..4], b"OggS");
        // Verify CRC32 of page 0
        let mut p0 = ogg[0..58].to_vec();
        let stored_crc = u32::from_le_bytes([p0[22], p0[23], p0[24], p0[25]]);
        p0[22..26].fill(0);
        assert_eq!(ogg_crc32(&p0), stored_crc);
    }

    #[test]
    fn voice_jsondb_hints_parser_handles_category_arrays_and_objects() {
        let j = br#"{
          "breathing": ["skye_br_01", "skye_br_02"],
          "blowjob": ["skye_bj_01"],
          "clips": [
            {"path": "Assets/VAMMoan/Skye/clip_99.ogg", "category": "orgasm"}
          ]
        }"#;
        let hints = parse_voice_jsondb_hints(j);
        assert!(hints.iter().any(|(s, c)| s == "skye_br_01" && c == "breathing"));
        assert!(hints.iter().any(|(s, c)| s == "skye_bj_01" && c == "blowjob"));
        assert!(hints.iter().any(|(s, c)| s == "clip_99" && c == "orgasm"));

        // Minified 1-line JSON with `intensity` & `minArousal` fields (VAMMoan v1/v2 schemas!)
        let min_j = br#"{"voices":[{"name":"Alice","clips":[{"clip":"a_01","intensity":3},{"audio":"a_02.ogg","minArousal":0.95},{"name":"a_03","type":"kissing"}],"breathing":["a_br_01"]}]}"#;
        let mh = parse_voice_jsondb_hints(min_j);
        assert!(mh.iter().any(|(s, c)| s == "a_01" && c == "intensity3"), "got {mh:?}");
        assert!(mh.iter().any(|(s, c)| s == "a_02" && c == "orgasm"), "got {mh:?}");
        assert!(mh.iter().any(|(s, c)| s == "a_03" && c == "kissing"), "got {mh:?}");
        assert!(mh.iter().any(|(s, c)| s == "a_br_01" && c == "breathing"), "got {mh:?}");
    }

    #[test]
    fn cab_unaligned_m_name_and_m_container_recover_full_category_paths() {
        // Build a synthetic CAB blob with:
        // 1) An `AssetBundle.m_Container` entry `"assets/vammoan/voices/alice/orgasm/v1_07.ogg"`
        // 2) An `AudioClip` placed at an UNALIGNED offset (`+1` byte!) with `m_Name = "v1_07"` and
        //    32-byte Unity 2018.1 scalar header before `archive:/CAB-test/CAB-test.resS` @ offset 0.
        let mut cab = Vec::new();
        let cpath = b"assets/vammoan/voices/alice/orgasm/v1_07.ogg";
        cab.extend_from_slice(&(cpath.len() as u32).to_le_bytes());
        cab.extend_from_slice(cpath);
        while cab.len() % 4 != 0 {
            cab.push(0);
        }
        cab.extend_from_slice(&0i32.to_le_bytes()); // preloadIndex
        cab.extend_from_slice(&1i32.to_le_bytes()); // preloadSize
        cab.extend_from_slice(&0i32.to_le_bytes()); // fileID = 0
        cab.extend_from_slice(&42i64.to_le_bytes()); // pathID

        // Deliberately misalign by 1 byte (`m_DataOffset % 4 != 0`!)
        cab.push(0xAA);
        let mname = b"v1_07";
        cab.extend_from_slice(&(mname.len() as u32).to_le_bytes());
        cab.extend_from_slice(mname);
        cab.extend_from_slice(&[0u8; 3]); // pad 5 -> 8 bytes relative to object start
        cab.extend_from_slice(&[0u8; 32]); // 32 bytes of Unity 2018.1 AudioClip scalar fields
        let rsrc = b"archive:/CAB-test/CAB-test.resS";
        cab.extend_from_slice(&(rsrc.len() as u32).to_le_bytes());
        cab.extend_from_slice(rsrc);
        cab.push(0); // pad 31 -> 32
        cab.extend_from_slice(&0u64.to_le_bytes()); // m_Offset = 0
        cab.extend_from_slice(&2048u64.to_le_bytes()); // m_Size = 2048

        let (idx, samples) = index_cab_audioclips(&cab);
        assert_eq!(idx.len(), 1);
        assert_eq!(idx[0].0, 0);
        assert_eq!(idx[0].2, "assets/vammoan/voices/alice/orgasm/v1_07.ogg");
        assert_eq!(samples.len(), 1);
    }

    #[test]
    fn persona_extraction_and_jsondb_persona_isolation_filters_male_and_robot() {
        let j = br#"{"voices":[
            {"name":"Skye","clips":[{"clip":"mbm_2_14","category":"breathing"},{"clip":"m_4_91","intensity":4}]},
            {"name":"Robot_V2","clips":[{"clip":"m_4_99","intensity":4}]},
            {"name":"MaleDeep","clips":[{"clip":"m-bj0-50","category":"blowjob"}]}
        ]}"#;
        let hints = parse_voice_jsondb_hints_with_persona(j);
        assert!(hints.iter().any(|h| h.stem == "mbm_2_14" && h.persona == "Skye"));
        assert!(hints.iter().any(|h| h.stem == "m_4_91" && h.persona == "Skye"));
        assert!(hints.iter().any(|h| h.stem == "m_4_99" && h.persona == "Robot_V2"));
        assert!(hints.iter().any(|h| h.stem == "m-bj0-50" && h.persona == "MaleDeep"));

        assert_eq!(
            extract_persona_from_path_or_name("assets/vammoan/voices/skye/orgasm/ol_4_5_01.ogg", None, false),
            (String::from("Skye"), PersonaKind::Female)
        );
        assert_eq!(
            extract_persona_from_path_or_name("assets/vamm2/voices/robot_fx/m2-18.ogg", None, false),
            (String::from("Robot Fx"), PersonaKind::Robot)
        );
        assert_eq!(
            extract_persona_from_path_or_name("assets/vamm2/voices/male_01/m-bj0-50.ogg", None, false),
            (String::from("Male 01"), PersonaKind::Male)
        );
        assert_eq!(
            extract_persona_from_path_or_name("m-bj0-50.ogg", None, false),
            (String::from("Male"), PersonaKind::Male)
        );
        assert_eq!(
            extract_persona_from_path_or_name("f-bj0-05.ogg", None, false),
            (String::from("Female"), PersonaKind::Female)
        );
        assert_eq!(
            extract_persona_from_path_or_name("psl0-09.ogg", None, false),
            (String::from("Shared SFX"), PersonaKind::SharedSfx)
        );
        assert_eq!(
            extract_persona_from_path_or_name("sqp0-18.ogg", None, false),
            (String::from("Shared SFX"), PersonaKind::SharedSfx)
        );
        // Real VAMMoan 1 & VAMMoan 2 `m_Container` paths observed live in `beta.6`:
        assert_eq!(
            extract_persona_from_path_or_name("assets/vammoan/seth/m0-01.ogg", None, false),
            (String::from("Seth"), PersonaKind::Male)
        );
        assert_eq!(
            extract_persona_from_path_or_name("assets/vammoan/claire/m2-18.ogg", None, false),
            (String::from("Claire"), PersonaKind::Female)
        );
        assert_eq!(
            extract_persona_from_path_or_name("assets/vammoan2/amy/oneliners/ol_4_5_01.ogg", None, false),
            (String::from("Amy"), PersonaKind::Female)
        );
        assert_eq!(
            extract_persona_from_path_or_name("assets/vammoan2/amy/moaning_breathing_nose/mbn_0_10.ogg", None, false),
            (String::from("Amy"), PersonaKind::Female)
        );
        assert_eq!(
            extract_persona_from_path_or_name("assets/vammoan2/amy_ghost/orgasms/o_1_03.ogg", None, false),
            (String::from("Amy Ghost"), PersonaKind::Robot)
        );
        assert_eq!(
            extract_persona_from_path_or_name("assets/vammoan2/rebecca_android/moaning/m_3_07.ogg", None, false),
            (String::from("Rebecca Android"), PersonaKind::Robot)
        );
        assert_eq!(
            extract_persona_from_path_or_name("assets/vammoan2/_sfx/all/spank/0/spk_0_01.ogg", None, false),
            (String::from("Shared SFX"), PersonaKind::SharedSfx)
        );
        assert_eq!(
            extract_persona_from_path_or_name("assets/vammoan2/_sfx/all/bj/f_bj_0_36.ogg", None, false),
            (String::from("Shared Female"), PersonaKind::Female)
        );
    }

    #[test]
    fn filtered_voicebundle_and_standalone_fsb5_and_vammoan2_var_magic_detection() {
        let tbl = FmodVorbisTable::load().expect("table");
        let pcm: Vec<i16> = (0..512).map(|i| (i * 17) as i16).collect();
        let fsb_slap = build_synthetic_fsb5_pcm16("slap_01", 44_100, &pcm);
        let fsb_org = build_synthetic_fsb5_pcm16("orgasm_01", 44_100, &pcm);

        // 1. Direct standalone FSB5 (e.g. `.fsb` / `.bank` in VAMMoan 2) works with zero UnityFS wrapper!
        let (seen_raw, raw_clips) =
            extract_voicebundle_clips_filtered(&fsb_org, "orgasm", &tbl, 32, |_| Some(1u8));
        assert_eq!(seen_raw, 1);
        assert_eq!(raw_clips.len(), 1);
        assert_eq!(raw_clips[0].0, "orgasm_01.wav");

        // 2. Pre-filter skips `slap_01.wav` without dropping `orgasm_01.wav`!
        let mut ress = Vec::new();
        ress.extend_from_slice(&fsb_slap);
        ress.extend_from_slice(&fsb_org);
        let bundle = build_synthetic_unityfs_bundle(
            &[("CAB-v2", b"dummy"), ("CAB-v2.resS", &ress)],
            false,
        );
        let (seen, kept) = extract_voicebundle_clips_filtered(&bundle, "v2", &tbl, 32, |name| {
            (!name.contains("slap")).then_some(2u8)
        });
        assert_eq!(seen, 2);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].0, "orgasm_01.wav");

        // 3. Magic-byte `.var` scanner detects non-`.voicebundle` VAMMoan 2 `.audiobundle` /
        //    `.vmaudio` entries AND sorts vocal bundles BEFORE `voices-shared`!
        let shared_bundle = build_synthetic_unityfs_bundle(
            &[("CAB-sh", b"dummy"), ("CAB-sh.resS", &fsb_slap)],
            false,
        );
        let files: [(&[u8], &[u8]); 3] = [
            (b"Custom/Scripts/VAMMoan/audio/voices-shared.audiobundle", &shared_bundle),
            (b"Custom/Scripts/VAMMoan2/data/alice.vmaudio", &bundle),
            (b"Custom/Scripts/VAMMoan2/voices.json", br#"{"orgasm":["orgasm_01"]}"#),
        ];
        let mut zip = Vec::new();
        let mut cd = Vec::new();
        for (name, data) in files {
            let off = zip.len() as u32;
            zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
            zip.extend_from_slice(&20u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(name);
            zip.extend_from_slice(data);

            cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&off.to_le_bytes());
            cd.extend_from_slice(name);
        }
        let cd_off = zip.len() as u32;
        let cd_len = cd.len() as u32;
        zip.extend_from_slice(&cd);
        zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
        zip.extend_from_slice(&cd_len.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());

        let assets = crate::vam_parser::extract_var_voice_assets(&zip, 16 * 1024 * 1024);
        assert_eq!(assets.bundles.len(), 2);
        // Vocal bundle MUST sort BEFORE `voices-shared`!
        assert!(assets.bundles[0].0.contains("alice.vmaudio"));
        assert!(assets.bundles[1].0.contains("voices-shared"));
        assert_eq!(assets.hint_files.len(), 1);
    }
}
