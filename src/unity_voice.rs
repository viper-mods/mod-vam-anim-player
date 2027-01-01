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
// 3. `CAB-*` AudioClip Resource Name Indexer & `voice.jsondb` Hint Parser
// =================================================================================================

/// Scans a Unity `CAB-*` SerializedFile for `AudioClip` `m_Resource` descriptors
/// (`archive:/CAB-.../CAB-....resS` + 4-byte-aligned `(m_Offset: u64 LE, m_Size: u64 LE)`) and
/// recovers each clip's `m_Name` string right before it!
fn index_cab_audioclips(cab: &[u8]) -> Vec<(u64, u64, String)> {
    let mut out = Vec::new();
    let needle = b"archive:/";
    let mut i = 0usize;
    while i + needle.len() + 16 < cab.len() {
        if &cab[i..i + needle.len()] == needle {
            // Confirm length-prefixed Unity string (`u32 LE` immediately before `archive:/`)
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
                                    // Walk backward 28..160 bytes for the `AudioClip` `m_Name`
                                    // (`u32 len` + ASCII/UTF-8 clip name right before AudioClip fields).
                                    let name = find_preceding_unity_name(cab, i - 4)
                                        .unwrap_or_else(|| format!("clip_{res_off}"));
                                    out.push((res_off, res_sz, name));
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
    out
}

fn find_preceding_unity_name(cab: &[u8], resource_len_pos: usize) -> Option<String> {
    // In Unity 2018 AudioClip layout: `m_Name` (4-byte aligned string) is followed by ~32..48 bytes
    // of scalar fields (`m_LoadType`, `m_Channels`, `m_Frequency`, `m_BitsPerSample`, `m_Length`,
    // flags, `m_CompressionFormat`) immediately before `m_Resource.m_Source`!
    let min_pos = resource_len_pos.saturating_sub(180);
    let max_pos = resource_len_pos.saturating_sub(24);
    let mut p = max_pos & !3;
    while p >= min_pos + 4 {
        let len = u32::from_le_bytes([cab[p], cab[p + 1], cab[p + 2], cab[p + 3]]) as usize;
        if len >= 2 && len <= 96 && p + 4 + len <= resource_len_pos {
            let sbytes = &cab[p + 4..p + 4 + len];
            if sbytes
                .iter()
                .all(|&b| b.is_ascii_graphic() || b == b' ')
            {
                let aligned_end = p + 4 + ((len + 3) & !3);
                let gap = resource_len_pos.saturating_sub(aligned_end);
                if gap >= 20 && gap <= 64 {
                    if let Ok(s) = core::str::from_utf8(sbytes) {
                        if s.bytes().any(|b| b.is_ascii_alphabetic()) {
                            return Some(String::from(s));
                        }
                    }
                }
            }
        }
        if p < 4 {
            break;
        }
        p -= 4;
    }
    None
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

/// Parses one `FSB5` container at `blob[0..]` and returns `(total_fsb5_bytes, extracted_clips)`
/// where each clip is `(name_with_ext, playable_ogg_wav_or_mp3_bytes)`.
pub fn parse_fsb5_bank(
    blob: &[u8],
    fallback_name: &str,
    vorbis_table: &FmodVorbisTable,
) -> Option<(usize, Vec<(String, Vec<u8>)>)> {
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
    for (idx, m) in metas.into_iter().enumerate() {
        let s0 = data_start.saturating_add(m.data_offset);
        let s1 = s0.saturating_add(m.data_size);
        if s1 > total_size || m.data_size == 0 {
            continue;
        }
        let sample_slice = &blob[s0..s1];
        let base_name = if !m.name.is_empty() {
            m.name
        } else if num_streams == 1 {
            String::from(fallback_name)
        } else {
            format!("{fallback_name}_{idx}")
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
                        out.push((format!("{base_name}.ogg"), ogg));
                    }
                }
            }
            1..=5 => {
                if let Some(wav) = wrap_pcm_to_wav(sample_slice, m.sample_rate, m.channels, format) {
                    out.push((format!("{base_name}.wav"), wav));
                }
            }
            11 => {
                out.push((format!("{base_name}.mp3"), sample_slice.to_vec()));
            }
            _ => {}
        }
    }

    Some((total_size, out))
}

/// Extracts playable `(clip_name, audio_bytes)` clips from a UnityFS `.voicebundle` / `.assetbundle`!
pub fn extract_voicebundle_clips(
    bundle_bytes: &[u8],
    bundle_hint: &str,
    vorbis_table: &FmodVorbisTable,
    max_clips: usize,
) -> Vec<(String, Vec<u8>)> {
    let Some(nodes) = unpack_unityfs(bundle_bytes) else {
        return Vec::new();
    };

    // 1. Collect AudioClip `(resS_offset, resS_size) -> m_Name` index from all `CAB-*` nodes.
    let mut name_index: Vec<(u64, u64, String)> = Vec::new();
    for (path, bytes) in &nodes {
        let lo = path.to_ascii_lowercase();
        if !lo.ends_with(".ress") && !lo.ends_with(".resource") {
            name_index.extend(index_cab_audioclips(bytes));
        }
    }

    // 2. Scan every `.resS` / `.resource` stream (and CAB fallback) for `FSB5` banks!
    let mut out = Vec::new();
    for (path, bytes) in &nodes {
        if out.len() >= max_clips {
            break;
        }
        let lo = path.to_ascii_lowercase();
        let is_res = lo.ends_with(".ress") || lo.ends_with(".resource");
        if !is_res && !nodes.iter().any(|(p2, _)| p2.to_ascii_lowercase().ends_with(".ress")) {
            // Fallback: scan CAB itself if audio wasn't streamed to `.resS`.
        } else if !is_res {
            continue;
        }

        let mut i = 0usize;
        while i + 60 <= bytes.len() && out.len() < max_clips {
            if bytes[i] == b'F' && &bytes[i..i + 4] == b"FSB5" {
                let fallback = name_index
                    .iter()
                    .find(|&&(off, _, _)| off == i as u64)
                    .map(|(_, _, n)| n.as_str())
                    .unwrap_or(bundle_hint);
                if let Some((used, clips)) = parse_fsb5_bank(&bytes[i..], fallback, vorbis_table) {
                    for (cn, cb) in clips {
                        if out.len() >= max_clips {
                            break;
                        }
                        out.push((cn, cb));
                    }
                    i += used.max(4);
                    continue;
                }
            }
            i += 1;
        }
    }
    out
}

/// Parses lightweight `(clip_stem_lower, category_hint)` hints from VAMMoan's `voice.jsondb`!
/// Handles both JSON-array `{"path": ".../clip.ogg", "category": "blowjob"}` and keyed category
/// maps `{"breathing": ["clip1", ...], "intensity1": [...], "orgasm": [...]}`.
pub fn parse_voice_jsondb_hints(json_bytes: &[u8]) -> Vec<(String, String)> {
    let Ok(txt) = core::str::from_utf8(json_bytes) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut cur_cat = String::new();
    let mut last_path = String::new();

    for line in txt.lines() {
        let t = line.trim();
        let lo = t.to_ascii_lowercase();

        // 1. Object fields (`"path"` and/or `"category"`, possibly on the SAME line!).
        let has_cat = lo.find("\"category\"");
        let has_path = lo.find("\"path\"");
        if has_cat.is_some() || has_path.is_some() {
            if let Some(pos) = has_cat {
                if let Some(val) = extract_json_str_after(&t[pos + 10..]) {
                    cur_cat = val;
                    if !last_path.is_empty() {
                        out.push((stem_lower(&last_path), cur_cat.clone()));
                        last_path.clear();
                    }
                }
            }
            if let Some(pos) = has_path {
                if let Some(val) = extract_json_str_after(&t[pos + 6..]) {
                    if !cur_cat.is_empty() {
                        out.push((stem_lower(&val), cur_cat.clone()));
                    } else {
                        last_path = val;
                    }
                }
            }
            continue;
        }

        // 2. Category array header (`"breathing": [` or inline `"breathing": ["a", "b"]`).
        if let Some(br_open) = t.find('[') {
            if t.starts_with('"') {
                if let Some(endq) = t[1..].find('"') {
                    let key = &t[1..1 + endq];
                    let klo = key.to_ascii_lowercase();
                    if klo.contains("breath")
                        || klo.contains("kiss")
                        || klo.contains("bj")
                        || klo.contains("blow")
                        || klo.contains("oral")
                        || klo.contains("squish")
                        || klo.contains("slap")
                        || klo.contains("orgasm")
                        || klo.contains("climax")
                        || klo.contains("intens")
                        || klo.contains("moan")
                    {
                        cur_cat = String::from(key);
                        // Also extract any inline quoted elements on the same line inside `[...]`.
                        let after = &t[br_open + 1..];
                        let slice = after.split(']').next().unwrap_or(after);
                        let mut rest = slice;
                        while let Some(q1) = rest.find('"') {
                            let r2 = &rest[q1 + 1..];
                            let Some(q2) = r2.find('"') else { break };
                            let item = &r2[..q2];
                            if !item.is_empty() {
                                out.push((stem_lower(item), cur_cat.clone()));
                            }
                            rest = &r2[q2 + 1..];
                        }
                        if after.contains(']') {
                            cur_cat.clear();
                        }
                    } else {
                        cur_cat.clear();
                    }
                }
            }
            continue;
        }

        if t.contains(']') {
            cur_cat.clear();
            continue;
        }

        // 3. Multi-line array element `"skye_br_01",`.
        if !cur_cat.is_empty() && t.starts_with('"') && !t.contains(':') {
            if let Some(endq) = t[1..].find('"') {
                let item = &t[1..1 + endq];
                if !item.is_empty() {
                    out.push((stem_lower(item), cur_cat.clone()));
                }
            }
        }
    }
    out
}

fn extract_json_str_after(s: &str) -> Option<String> {
    let colon = s.find(':')?;
    let rest = s[colon + 1..].trim_start();
    let q1 = rest.find('"')?;
    let rest2 = &rest[q1 + 1..];
    let q2 = rest2.find('"')?;
    Some(String::from(&rest2[..q2]))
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
    }
}
