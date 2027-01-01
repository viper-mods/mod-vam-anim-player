//! Zero-IAT-import real-time VaM Scene Audio & VAMMoan voice engine (`#![no_std]` + `alloc`).
//!
//! - Decodes `.ogg` (Ogg Vorbis via pure-Rust `rustb-vorbis`), `.mp3` (via `nanomp3-core`),
//!   and `.wav` (8/16/24-bit PCM & IEEE float) directly from memory with ZERO Windows codec deps!
//! - Streams compressed audio directly from `.var` ZIP archives (`SELF:/...` or sibling dependency
//!   `.var` packages), loose `Custom/Sounds/` folders, and `mods\vam_anims\voices\` / `vammoan\`!
//! - Mixes up to 6 simultaneous channels (Music + Drums + SFX + VAMMoan Voice + Squishes) at
//!   44.1 kHz stereo on a lightweight dedicated `winmm.dll` `waveOut` thread resolved dynamically
//!   via PEB (`imports=0`, `tls=False`, zero game-thread hitches!).

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use crate::unity_voice::{
    extract_persona_from_path_or_name, is_sfx_clip_path, PersonaKind, VoiceHint,
};
use crate::vam_parser::{
    AudioTriggerEvent, AudioTriggerKind, MoanState, MoanTriggerEvent, UrlAudioClip, VamMoanConfig,
};

pub const OUTPUT_RATE: u32 = 44_100;
/// 20 ms per ring buffer (`882` stereo frames = `1764` `i16` samples = `3528` bytes).
pub const MIX_FRAMES: usize = 882;
pub const MAX_MIX_CHANNELS: usize = 7;
/// Channel slots:
/// - `0..4`: VaM scene music / drums / AudioSource SFX
/// - `4` (`CH_VOICE`): VAMMoan Vocals (moans / breathing / orgasm / one-liners)
/// - `5` (`CH_SQUISH`): Skin Slap / Wet Squish / Impact SFX (`psl*`, `spk*`, `sq*`, `sqp*`)
/// - `6` (`CH_ORAL`): Concurrent Oral / Wet Mouth / Licking / Kissing SFX (BJ, Cunnilingus, 69!)
pub const CH_VOICE: usize = 4;
pub const CH_SQUISH: usize = 5;
pub const CH_ORAL: usize = 6;

// =================================================================================================
// 1. Pure-Rust Streaming Decoders (Ogg Vorbis, MP3, WAV)
// =================================================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioCodec {
    OggVorbis,
    Mp3,
    Wav,
}

impl AudioCodec {
    pub fn detect(name_hint: &str, bytes: &[u8]) -> Option<Self> {
        if bytes.len() >= 4 && &bytes[0..4] == b"OggS" {
            return Some(Self::OggVorbis);
        }
        if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            return Some(Self::Wav);
        }
        if bytes.len() >= 3 && (&bytes[0..3] == b"ID3" || (bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0)) {
            return Some(Self::Mp3);
        }
        let lo = name_hint.to_ascii_lowercase();
        if lo.ends_with(".ogg") {
            Some(Self::OggVorbis)
        } else if lo.ends_with(".wav") {
            Some(Self::Wav)
        } else if lo.ends_with(".mp3") {
            Some(Self::Mp3)
        } else {
            None
        }
    }
}

/// Self-contained streaming Ogg Vorbis decoder owning its compressed backing slice.
/// Drop order invariant: `vorbis` MUST be dropped before `_backing` (enforced explicitly in `Drop`).
struct OwnedVorbis {
    vorbis: Option<rustb_vorbis::Vorbis<'static>>,
    _backing: Box<[u8]>,
    sample_rate: u32,
}

// SAFETY: `OwnedVorbis` owns `_backing` exclusively and is only mutated on the audio thread.
unsafe impl Send for OwnedVorbis {}

impl Drop for OwnedVorbis {
    fn drop(&mut self) {
        // Explicitly drop the borrowing decoder BEFORE `_backing` is freed!
        self.vorbis = None;
    }
}

impl OwnedVorbis {
    fn new(data: Vec<u8>) -> Option<Self> {
        let backing = data.into_boxed_slice();
        let static_slice: &'static [u8] =
            unsafe { core::slice::from_raw_parts(backing.as_ptr(), backing.len()) };
        let v = rustb_vorbis::Vorbis::open(static_slice).ok()?;
        let info = v.info();
        if info.sample_rate == 0 || info.channels == 0 {
            return None;
        }
        Some(Self {
            vorbis: Some(v),
            _backing: backing,
            sample_rate: info.sample_rate,
        })
    }

    fn restart(&mut self) -> bool {
        self.vorbis = None;
        let static_slice: &'static [u8] =
            unsafe { core::slice::from_raw_parts(self._backing.as_ptr(), self._backing.len()) };
        if let Ok(v) = rustb_vorbis::Vorbis::open(static_slice) {
            self.vorbis = Some(v);
            true
        } else {
            false
        }
    }

    /// Reads interleaved stereo `f32` (`[-1.0..1.0]`) frames into `dst_lr`. Returns frames decoded.
    fn decode_stereo_chunk(&mut self, dst_lr: &mut Vec<f32>, want_frames: usize) -> usize {
        let Some(v) = self.vorbis.as_mut() else {
            return 0;
        };
        let mut tmp = [0i16; 2048];
        let max_frames = want_frames.min(tmp.len() / 2);
        let n = v.get_samples_short_interleaved(2, &mut tmp[..max_frames * 2]);
        dst_lr.clear();
        const INV: f32 = 1.0 / 32768.0;
        for i in 0..(n * 2) {
            dst_lr.push((tmp[i] as f32) * INV);
        }
        n
    }
}

struct OwnedMp3 {
    data: Vec<u8>,
    pos: usize,
    dec: nanomp3_core::Decoder,
    sample_rate: u32,
}

impl OwnedMp3 {
    fn new(data: Vec<u8>) -> Option<Self> {
        let mut dec = nanomp3_core::Decoder::new();
        let mut pos = skip_id3v2(&data);
        // Probe first valid MP3 frame to read sample_rate.
        let mut pcm = [0i16; 2304];
        let mut sr = 0u32;
        for _ in 0..8 {
            if pos >= data.len() {
                break;
            }
            let (used, res) = dec.decode(&data[pos..], &mut pcm);
            if used == 0 {
                break;
            }
            if let Ok(info) = res {
                sr = info.sample_rate;
                break;
            }
            pos += used;
        }
        if sr == 0 {
            return None;
        }
        let dec_fresh = nanomp3_core::Decoder::new();
        Some(Self {
            pos: skip_id3v2(&data),
            data,
            dec: dec_fresh,
            sample_rate: sr,
        })
    }

    fn restart(&mut self) {
        self.pos = skip_id3v2(&self.data);
        self.dec = nanomp3_core::Decoder::new();
    }

    fn decode_stereo_chunk(&mut self, dst_lr: &mut Vec<f32>) -> usize {
        dst_lr.clear();
        let mut pcm = [0i16; 2304];
        const INV: f32 = 1.0 / 32768.0;
        while self.pos < self.data.len() {
            let (used, res) = self.dec.decode(&self.data[self.pos..], &mut pcm);
            if used == 0 {
                self.pos = self.data.len();
                break;
            }
            self.pos += used;
            if let Ok(info) = res {
                let ch = info.channels.num() as usize;
                let samples = info.samples_produced;
                if ch == 1 {
                    for i in 0..samples {
                        let s = (pcm[i] as f32) * INV;
                        dst_lr.push(s);
                        dst_lr.push(s);
                    }
                    return samples;
                } else if ch >= 2 {
                    for i in 0..samples {
                        dst_lr.push((pcm[i * 2] as f32) * INV);
                        dst_lr.push((pcm[i * 2 + 1] as f32) * INV);
                    }
                    return samples;
                }
            }
        }
        0
    }
}

fn skip_id3v2(data: &[u8]) -> usize {
    if data.len() >= 10 && &data[0..3] == b"ID3" {
        let sz = (((data[6] & 0x7F) as usize) << 21)
            | (((data[7] & 0x7F) as usize) << 14)
            | (((data[8] & 0x7F) as usize) << 7)
            | ((data[9] & 0x7F) as usize);
        (10 + sz).min(data.len())
    } else {
        0
    }
}

struct OwnedWav {
    data: Vec<u8>,
    data_start: usize,
    data_end: usize,
    pos: usize,
    sample_rate: u32,
    channels: u16,
    bits: u16,
    is_float: bool,
}

impl OwnedWav {
    fn new(data: Vec<u8>) -> Option<Self> {
        if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
            return None;
        }
        let mut p = 12usize;
        let mut fmt_tag = 0u16;
        let mut channels = 0u16;
        let mut sample_rate = 0u32;
        let mut bits = 0u16;
        let mut data_start = 0usize;
        let mut data_end = 0usize;

        while p + 8 <= data.len() {
            let id = &data[p..p + 4];
            let sz = u32::from_le_bytes([data[p + 4], data[p + 5], data[p + 6], data[p + 7]]) as usize;
            let body = p + 8;
            let end = body.saturating_add(sz).min(data.len());
            if id == b"fmt " && body + 16 <= end {
                fmt_tag = u16::from_le_bytes([data[body], data[body + 1]]);
                channels = u16::from_le_bytes([data[body + 2], data[body + 3]]);
                sample_rate = u32::from_le_bytes([
                    data[body + 4],
                    data[body + 5],
                    data[body + 6],
                    data[body + 7],
                ]);
                bits = u16::from_le_bytes([data[body + 14], data[body + 15]]);
            } else if id == b"data" {
                data_start = body;
                data_end = end;
                break;
            }
            p = end + (sz & 1);
        }
        let is_float = fmt_tag == 3;
        if !(fmt_tag == 1 || is_float) || channels == 0 || channels > 8 || sample_rate == 0 {
            return None;
        }
        if !matches!(bits, 8 | 16 | 24 | 32) || data_end <= data_start {
            return None;
        }
        Some(Self {
            data,
            data_start,
            data_end,
            pos: data_start,
            sample_rate,
            channels,
            bits,
            is_float,
        })
    }

    fn restart(&mut self) {
        self.pos = self.data_start;
    }

    fn decode_stereo_chunk(&mut self, dst_lr: &mut Vec<f32>, want_frames: usize) -> usize {
        dst_lr.clear();
        let bps = (self.bits as usize) / 8;
        let frame_bytes = bps * (self.channels as usize);
        if frame_bytes == 0 {
            return 0;
        }
        let avail = (self.data_end.saturating_sub(self.pos)) / frame_bytes;
        let n = avail.min(want_frames);
        let read_s = |buf: &[u8], off: usize, bits: u16, is_float: bool| -> f32 {
            match bits {
                8 => ((buf[off] as f32) - 128.0) / 128.0,
                16 => i16::from_le_bytes([buf[off], buf[off + 1]]) as f32 / 32768.0,
                24 => {
                    let s = ((buf[off] as i32) << 8)
                        | ((buf[off + 1] as i32) << 16)
                        | ((buf[off + 2] as i32) << 24);
                    (s as f32) / 2_147_483_648.0
                }
                32 if is_float => {
                    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
                        .clamp(-1.0, 1.0)
                }
                32 => {
                    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as f32
                        / 2_147_483_648.0
                }
                _ => 0.0,
            }
        };
        for _ in 0..n {
            let l = read_s(&self.data, self.pos, self.bits, self.is_float);
            let r = if self.channels >= 2 {
                read_s(&self.data, self.pos + bps, self.bits, self.is_float)
            } else {
                l
            };
            dst_lr.push(l);
            dst_lr.push(r);
            self.pos += frame_bytes;
        }
        n
    }
}

enum DecoderKind {
    Ogg(OwnedVorbis),
    Mp3(OwnedMp3),
    Wav(OwnedWav),
}

impl DecoderKind {
    fn open(name_hint: &str, bytes: Vec<u8>) -> Option<Self> {
        match AudioCodec::detect(name_hint, &bytes)? {
            AudioCodec::OggVorbis => OwnedVorbis::new(bytes).map(Self::Ogg),
            AudioCodec::Mp3 => OwnedMp3::new(bytes).map(Self::Mp3),
            AudioCodec::Wav => OwnedWav::new(bytes).map(Self::Wav),
        }
    }

    fn sample_rate(&self) -> u32 {
        match self {
            Self::Ogg(o) => o.sample_rate,
            Self::Mp3(m) => m.sample_rate,
            Self::Wav(w) => w.sample_rate,
        }
    }

    fn restart(&mut self) -> bool {
        match self {
            Self::Ogg(o) => o.restart(),
            Self::Mp3(m) => {
                m.restart();
                true
            }
            Self::Wav(w) => {
                w.restart();
                true
            }
        }
    }

    fn decode_chunk(&mut self, dst_lr: &mut Vec<f32>) -> usize {
        match self {
            Self::Ogg(o) => o.decode_stereo_chunk(dst_lr, 1024),
            Self::Mp3(m) => m.decode_stereo_chunk(dst_lr),
            Self::Wav(w) => w.decode_stereo_chunk(dst_lr, 1024),
        }
    }
}

// =================================================================================================
// 2. Real-Time 6-Channel Software Mixer (Linear Resampling + Soft Limiting)
// =================================================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixGroup {
    Music,
    Voice,
}

pub struct MixChannel {
    dec: DecoderKind,
    looped: bool,
    group: MixGroup,
    gain: f32,
    pitch: f32,
    buf_lr: Vec<f32>,
    buf_frames: usize,
    pos_frac: f64,
    prev_l: f32,
    prev_r: f32,
}

impl MixChannel {
    pub fn new(
        name_hint: &str,
        bytes: Vec<u8>,
        looped: bool,
        group: MixGroup,
        gain: f32,
        pitch: f32,
    ) -> Option<Self> {
        let dec = DecoderKind::open(name_hint, bytes)?;
        Some(Self {
            dec,
            looped,
            group,
            gain: gain.clamp(0.0, 2.0),
            pitch: pitch.clamp(0.25, 2.5),
            buf_lr: Vec::with_capacity(2048),
            buf_frames: 0,
            pos_frac: 0.0,
            prev_l: 0.0,
            prev_r: 0.0,
        })
    }

    fn refill(&mut self) -> bool {
        let n = self.dec.decode_chunk(&mut self.buf_lr);
        if n > 0 {
            self.buf_frames = n;
            return true;
        }
        if self.looped && self.dec.restart() {
            let n2 = self.dec.decode_chunk(&mut self.buf_lr);
            if n2 > 0 {
                self.buf_frames = n2;
                return true;
            }
        }
        self.buf_frames = 0;
        false
    }

    /// Mixes `frames` stereo samples into `accum_lr` (length `frames * 2`), returning `false` at EOF.
    pub fn mix_into(&mut self, accum_lr: &mut [f32], frames: usize, rate_mult: f32, group_vol: f32) -> bool {
        let vol = (self.gain * group_vol).clamp(0.0, 2.0);
        let step = ((self.dec.sample_rate() as f64) * (self.pitch as f64) * (rate_mult as f64))
            / (OUTPUT_RATE as f64);
        let step = step.clamp(0.1, 8.0);

        for i in 0..frames {
            while self.pos_frac >= (self.buf_frames as f64) {
                if self.buf_frames > 0 {
                    self.prev_l = self.buf_lr[(self.buf_frames - 1) * 2];
                    self.prev_r = self.buf_lr[(self.buf_frames - 1) * 2 + 1];
                    self.pos_frac -= self.buf_frames as f64;
                } else {
                    self.pos_frac = 0.0;
                }
                if !self.refill() {
                    return false;
                }
            }
            let idx = self.pos_frac as usize;
            let frac = (self.pos_frac - (idx as f64)) as f32;
            let (l0, r0) = if idx == 0 {
                (self.prev_l, self.prev_r)
            } else {
                (self.buf_lr[(idx - 1) * 2], self.buf_lr[(idx - 1) * 2 + 1])
            };
            let l1 = self.buf_lr[idx * 2];
            let r1 = self.buf_lr[idx * 2 + 1];
            let l = l0 + (l1 - l0) * frac;
            let r = r0 + (r1 - r0) * frac;
            accum_lr[i * 2] += l * vol;
            accum_lr[i * 2 + 1] += r * vol;
            self.pos_frac += step;
        }
        true
    }
}

pub struct SoftwareMixer {
    pub channels: [Option<MixChannel>; MAX_MIX_CHANNELS],
    pub music_vol: f32,
    pub voice_vol: f32,
    pub speed: f32,
    pub paused: bool,
    /// Real-time smoothed vocal-channel RMS lip-sync envelope (`0.0..=1.0`) updated every 20 ms!
    pub lipsync_env: f32,
    accum: Vec<f32>,
    voice_accum: Vec<f32>,
}

impl SoftwareMixer {
    pub fn new() -> Self {
        Self {
            channels: [None, None, None, None, None, None, None],
            music_vol: 0.70,
            voice_vol: 0.85,
            speed: 1.0,
            paused: false,
            lipsync_env: 0.0,
            accum: vec![0.0f32; MIX_FRAMES * 2],
            voice_accum: vec![0.0f32; MIX_FRAMES * 2],
        }
    }

    pub fn has_active(&self) -> bool {
        self.channels.iter().any(|c| c.is_some())
    }

    pub fn stop_all(&mut self) {
        for c in &mut self.channels {
            *c = None;
        }
        self.lipsync_env = 0.0;
    }

    /// Renders `out_i16.len() / 2` stereo 16-bit PCM frames with soft limiting and updates
    /// `self.lipsync_env` (`0.0..=1.0`) from the active `CH_VOICE` vocal waveform!
    pub fn render_i16(&mut self, out_i16: &mut [i16]) {
        let frames = out_i16.len() / 2;
        if self.paused || !self.has_active() {
            out_i16.fill(0);
            self.lipsync_env *= 0.65;
            if self.lipsync_env < 0.005 {
                self.lipsync_env = 0.0;
            }
            return;
        }
        if self.accum.len() < frames * 2 {
            self.accum.resize(frames * 2, 0.0);
        }
        if self.voice_accum.len() < frames * 2 {
            self.voice_accum.resize(frames * 2, 0.0);
        }
        for s in &mut self.accum[..frames * 2] {
            *s = 0.0;
        }
        let mut voice_sq_sum = 0.0f32;
        for (slot_idx, slot) in self.channels.iter_mut().enumerate() {
            if let Some(ch) = slot.as_mut() {
                let (gvol, rmult) = match ch.group {
                    MixGroup::Music => (self.music_vol, self.speed),
                    MixGroup::Voice => (self.voice_vol, 1.0),
                };
                if slot_idx == CH_VOICE {
                    for s in &mut self.voice_accum[..frames * 2] {
                        *s = 0.0;
                    }
                    let alive =
                        ch.mix_into(&mut self.voice_accum[..frames * 2], frames, rmult, gvol);
                    for i in 0..(frames * 2) {
                        let v = self.voice_accum[i];
                        voice_sq_sum += v * v;
                        self.accum[i] += v;
                    }
                    if !alive {
                        *slot = None;
                    }
                } else {
                    let alive = ch.mix_into(&mut self.accum[..frames * 2], frames, rmult, gvol);
                    if !alive {
                        *slot = None;
                    }
                }
            }
        }
        // Compute vocal RMS -> smooth attack/release envelope (`attack ~35 ms, release ~95 ms`).
        let rms = if frames > 0 && voice_sq_sum > 0.0 {
            crate::math3d::sqrt_f32(voice_sq_sum / ((frames * 2) as f32))
        } else {
            0.0
        };
        let norm_rms = (rms * 4.2).clamp(0.0, 1.0);
        let target_env = crate::math3d::sqrt_f32(norm_rms).clamp(0.0, 1.0);
        let alpha = if target_env > self.lipsync_env { 0.58 } else { 0.24 };
        self.lipsync_env += (target_env - self.lipsync_env) * alpha;
        if self.lipsync_env < 0.005 {
            self.lipsync_env = 0.0;
        }

        for i in 0..(frames * 2) {
            let x = self.accum[i];
            // Soft saturating limiter (`|y| < 1.0` smoothly without digital harsh clipping)
            let ax = if x < 0.0 { -x } else { x };
            let y = if ax <= 0.80 {
                x
            } else {
                let excess = ax - 0.80;
                let s = 0.80 + (0.195 * excess) / (0.195 + excess);
                if x < 0.0 { -s } else { s }
            };
            out_i16[i] = (y.clamp(-1.0, 1.0) * 32767.0) as i16;
        }
    }
}

// =================================================================================================
// 3. VAMMoan v1 & v2 Voice Classification & Timeline Synchronizer
// =================================================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum VoiceBucket {
    Breathing = 0,
    Kissing = 1,
    Blowjob = 2,
    Intensity0 = 3,
    Intensity1 = 4,
    Intensity2 = 5,
    Intensity3 = 6,
    Intensity4 = 7,
    Orgasm = 8,
    Squish = 9,
    OneLiner = 10,
}

pub const NUM_VOICE_BUCKETS: usize = 11;

impl VoiceBucket {
    pub fn from_moan_state(st: MoanState) -> Option<Self> {
        match st {
            MoanState::Disabled => None,
            MoanState::Breathing => Some(Self::Breathing),
            MoanState::Kissing => Some(Self::Kissing),
            MoanState::Blowjob => Some(Self::Blowjob),
            MoanState::Intensity0 => Some(Self::Intensity0),
            MoanState::Intensity1 => Some(Self::Intensity1),
            MoanState::Intensity2 => Some(Self::Intensity2),
            MoanState::Intensity3 => Some(Self::Intensity3),
            MoanState::Intensity4 => Some(Self::Intensity4),
            MoanState::Orgasm => Some(Self::Orgasm),
            MoanState::OneLiner => Some(Self::OneLiner),
        }
    }

    pub const fn short_tag(self) -> &'static str {
        match self {
            Self::Breathing => "br",
            Self::Kissing => "ks",
            Self::Blowjob => "bj",
            Self::Intensity0 => "i0",
            Self::Intensity1 => "i1",
            Self::Intensity2 => "i2",
            Self::Intensity3 => "i3",
            Self::Intensity4 => "i4",
            Self::Orgasm => "og",
            Self::Squish => "sq",
            Self::OneLiner => "ol",
        }
    }

    /// Lip-sync mouth shape style (`0=moan/ooh, 1=breath, 2=orgasm/wide, 3=kiss/pucker, 4=oneliner`).
    pub const fn lipsync_style(self) -> u8 {
        match self {
            Self::Breathing => 1,
            Self::Kissing => 3,
            Self::Orgasm => 2,
            Self::OneLiner => 4,
            _ => 0,
        }
    }

    pub fn cadence_ms(self) -> u64 {
        match self {
            Self::Breathing => 2200,
            Self::Kissing => 1600,
            Self::Blowjob => 1150,
            Self::Intensity0 => 2400,
            Self::Intensity1 => 1800,
            Self::Intensity2 => 1350,
            Self::Intensity3 => 950,
            Self::Intensity4 => 680,
            Self::Orgasm => 480,
            Self::Squish => 540,
            Self::OneLiner => 2800,
        }
    }
}

/// Classifies a voice clip filename / relative path (from `mods\vam_anims\voices\`, `vammoan\`,
/// `voice.jsondb`, Unity `AssetBundle.m_Container`, or a VAMMoan `.var`/`.voicebundle` archive)
/// into a [`VoiceBucket`] (`Breathing`, `Kissing`, `Blowjob`, `Intensity0..4`, `Orgasm`, or `Squish`).
pub fn classify_voice_clip(path_or_name: &str) -> Option<VoiceBucket> {
    let mut l = path_or_name.replace('\\', "/").to_ascii_lowercase();
    // Strip archive/bundle container suffixes so e.g. `voices.voicebundle` never falsely triggers
    // vocal fallback keywords!
    for suffix in [
        ".voicebundle",
        ".audiobundle",
        ".assetbundle",
        ".unity3d",
        ".ogg",
        ".wav",
        ".mp3",
    ] {
        if l.ends_with(suffix) {
            let new_len = l.len() - suffix.len();
            l.truncate(new_len);
        }
    }

    let base = l.rsplit(['/', '\\', ':']).next().unwrap_or(&l);
    let stem = base.rsplit_once('.').map(|(s, _)| s).unwrap_or(base);
    let sb = stem.as_bytes();
    // Strip optional `f-`/`m-`/`f_`/`m_` gender prefix ONLY when followed by a letter (so
    // VAMMoan 1 moan codes like `m_4_91` keep their `m_4_` intact while `f-bj0-05`/`m-bj0-50`
    // strip cleanly!).
    let strip_gender = |s: &'static str| -> Option<&str> {
        let rest = stem.strip_prefix(s)?;
        rest.as_bytes().first().is_some_and(|c| c.is_ascii_alphabetic()).then_some(rest)
    };
    let core_stem = strip_gender("f-")
        .or_else(|| strip_gender("m-"))
        .or_else(|| strip_gender("f_"))
        .or_else(|| strip_gender("m_"))
        .unwrap_or(stem);
    let cb = core_stem.as_bytes();

    // 1. Non-vocal SFX (`psl0/1/2-*`, `spk_*`, `sq0-*`, `sqp0-*`, slaps, spanks, wet squishes,
    //    flesh impacts) ALWAYS checked FIRST so they NEVER pollute vocal moan buckets — while
    //    preserving shared oral/kissing clips inside `/_sfx/` (`f_bj_*`, `f-k0-*`)!
    let is_shared_oral_or_kiss = core_stem.starts_with("bj")
        || core_stem.starts_with("k_")
        || core_stem.starts_with("k-")
        || (core_stem.starts_with('k') && cb.get(1).is_some_and(|c| c.is_ascii_digit()))
        || l.contains("blowjob")
        || l.contains("kiss");
    if !is_shared_oral_or_kiss
        && (is_sfx_clip_path(&l)
            || l.contains("squish")
            || l.contains("squelch")
            || l.contains("wet")
            || l.contains("slap")
            || l.contains("spank")
            || l.contains("smack")
            || l.contains("clap")
            || l.contains("plap")
            || l.contains("fap")
            || l.contains("skin")
            || l.contains("flesh")
            || l.contains("thud")
            || l.contains("impact")
            || l.contains("lub")
            || l.contains("sfx")
            || l.contains("soundfx")
            || l.contains("/fx/")
            || l.contains("_fx_")
            || l.starts_with("fx_")
            || l.contains("hit_")
            || l.contains("_hit"))
    {
        return Some(VoiceBucket::Squish);
    }

    // 2. VAMMoan 2 One-Liners (`oneliners/ol_*` — spoken dirty talk/exclamations with lip-sync!)
    let stem_is_oneliner = core_stem.starts_with("ol_")
        || core_stem.starts_with("ol-")
        || (core_stem.starts_with("ol") && cb.get(2).is_some_and(|c| c.is_ascii_digit()));
    if stem_is_oneliner || l.contains("oneliner") {
        return Some(VoiceBucket::OneLiner);
    }

    // 3. Orgasm / climax (`o_*`, `o-*`, `op_*` [orgasms_perpetual!], `orgasm`, `climax`)
    //    Note: `po-*` = post-orgasm soft breathing/sigh (handled under Breathing below!).
    let stem_is_orgasm = core_stem.starts_with("op_")
        || core_stem.starts_with("op-")
        || (core_stem.starts_with("op") && cb.get(2).is_some_and(|c| c.is_ascii_digit()))
        || core_stem.starts_with("o_")
        || core_stem.starts_with("o-")
        || (core_stem.starts_with('o') && cb.get(1).is_some_and(|c| c.is_ascii_digit()))
        || core_stem.starts_with("og_")
        || core_stem.starts_with("og-")
        || (core_stem.starts_with("og") && cb.get(2).is_some_and(|c| c.is_ascii_digit()))
        || core_stem.starts_with("cl_")
        || core_stem.starts_with("cl-");
    let is_post_orgasm = core_stem.starts_with("po-") || core_stem.starts_with("po_") || l.contains("post_orgasm");
    if !is_post_orgasm
        && (stem_is_orgasm
            || l.contains("orgasm")
            || l.contains("climax")
            || l.contains("cum")
            || l.contains("finish")
            || l.contains("peak")
            || l.contains("ecstasy")
            || l.contains("scream")
            || l.contains("/og")
            || l.contains("_og")
            || l.contains("-og")
            || l.starts_with("og_")
            || l.contains("org_"))
    {
        return Some(VoiceBucket::Orgasm);
    }

    // 4. Oral / blowjob (`f-bj0-05`, `f_bj_0_36`, `m-bj0-50`, `bj_*`, `blowjob`, `oral`)
    if core_stem.starts_with("bj")
        || l.contains("blowjob")
        || l.contains("blow")
        || l.contains("oral")
        || l.contains("gag")
        || l.contains("suck")
        || l.contains("throat")
        || l.contains("slurp")
        || l.contains("lick")
        || l.contains("/bj")
        || l.contains("_bj")
        || l.contains("-bj")
        || l.starts_with("bj")
    {
        return Some(VoiceBucket::Blowjob);
    }

    // 5. Kissing (`k_*`, `k0-*`, `ks*`, `kiss*`)
    let stem_is_kiss = core_stem.starts_with("k_")
        || core_stem.starts_with("k-")
        || (core_stem.starts_with('k') && cb.get(1).is_some_and(|c| c.is_ascii_digit()))
        || core_stem.starts_with("ks_")
        || core_stem.starts_with("ks-")
        || (core_stem.starts_with("ks") && cb.get(2).is_some_and(|c| c.is_ascii_digit()));
    if stem_is_kiss
        || l.contains("kiss")
        || l.contains("smooch")
        || l.contains("makeout")
        || l.contains("/ks")
        || l.contains("_ks")
        || l.starts_with("ks_")
    {
        return Some(VoiceBucket::Kissing);
    }

    // 6. Breathing / panting (VAMMoan 1 & 2 `mbm_*`, `mbn_*`, `bin_*`, `bim_*`, `po-*`, `br*`!)
    let stem_is_breath = is_post_orgasm
        || core_stem.starts_with("mbm_")
        || core_stem.starts_with("mbm-")
        || (core_stem.starts_with("mbm") && cb.get(3).is_some_and(|c| c.is_ascii_digit()))
        || core_stem.starts_with("mbn_")
        || core_stem.starts_with("mbn-")
        || (core_stem.starts_with("mbn") && cb.get(3).is_some_and(|c| c.is_ascii_digit()))
        || core_stem.starts_with("bin_")
        || core_stem.starts_with("bin-")
        || (core_stem.starts_with("bin") && cb.get(3).is_some_and(|c| c.is_ascii_digit()))
        || core_stem.starts_with("bim_")
        || core_stem.starts_with("bim-")
        || (core_stem.starts_with("bim") && cb.get(3).is_some_and(|c| c.is_ascii_digit()))
        || core_stem.starts_with("br_")
        || core_stem.starts_with("br-")
        || (core_stem.starts_with("br") && cb.get(2).is_some_and(|c| c.is_ascii_digit()))
        || (sb.starts_with(b"b_") && sb.get(2).is_some_and(|c| c.is_ascii_digit()));
    if stem_is_breath
        || l.contains("breath")
        || l.contains("pant")
        || l.contains("inhale")
        || l.contains("exhale")
        || l.contains("gasp")
        || l.contains("idle")
        || l.contains("/br")
        || l.contains("_br")
        || l.starts_with("br_")
    {
        return Some(VoiceBucket::Breathing);
    }

    // 7. Intensity 4 -> 0 (handles VAMMoan 1 `m0-*`..`m4-*`, VAMMoan 2 `m_0_*`..`m_4_*` &
    //    `r_0_*`..`r_4_*` [reactions!], `intensity0..4`, `int0..4`, `level0..4`, `_i0..4`, `/0..4/`!)
    let has_compact_moan_tier = |d: u8| -> bool {
        let is_mr = cb.first().is_some_and(|&c| c == b'm' || c == b'r');
        (is_mr && cb.len() >= 3 && cb[1] == b'_' && cb[2] == d && (cb.len() == 3 || cb[3] == b'_' || cb[3] == b'-'))
            || (is_mr && cb.len() >= 2 && cb[1] == d && (cb.len() == 2 || cb[2] == b'-' || cb[2] == b'_'))
    };
    let has_tier = |d: char| -> bool {
        if has_compact_moan_tier(d as u8) {
            return true;
        }
        let pats = [
            format!("intensity{d}"),
            format!("intensity_{d}"),
            format!("intensity-{d}"),
            format!("int{d}"),
            format!("int_{d}"),
            format!("lvl{d}"),
            format!("level{d}"),
            format!("level_{d}"),
            format!("tier{d}"),
            format!("stage{d}"),
            format!("arousal{d}"),
            format!("moan{d}"),
            format!("moan_{d}"),
            format!("/i{d}"),
            format!("_i{d}"),
            format!("-i{d}"),
            format!("/{d}/"),
        ];
        pats.iter().any(|p| l.contains(p.as_str())) || l.starts_with(&format!("i{d}_"))
    };

    if has_tier('4')
        || l.contains("heavy")
        || l.contains("intense")
        || l.contains("loud")
        || l.contains("fast")
        || l.contains("extreme")
        || l.contains("wild")
    {
        return Some(VoiceBucket::Intensity4);
    }
    if has_tier('3')
        || l.contains("hard")
        || l.contains("strong")
        || l.contains("high")
        || l.contains("rough")
    {
        return Some(VoiceBucket::Intensity3);
    }
    if has_tier('2')
        || l.contains("med")
        || l.contains("mid")
        || l.contains("normal")
        || l.contains("moderate")
    {
        return Some(VoiceBucket::Intensity2);
    }
    if has_tier('1')
        || l.contains("soft")
        || l.contains("light")
        || l.contains("low")
        || l.contains("slow")
        || l.contains("mild")
    {
        return Some(VoiceBucket::Intensity1);
    }
    if has_tier('0')
        || l.contains("subtle")
        || l.contains("sigh")
        || l.contains("gentle")
        || l.contains("whisper")
    {
        return Some(VoiceBucket::Intensity0);
    }

    // 7. Generic vocal moan keywords (intentionally does NOT match `"voice"` so bundle names never
    //    hijack uncategorized clips!)
    if l.contains("moan")
        || l.contains("pleasure")
        || l.contains("whimper")
        || l.contains("groan")
        || l.contains("ahh")
        || l.contains("ohh")
        || l.contains("mmm")
    {
        return Some(VoiceBucket::Intensity2);
    }
    None
}

/// Active VAMMoan engine selector (shared across VaM animations and VISF/Intimacy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VamMoanEngineMode {
    /// Automatically prefer VAMMoan 2 if installed & populated, falling back to VAMMoan 1.
    AutoPreferV2,
    /// Use VAMMoan 1 (`hazmhox.vammoan.*.var` / loose voices) exclusively.
    VamMoan1,
    /// Use VAMMoan 2 (`hazmhox.vammoan2*.var`) exclusively.
    VamMoan2,
    /// Disable VAMMoan voices completely.
    Off,
}

impl VamMoanEngineMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::AutoPreferV2 => "Auto (Prefer V2)",
            Self::VamMoan1 => "VAMMoan 1",
            Self::VamMoan2 => "VAMMoan 2",
            Self::Off => "Off",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AutoPreferV2 => "auto",
            Self::VamMoan1 => "vammoan1",
            Self::VamMoan2 => "vammoan2",
            Self::Off => "off",
        }
    }

    pub const fn cycled(self) -> Self {
        match self {
            Self::AutoPreferV2 => Self::VamMoan1,
            Self::VamMoan1 => Self::VamMoan2,
            Self::VamMoan2 => Self::Off,
            Self::Off => Self::AutoPreferV2,
        }
    }

    pub fn parse(s: &str) -> Self {
        let lo = s.trim().to_ascii_lowercase();
        if lo == "vammoan1" || lo == "v1" || lo == "1" {
            Self::VamMoan1
        } else if lo == "vammoan2" || lo == "v2" || lo == "2" {
            Self::VamMoan2
        } else if lo == "off" || lo == "disabled" || lo == "none" || lo == "false" {
            Self::Off
        } else {
            Self::AutoPreferV2
        }
    }
}

/// Returns `true` when an archive/bundle filename belongs to **VAMMoan 2** (e.g.
/// `hazmhox.vammoan2teaser.7.var`, `vamm2teaser.audiobundle`).
#[inline]
pub fn is_vammoan2_archive(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.contains("vammoan2")
        || l.contains("vamm2")
        || l.contains("vammoan_2")
        || l.contains("vammoan-2")
        || l.contains("vam_moan_2")
}

/// Independent fine-tuning configuration for ONE VAMMoan engine (`VAMMoan 1` or `VAMMoan 2`),
/// exposed cleanly in separate in-game menu pages & Launcher HTML UI cards!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VamMoanPackSettings {
    /// `"auto"` = automatically pick the first natural Female persona (never Male or Robot!),
    /// or an exact discovered persona display name (e.g. `"Skye"`, `"Emma"`, `"Male 01"`).
    pub persona: String,
    /// Pack master volume (`0..=100`, default `85`).
    pub volume_pct: u32,
    /// Pitch shift percentage (`75..=130`, default `100` -> `1.00x`).
    pub pitch_pct: u32,
    /// Play breathing / panting clips (`true`).
    pub breathing_enabled: bool,
    /// Relative volume for breathing clips (`0..=100`, default `75`).
    pub breathing_vol_pct: u32,
    /// Play oral / blowjob vocals (`true`).
    pub blowjob_enabled: bool,
    /// Minimum moan intensity tier (`0..=4`, default `0`).
    pub intensity_min: u8,
    /// Maximum moan intensity tier (`0..=4`, default `4`).
    pub intensity_max: u8,
    /// Base moan cadence / cooldown in ms (`600..=4000`, default `1400` -> `1.00x` pacing).
    pub cadence_ms: u32,
    /// Play orgasm / climax vocals (`true`).
    pub orgasm_enabled: bool,
    /// Play squish / skin-slap SFX (`true`).
    pub squish_enabled: bool,
    /// Relative volume for squish / slap SFX (`0..=100`, default `60`).
    pub squish_vol_pct: u32,
}

impl Default for VamMoanPackSettings {
    fn default() -> Self {
        Self {
            persona: String::from("auto"),
            volume_pct: 85,
            pitch_pct: 100,
            breathing_enabled: true,
            breathing_vol_pct: 75,
            blowjob_enabled: true,
            intensity_min: 0,
            intensity_max: 4,
            cadence_ms: 1400,
            orgasm_enabled: true,
            squish_enabled: true,
            squish_vol_pct: 60,
        }
    }
}

impl VamMoanPackSettings {
    /// Applies this pack's toggles, intensity `[min..=max]` clamp, and volume multipliers to a
    /// requested vocal `VoiceBucket`. Returns `Some((mapped_bucket, gain))` or `None` if muted/off.
    pub fn apply_to_vocal_bucket(&self, bucket: VoiceBucket) -> Option<(VoiceBucket, f32)> {
        if self.volume_pct == 0 {
            return None;
        }
        let base_vol = (self.volume_pct.min(100) as f32) * 0.01;
        match bucket {
            VoiceBucket::Breathing => {
                if !self.breathing_enabled || self.breathing_vol_pct == 0 {
                    return None;
                }
                let bv = (self.breathing_vol_pct.min(100) as f32) * 0.01;
                Some((VoiceBucket::Breathing, (base_vol * bv).clamp(0.0, 1.25)))
            }
            VoiceBucket::Kissing => Some((VoiceBucket::Kissing, base_vol)),
            VoiceBucket::Blowjob => {
                if !self.blowjob_enabled {
                    return None;
                }
                Some((VoiceBucket::Blowjob, base_vol))
            }
            VoiceBucket::Orgasm => {
                if !self.orgasm_enabled {
                    return None;
                }
                Some((VoiceBucket::Orgasm, base_vol))
            }
            VoiceBucket::OneLiner => Some((VoiceBucket::OneLiner, base_vol)),
            VoiceBucket::Intensity0
            | VoiceBucket::Intensity1
            | VoiceBucket::Intensity2
            | VoiceBucket::Intensity3
            | VoiceBucket::Intensity4 => {
                let lo = self.intensity_min.min(4);
                let hi = self.intensity_max.min(4);
                let (min_t, max_t) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                let raw_t = match bucket {
                    VoiceBucket::Intensity0 => 0u8,
                    VoiceBucket::Intensity1 => 1,
                    VoiceBucket::Intensity2 => 2,
                    VoiceBucket::Intensity3 => 3,
                    _ => 4,
                };
                let clamped = raw_t.clamp(min_t, max_t);
                let out_b = match clamped {
                    0 => VoiceBucket::Intensity0,
                    1 => VoiceBucket::Intensity1,
                    2 => VoiceBucket::Intensity2,
                    3 => VoiceBucket::Intensity3,
                    _ => VoiceBucket::Intensity4,
                };
                Some((out_b, base_vol))
            }
            VoiceBucket::Squish => None,
        }
    }

    #[inline]
    pub fn scale_cadence_ms(&self, base_ms: u64) -> u64 {
        let c = self.cadence_ms.clamp(500, 5000) as u64;
        ((base_ms.saturating_mul(c)) / 1400).clamp(350, 6000)
    }

    #[inline]
    pub fn effective_pitch(&self, scene_pitch: f32) -> f32 {
        let sp = if scene_pitch.is_finite() && scene_pitch > 0.3 {
            scene_pitch
        } else {
            1.0
        };
        (sp * (self.pitch_pct.clamp(75, 130) as f32 * 0.01)).clamp(0.55, 1.85)
    }

    #[inline]
    pub fn squish_gain(&self) -> f32 {
        if !self.squish_enabled || self.volume_pct == 0 || self.squish_vol_pct == 0 {
            0.0
        } else {
            ((self.volume_pct.min(100) as f32) * 0.01)
                * ((self.squish_vol_pct.min(100) as f32) * 0.01)
                * 0.85
        }
    }
}

/// Discovered voice persona summary inside a VAMMoan 1 or VAMMoan 2 pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredPersona {
    pub name: String,
    pub kind: PersonaKind,
    pub clip_count: usize,
    pub bucket_mask: u16,
}

/// Live UI summary exposed to the in-game menu for VAMMoan 1 & VAMMoan 2 settings pages.
#[derive(Clone, Debug, Default)]
pub struct PackUiInfo {
    pub personas: Vec<(String, PersonaKind)>,
    pub active_persona: String,
    pub active_kind: Option<PersonaKind>,
    pub vocal_clips: usize,
    pub sfx_clips: usize,
}

/// Selects the target persona name for a pack:
/// - If `requested` is not `"auto"` and matches a discovered persona (case-insensitive), picks it!
/// - Otherwise (`"auto"` or missing), ALWAYS picks the FIRST natural `PersonaKind::Female` persona
///   (sorted by widest vocal bucket coverage, then name) — NEVER falling into Male or Robot unless
///   a pack literally contains zero Female voices!
pub fn select_persona_for_pack(
    personas: &[DiscoveredPersona],
    requested: &str,
) -> Option<(String, PersonaKind)> {
    if personas.is_empty() {
        return None;
    }
    let req = requested.trim();
    if !req.is_empty() && !req.eq_ignore_ascii_case("auto") {
        if let Some(p) = personas.iter().find(|p| p.name.eq_ignore_ascii_case(req)) {
            return Some((p.name.clone(), p.kind));
        }
    }
    if let Some(f) = personas.iter().find(|p| p.kind == PersonaKind::Female) {
        return Some((f.name.clone(), f.kind));
    }
    personas.first().map(|p| (p.name.clone(), p.kind))
}

/// Returns `true` when `bundle_or_path` belongs to a shared SFX bundle (e.g.
/// `voices-shared.voicebundle`, `sfx`, `slap`, `impact`) whose uncategorized clips MUST NEVER
/// pollute vocal moan buckets!
#[inline]
pub fn is_shared_sfx_bundle(bundle_or_path: &str) -> bool {
    let l = bundle_or_path.to_ascii_lowercase();
    l.contains("shared")
        || l.contains("sfx")
        || l.contains("slap")
        || l.contains("fap")
        || l.contains("impact")
}

/// Classifies a VAMMoan clip into `(VoiceBucket, persona_name, PersonaKind)` using `voice.jsondb`
/// hints + Unity `m_Container` paths + filename codes, strictly isolating every voice persona AND
/// keeping all `psl*`/`sq*`/`sqp*` SFX strictly in `VoiceBucket::Squish`!
pub fn classify_vammoan_clip_detailed(
    name: &str,
    jsondb_hints: &[VoiceHint],
    is_shared_bundle: bool,
    fallback_idx: usize,
) -> (VoiceBucket, String, PersonaKind) {
    let base = name.rsplit(['/', '\\', ':']).next().unwrap_or(name);
    let stem = base
        .rsplit_once('.')
        .map(|(s, _)| s)
        .unwrap_or(base)
        .to_ascii_lowercase();

    let matched_hint = jsondb_hints.iter().find(|h| h.stem == stem);
    let hint_bucket = matched_hint.and_then(|h| classify_voice_clip(&h.category));
    let hint_persona = matched_hint
        .map(|h| h.persona.as_str())
        .filter(|p| !p.is_empty());

    // Direct clip name SFX check ALWAYS overrides stale hints so `psl*`/`sq*`/`sqp*` NEVER leak!
    let direct_name_bucket = classify_voice_clip(name);
    if direct_name_bucket == Some(VoiceBucket::Squish) || is_sfx_clip_path(name) {
        return (
            VoiceBucket::Squish,
            String::from("Shared SFX"),
            PersonaKind::SharedSfx,
        );
    }

    let (persona, kind) = extract_persona_from_path_or_name(name, hint_persona, is_shared_bundle);
    let direct_bucket = direct_name_bucket.or(hint_bucket);

    if is_shared_bundle {
        let b = match direct_bucket {
            Some(VoiceBucket::Kissing) => VoiceBucket::Kissing,
            Some(VoiceBucket::Blowjob) => VoiceBucket::Blowjob,
            _ => VoiceBucket::Squish,
        };
        if b == VoiceBucket::Squish {
            return (b, String::from("Shared SFX"), PersonaKind::SharedSfx);
        }
        return (b, persona, kind);
    }

    if let Some(b) = direct_bucket {
        return (b, persona, kind);
    }

    // Genuinely opaque clip names from a non-shared VOCAL bundle: spread evenly across vocal tiers.
    const VOCAL_FALLBACK: [VoiceBucket; 7] = [
        VoiceBucket::Breathing,
        VoiceBucket::Intensity0,
        VoiceBucket::Intensity1,
        VoiceBucket::Intensity2,
        VoiceBucket::Intensity3,
        VoiceBucket::Intensity4,
        VoiceBucket::Orgasm,
    ];
    (VOCAL_FALLBACK[fallback_idx % VOCAL_FALLBACK.len()], persona, kind)
}

/// Backward-compatible wrapper returning only the [`VoiceBucket`].
#[allow(dead_code)]
pub fn classify_vammoan_clip_with_hints(
    name: &str,
    jsondb_hints: &[(String, String)],
    is_shared_bundle: bool,
    fallback_idx: usize,
) -> VoiceBucket {
    let converted: Vec<VoiceHint> = jsondb_hints
        .iter()
        .map(|(s, c)| VoiceHint {
            stem: s.clone(),
            category: c.clone(),
            persona: String::new(),
        })
        .collect();
    classify_vammoan_clip_detailed(name, &converted, is_shared_bundle, fallback_idx).0
}

/// Maps live paired contact mode (`1=Foreplay, 2=Oral, 3=Vaginal, 4=Anal`) to a fallback
/// `(MoanState, squishes_on)` when a scene doesn't author explicit VAMMoan timeline triggers!
pub const fn fallback_moan_for_contact_mode(contact_mode: i64, oral_role: i64) -> (MoanState, bool) {
    match contact_mode {
        2 if oral_role != 2 => (MoanState::Blowjob, true),
        2 => (MoanState::Intensity2, true),
        3 | 4 => (MoanState::Intensity2, true),
        1 => (MoanState::Breathing, false),
        _ => (MoanState::Disabled, false),
    }
}

/// Scans raw binary bytes (e.g. an uncompressed Unity `.voicebundle` or `.var` blob) for embedded
/// `OggS` or `RIFF..WAVE` streams. Returns up to `max_streams` slices `(name, bytes)`.
pub fn carve_embedded_audio_streams(blob: &[u8], prefix: &str, max_streams: usize) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 28 < blob.len() && out.len() < max_streams {
        if &blob[i..i + 4] == b"RIFF" && &blob[i + 8..i + 12] == b"WAVE" {
            let riff_sz = u32::from_le_bytes([blob[i + 4], blob[i + 5], blob[i + 6], blob[i + 7]]) as usize;
            let total = riff_sz.saturating_add(8);
            if total >= 44 && total <= 4 * 1024 * 1024 && i + total <= blob.len() {
                out.push((format!("{prefix}_{}.wav", out.len()), blob[i..i + total].to_vec()));
                i += total;
                continue;
            }
        } else if &blob[i..i + 4] == b"OggS" && blob[i + 4] == 0 && (blob[i + 5] & 0x02) != 0 {
            // Walk consecutive Ogg pages until EOS (`header_type & 0x04 != 0`) or invalid page.
            let start = i;
            let mut p = i;
            let mut ended = false;
            let mut pages = 0usize;
            while p + 27 <= blob.len() && &blob[p..p + 4] == b"OggS" && pages < 512 {
                let htype = blob[p + 5];
                let segs = blob[p + 26] as usize;
                if p + 27 + segs > blob.len() {
                    break;
                }
                let mut body_len = 0usize;
                for s in 0..segs {
                    body_len += blob[p + 27 + s] as usize;
                }
                let next_p = p + 27 + segs + body_len;
                if next_p > blob.len() || next_p - start > 4 * 1024 * 1024 {
                    break;
                }
                p = next_p;
                pages += 1;
                if (htype & 0x04) != 0 {
                    ended = true;
                    break;
                }
            }
            if ended && p - start >= 512 {
                out.push((format!("{prefix}_{}.ogg", out.len()), blob[start..p].to_vec()));
                i = p;
                continue;
            }
        }
        i += 4;
    }
    out
}

/// Pure timeline trigger evaluator: given `clip_t` & `prev_t` (with loop wrap detection), returns
/// indices into `audio_events` and `moan_events` that fired on this tick!
pub fn collect_fired_triggers(
    prev_t: f32,
    cur_t: f32,
    audio_events: &[AudioTriggerEvent],
    moan_events: &[MoanTriggerEvent],
) -> (Vec<usize>, Vec<usize>, bool) {
    let wrapped = cur_t + 0.25 < prev_t;
    let mut fired_a = Vec::new();
    let mut fired_m = Vec::new();

    for (idx, ev) in audio_events.iter().enumerate() {
        let hit = if prev_t < 0.0 {
            ev.start_sec <= cur_t + 0.05
        } else if wrapped {
            ev.start_sec <= cur_t + 0.05
        } else {
            ev.start_sec > prev_t && ev.start_sec <= cur_t
        };
        if hit {
            fired_a.push(idx);
        }
    }
    for (idx, ev) in moan_events.iter().enumerate() {
        let hit = if prev_t < 0.0 {
            ev.time_sec <= cur_t + 0.05
        } else if wrapped {
            ev.time_sec <= cur_t + 0.05
        } else {
            ev.time_sec > prev_t && ev.time_sec <= cur_t
        };
        if hit {
            fired_m.push(idx);
        }
    }
    (fired_a, fired_m, wrapped)
}

// =================================================================================================
// 3b. VISF / BBC / Hot-CofVIe -> VAMMoan Bridge (`spicy:audio_state` VIper Bus Contract)
// =================================================================================================

/// Heartbeat timeout: if no `spicy:audio_state` update arrives for 2.5 s, auto-stop VISF VAMMoan
/// cleanly so audio can NEVER get stuck!
pub const SPICY_AUDIO_STALE_MS: u64 = 2_500;

/// Canonical intimacy activity resolved from Spicy Manager's `spicy:audio_state`
/// (`activity=` + `oral_role=` + `mode=` + `stage=` fallback for backward compatibility!).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpicyActivity {
    #[default]
    Idle,
    Foreplay,
    Kissing,
    Blowjob,
    Cunnilingus,
    Mutual69,
    Vaginal,
    Anal,
}

impl SpicyActivity {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Foreplay => "Foreplay",
            Self::Kissing => "Kissing",
            Self::Blowjob => "Blowjob",
            Self::Cunnilingus => "Cunnilingus",
            Self::Mutual69 => "Mutual 69",
            Self::Vaginal => "Vaginal",
            Self::Anal => "Anal",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        let lo = s.trim().to_ascii_lowercase();
        match lo.as_str() {
            "idle" | "none" => Some(Self::Idle),
            "foreplay" => Some(Self::Foreplay),
            "kiss" | "kissing" => Some(Self::Kissing),
            "blowjob" | "bj" | "oral" => Some(Self::Blowjob),
            "cunnilingus" | "facesitting" | "m2f" => Some(Self::Cunnilingus),
            "mutual69" | "69" => Some(Self::Mutual69),
            "vaginal" => Some(Self::Vaginal),
            "anal" => Some(Self::Anal),
            _ => None,
        }
    }
}

/// Parsed payload of Spicy Manager's `"spicy:audio_state"` VIper Bus event (v1 & v2 wire format):
/// `active=<0|1>;source=<visf|hc>;mode=<0..4>;oral=<0|1>;oral_role=<0..3>;activity=<...>;arousal=<0..1>;thrust=<0..1>;depth=<0..1>;climax=<0|1>;stage=<name>`
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpicyAudioState {
    pub active: bool,
    pub source: String,
    pub mode: u8,
    pub oral: bool,
    /// `0=None, 1=FemaleToMale (Blowjob), 2=MaleToFemale (Cunnilingus), 3=Mutual69`.
    pub oral_role: u8,
    /// Canonical `activity=` field if emitted by Spicy Manager beta.82+, else `None`.
    pub activity_hint: Option<SpicyActivity>,
    pub arousal: f32,
    pub thrust: f32,
    pub depth: f32,
    pub climax: bool,
    pub stage: String,
}

impl SpicyAudioState {
    pub fn parse(payload: &str) -> Option<Self> {
        let trimmed = payload.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut out = Self::default();
        let mut saw_any = false;
        for part in trimmed.split(';') {
            let Some((k_raw, v_raw)) = part.split_once('=') else {
                continue;
            };
            let k = k_raw.trim();
            let v = v_raw.trim();
            match k {
                "active" => {
                    out.active = v == "1" || v.eq_ignore_ascii_case("true");
                    saw_any = true;
                }
                "source" => {
                    out.source = String::from(v);
                    saw_any = true;
                }
                "mode" => {
                    if let Ok(m) = v.parse::<u8>() {
                        out.mode = m.min(4);
                        saw_any = true;
                    }
                }
                "oral" => {
                    out.oral = v == "1" || v.eq_ignore_ascii_case("true");
                    saw_any = true;
                }
                "oral_role" => {
                    if let Ok(r) = v.parse::<u8>() {
                        out.oral_role = r.min(3);
                        saw_any = true;
                    }
                }
                "activity" => {
                    out.activity_hint = SpicyActivity::parse_str(v);
                    saw_any = true;
                }
                "arousal" => {
                    if let Ok(f) = v.parse::<f32>() {
                        if f.is_finite() {
                            out.arousal = f.clamp(0.0, 1.0);
                            saw_any = true;
                        }
                    }
                }
                "thrust" => {
                    if let Ok(f) = v.parse::<f32>() {
                        if f.is_finite() {
                            out.thrust = f.clamp(0.0, 1.0);
                            saw_any = true;
                        }
                    }
                }
                "depth" => {
                    if let Ok(f) = v.parse::<f32>() {
                        if f.is_finite() {
                            out.depth = f.clamp(0.0, 1.0);
                            saw_any = true;
                        }
                    }
                }
                "climax" => {
                    out.climax = v == "1" || v.eq_ignore_ascii_case("true");
                    saw_any = true;
                }
                "stage" => {
                    out.stage = String::from(v);
                    saw_any = true;
                }
                _ => {}
            }
        }
        saw_any.then_some(out)
    }

    /// Resolves the canonical [`SpicyActivity`] from `activity=`, `oral_role=`, `mode=`, and
    /// `stage=` fallback (handles Cunnilingus, Facesitting, 69, Blowjob, Kissing, Vaginal, Anal!).
    pub fn resolved_activity(&self) -> SpicyActivity {
        if !self.active {
            return SpicyActivity::Idle;
        }
        let st_lo = self.stage.to_ascii_lowercase();
        if let Some(a) = self.activity_hint {
            if a == SpicyActivity::Foreplay && st_lo.contains("kiss") {
                return SpicyActivity::Kissing;
            }
            if a != SpicyActivity::Idle {
                return a;
            }
        }
        match self.oral_role {
            2 => return SpicyActivity::Cunnilingus,
            3 => return SpicyActivity::Mutual69,
            1 => return SpicyActivity::Blowjob,
            _ => {}
        }
        if st_lo.contains("cunn")
            || st_lo.contains("facesit")
            || st_lo.contains("lick")
            || st_lo.contains("pussy eat")
            || st_lo.contains("eat out")
        {
            return SpicyActivity::Cunnilingus;
        }
        if st_lo.contains("69") || st_lo.contains("sixty") {
            return SpicyActivity::Mutual69;
        }
        if self.mode == 2 || self.oral {
            return SpicyActivity::Blowjob;
        }
        match self.mode {
            4 => SpicyActivity::Anal,
            3 => SpicyActivity::Vaginal,
            1 if st_lo.contains("kiss") => SpicyActivity::Kissing,
            1 => SpicyActivity::Foreplay,
            _ => SpicyActivity::Idle,
        }
    }
}

/// 3-Channel Polyphonic Unison Audio Plan for VISF / Hot-CofVIe:
/// Drives `CH_VOICE` (Vocals), `CH_SQUISH` (Slaps/Squishes), and `CH_ORAL` (Oral/Wet/Kiss SFX)
/// simultaneously in unison whenever pertinent!
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpicyUnisonPlan {
    pub activity: SpicyActivity,
    pub vocal_bucket: Option<VoiceBucket>,
    pub vocal_cadence_ms: u64,
    pub vocal_scale: f32,
    pub squish_on: bool,
    pub squish_cadence_ms: u64,
    pub squish_scale: f32,
    pub oral_bucket: Option<VoiceBucket>,
    pub oral_cadence_ms: u64,
    pub oral_scale: f32,
}

impl Default for SpicyUnisonPlan {
    fn default() -> Self {
        Self {
            activity: SpicyActivity::Idle,
            vocal_bucket: None,
            vocal_cadence_ms: 0,
            vocal_scale: 1.0,
            squish_on: false,
            squish_cadence_ms: 0,
            squish_scale: 1.0,
            oral_bucket: None,
            oral_cadence_ms: 0,
            oral_scale: 1.0,
        }
    }
}

/// Pure heartbeat staleness check (`> 2.5 s` without an update -> auto-stop).
#[inline]
pub const fn is_spicy_audio_stale(last_rx_ms: u64, now_ms: u64) -> bool {
    last_rx_ms == 0 || now_ms.saturating_sub(last_rx_ms) > SPICY_AUDIO_STALE_MS
}

/// Pure priority gate: VISF / Hot-CofVIe VAMMoan ONLY plays when no VaM animation is active,
/// the `VAMMoan for VISF / Intimacy` toggle and master `VAMMoan Voices` toggle are ON, and the
/// incoming `spicy:audio_state` is active with a non-idle mode (`mode > 0 || oral`).
#[inline]
pub const fn should_drive_spicy_vammoan(
    vam_playing: bool,
    visf_enabled: bool,
    voice_enabled: bool,
    st: &SpicyAudioState,
) -> bool {
    !vam_playing
        && visf_enabled
        && voice_enabled
        && st.active
        && (st.mode > 0 || st.oral || st.oral_role > 0)
}

/// Maps arousal (`0.0..=1.0`) + climax to `(VoiceBucket, base_cadence_ms)`.
fn arousal_moan_tier(arousal: f32, climax: bool, allow_oneliner: bool) -> (VoiceBucket, f32) {
    if climax {
        (VoiceBucket::Orgasm, 1350.0)
    } else if arousal >= 0.85 {
        if allow_oneliner {
            (VoiceBucket::OneLiner, 1550.0)
        } else {
            (VoiceBucket::Intensity4, 1200.0)
        }
    } else if arousal >= 0.66 {
        (VoiceBucket::Intensity3, 1450.0)
    } else if arousal >= 0.44 {
        (VoiceBucket::Intensity2, 1750.0)
    } else if arousal >= 0.22 {
        (VoiceBucket::Intensity1, 2050.0)
    } else {
        (VoiceBucket::Intensity0, 2350.0)
    }
}

/// Computes the 3-channel polyphonic unison plan (`Vocal` + `Slap/Squish` + `Oral`) for live
/// VISF / Hot-CofVIe telemetry — guaranteeing concurrent unison playback AND full Cunnilingus
/// wet oral SFX + Lucia pleasure moans!
pub fn select_spicy_unison_plan(
    st: &SpicyAudioState,
    last_was_blowjob: bool,
    tick_counter: u32,
) -> SpicyUnisonPlan {
    let act = st.resolved_activity();
    if act == SpicyActivity::Idle {
        return SpicyUnisonPlan::default();
    }
    let arousal = st.arousal.clamp(0.0, 1.0);
    let thrust = st.thrust.clamp(0.0, 1.0);
    let depth = st.depth.clamp(0.0, 1.0);
    let allow_ol = (tick_counter % 4) == 3;

    match act {
        SpicyActivity::Idle => SpicyUnisonPlan::default(),

        // Cunnilingus / Facesitting: Lucia's mouth is FREE -> full arousal-ramped pleasure moans
        // on CH_VOICE + concurrent wet oral/licking SFX on CH_ORAL + gentle wet squishes on CH_SQUISH!
        SpicyActivity::Cunnilingus => {
            let (vb, base_ms) = arousal_moan_tier(arousal, st.climax, allow_ol);
            let vocal_ms = (base_ms - 250.0 * thrust).clamp(900.0, 2400.0) as u64;
            let oral_ms = (1450.0 - 700.0 * thrust).clamp(620.0, 1500.0) as u64;
            let squish_ms = (1750.0 - 800.0 * thrust).clamp(700.0, 1800.0) as u64;
            SpicyUnisonPlan {
                activity: act,
                vocal_bucket: Some(vb),
                vocal_cadence_ms: vocal_ms,
                vocal_scale: 1.0,
                squish_on: depth > 0.15 || thrust > 0.15 || arousal > 0.25,
                squish_cadence_ms: squish_ms,
                squish_scale: 0.65,
                oral_bucket: Some(VoiceBucket::Blowjob),
                oral_cadence_ms: oral_ms,
                oral_scale: 0.80,
            }
        }

        // Blowjob: concurrent muffled breathing/moans on CH_VOICE + wet blowjob/throat SFX on
        // CH_ORAL + wet squish on CH_SQUISH during deep/fast strokes!
        SpicyActivity::Blowjob => {
            let vocal_b = if st.climax {
                VoiceBucket::Orgasm
            } else if depth < 0.25 && thrust < 0.25 && last_was_blowjob {
                VoiceBucket::Breathing
            } else if arousal >= 0.65 {
                VoiceBucket::Intensity2
            } else if arousal >= 0.30 {
                VoiceBucket::Intensity1
            } else {
                VoiceBucket::Breathing
            };
            let vocal_ms = (2200.0 - 950.0 * thrust).clamp(950.0, 2400.0) as u64;
            let oral_ms = (1500.0 - 800.0 * thrust).clamp(600.0, 1600.0) as u64;
            let squish_ms = (1500.0 - 800.0 * thrust).clamp(550.0, 1500.0) as u64;
            SpicyUnisonPlan {
                activity: act,
                vocal_bucket: Some(vocal_b),
                vocal_cadence_ms: vocal_ms,
                vocal_scale: 0.85,
                squish_on: depth > 0.25 || thrust > 0.25 || st.climax,
                squish_cadence_ms: squish_ms,
                squish_scale: 0.70,
                oral_bucket: Some(VoiceBucket::Blowjob),
                oral_cadence_ms: oral_ms,
                oral_scale: 0.95,
            }
        }

        // Mutual 69: concurrent pleasure/muffled vocals + wet oral SFX + wet squishes!
        SpicyActivity::Mutual69 => {
            let (vb, base_ms) = arousal_moan_tier(arousal, st.climax, false);
            let vocal_ms = (base_ms - 250.0 * thrust).clamp(950.0, 2400.0) as u64;
            let oral_ms = (1450.0 - 750.0 * thrust).clamp(600.0, 1550.0) as u64;
            let squish_ms = (1600.0 - 800.0 * thrust).clamp(600.0, 1600.0) as u64;
            SpicyUnisonPlan {
                activity: act,
                vocal_bucket: Some(vb),
                vocal_cadence_ms: vocal_ms,
                vocal_scale: 0.90,
                squish_on: depth > 0.20 || thrust > 0.20 || arousal > 0.30,
                squish_cadence_ms: squish_ms,
                squish_scale: 0.65,
                oral_bucket: Some(VoiceBucket::Blowjob),
                oral_cadence_ms: oral_ms,
                oral_scale: 0.85,
            }
        }

        // Foreplay / Kissing: Breathing/soft moans on CH_VOICE + concurrent Kissing on CH_ORAL!
        SpicyActivity::Foreplay | SpicyActivity::Kissing => {
            let (vb, vms) = if st.climax {
                (VoiceBucket::Orgasm, 1450)
            } else if arousal < 0.25 {
                (
                    if act == SpicyActivity::Kissing {
                        VoiceBucket::Breathing
                    } else {
                        VoiceBucket::Kissing
                    },
                    2100,
                )
            } else if arousal < 0.55 {
                (VoiceBucket::Breathing, 1950)
            } else if arousal < 0.80 {
                (VoiceBucket::Intensity0, 1850)
            } else {
                (VoiceBucket::Intensity1, 1700)
            };
            SpicyUnisonPlan {
                activity: act,
                vocal_bucket: Some(vb),
                vocal_cadence_ms: vms,
                vocal_scale: 0.95,
                squish_on: false,
                squish_cadence_ms: 0,
                squish_scale: 0.0,
                oral_bucket: (act == SpicyActivity::Kissing).then_some(VoiceBucket::Kissing),
                oral_cadence_ms: 1750,
                oral_scale: 0.85,
            }
        }

        // Vaginal / Anal: arousal-ramped vocals/one-liners/orgasm on CH_VOICE + rhythmic skin
        // slaps & wet squishes IN UNISON on CH_SQUISH!
        SpicyActivity::Vaginal | SpicyActivity::Anal => {
            let (vb, base_ms) = arousal_moan_tier(arousal, st.climax, allow_ol);
            let vocal_ms = (base_ms - 250.0 * thrust).clamp(900.0, 2450.0) as u64;
            let squish_on = (depth > 0.15 && thrust > 0.15)
                || thrust > 0.28
                || depth > 0.30
                || st.climax;
            let squish_ms = (1450.0 - 850.0 * thrust).clamp(480.0, 1450.0) as u64;
            SpicyUnisonPlan {
                activity: act,
                vocal_bucket: Some(vb),
                vocal_cadence_ms: vocal_ms,
                vocal_scale: 1.0,
                squish_on,
                squish_cadence_ms: squish_ms,
                squish_scale: 1.0,
                oral_bucket: None,
                oral_cadence_ms: 0,
                oral_scale: 0.0,
            }
        }
    }
}

/// Backward-compatible summary wrapper over [`select_spicy_unison_plan`].
#[allow(dead_code)]
pub fn select_spicy_voice_plan(
    st: &SpicyAudioState,
    last_was_blowjob: bool,
) -> (Option<VoiceBucket>, u64, bool, u64) {
    let p = select_spicy_unison_plan(st, last_was_blowjob, 0);
    let primary_b = if p.activity == SpicyActivity::Blowjob && !st.climax && p.vocal_bucket != Some(VoiceBucket::Breathing) {
        p.oral_bucket.or(p.vocal_bucket)
    } else {
        p.vocal_bucket
    };
    (primary_b, p.vocal_cadence_ms, p.squish_on, p.squish_cadence_ms)
}

/// Live telemetry snapshot for the toggleable Arousal & Audio HUD overlay.
#[derive(Clone, Debug, Default)]
pub struct AudioHudSnapshot {
    pub active: bool,
    pub driver: String,
    pub engine: String,
    pub persona: String,
    pub activity: String,
    pub stage: String,
    pub arousal_pct: u8,
    pub intensity_tier: u8,
    pub thrust_pct: u8,
    pub depth_pct: u8,
    pub climax: bool,
    pub vocal_busy: bool,
    pub squish_busy: bool,
    pub oral_busy: bool,
    pub lipsync_pct: u8,
    pub last_vocal: String,
    pub last_trigger: String,
}

// =================================================================================================
// 4. Zero-Import Windows `winmm.dll` `waveOut` Worker Thread & Live Scene Audio Runtime
// =================================================================================================

static MUSIC_ENABLED: AtomicBool = AtomicBool::new(true);
static VOICE_ENABLED: AtomicBool = AtomicBool::new(true);
static VISF_VAMMOAN_ENABLED: AtomicBool = AtomicBool::new(true);
static SCENE_DRIVEN_VAMMOAN: AtomicBool = AtomicBool::new(true);
static LIPSYNC_ENABLED: AtomicBool = AtomicBool::new(true);
static LIPSYNC_ENV_BITS: AtomicU32 = AtomicU32::new(0);
static LIPSYNC_STYLE: AtomicU32 = AtomicU32::new(0);
static MUSIC_VOL_PCT: AtomicU32 = AtomicU32::new(70);
static VOICE_VOL_PCT: AtomicU32 = AtomicU32::new(85);
static VOICE_CLIPS_FOUND: AtomicU32 = AtomicU32::new(0);
static ACTIVE_TRACKS_COUNT: AtomicU32 = AtomicU32::new(0);
static SPICY_VAMMOAN_ACTIVE: AtomicBool = AtomicBool::new(false);

#[allow(dead_code)]
pub fn set_scene_driven_vammoan(on: bool) {
    SCENE_DRIVEN_VAMMOAN.store(on, Ordering::Release);
}

#[allow(dead_code)]
pub fn set_lipsync_enabled(on: bool) {
    LIPSYNC_ENABLED.store(on, Ordering::Release);
    if !on {
        LIPSYNC_ENV_BITS.store(0, Ordering::Release);
    }
}

/// Lock-free real-time vocal lip-sync envelope (`0.0..=1.0`, `style: 0=moan, 1=breath, 2=orgasm,
/// 3=kiss, 4=oneliner`) read by `rage_anim`'s `crExpressions::ProcessAll` facial pass!
#[inline]
pub fn live_lipsync_state() -> (f32, u8) {
    if !LIPSYNC_ENABLED.load(Ordering::Relaxed) {
        return (0.0, 0);
    }
    let env = f32::from_bits(LIPSYNC_ENV_BITS.load(Ordering::Relaxed));
    let style = (LIPSYNC_STYLE.load(Ordering::Relaxed) & 0xFF) as u8;
    if env.is_finite() && env > 0.005 {
        (env.clamp(0.0, 1.0), style)
    } else {
        (0.0, 0)
    }
}

#[allow(dead_code)]
pub fn live_hud_snapshot() -> AudioHudSnapshot {
    runtime::live_hud_snapshot()
}

#[allow(dead_code)]
pub fn set_music_enabled(on: bool) {
    MUSIC_ENABLED.store(on, Ordering::Release);
    runtime::push_options();
}

#[allow(dead_code)]
pub fn set_voice_enabled(on: bool) {
    VOICE_ENABLED.store(on, Ordering::Release);
    if !on {
        runtime::stop_spicy_audio();
    }
    runtime::push_options();
}

#[allow(dead_code)]
pub fn set_visf_vammoan_enabled(on: bool) {
    VISF_VAMMOAN_ENABLED.store(on, Ordering::Release);
    if !on {
        runtime::stop_spicy_audio();
    }
}

#[allow(dead_code)]
pub fn is_visf_vammoan_active() -> bool {
    SPICY_VAMMOAN_ACTIVE.load(Ordering::Relaxed)
}

#[allow(dead_code)]
pub fn set_music_volume_pct(pct: u32) {
    MUSIC_VOL_PCT.store(pct.min(100), Ordering::Release);
    runtime::push_options();
}

#[allow(dead_code)]
pub fn set_voice_volume_pct(pct: u32) {
    VOICE_VOL_PCT.store(pct.min(100), Ordering::Release);
    runtime::push_options();
}

#[allow(dead_code)]
pub fn apply_vammoan_config(
    engine: VamMoanEngineMode,
    vm1: &VamMoanPackSettings,
    vm2: &VamMoanPackSettings,
    roots: &[String],
) {
    VOICE_ENABLED.store(engine != VamMoanEngineMode::Off, Ordering::Release);
    if engine == VamMoanEngineMode::Off {
        runtime::stop_spicy_audio();
    }
    runtime::apply_vammoan_config(engine, vm1, vm2, roots);
}

#[allow(dead_code)]
pub fn ensure_voices_scanned(roots: &[String]) {
    runtime::ensure_voices_scanned(roots);
}

#[allow(dead_code)]
pub fn pack_ui_info(pack_idx: usize) -> PackUiInfo {
    runtime::pack_ui_info(pack_idx)
}

#[allow(dead_code)]
pub fn set_playback_speed(speed: f32) {
    runtime::set_speed(speed);
}

#[allow(dead_code)]
pub fn set_paused(paused: bool) {
    runtime::set_paused(paused);
}

#[allow(dead_code)]
pub fn diagnostics_summary() -> (u32, u32) {
    (
        ACTIVE_TRACKS_COUNT.load(Ordering::Relaxed),
        VOICE_CLIPS_FOUND.load(Ordering::Relaxed),
    )
}

#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
mod runtime {
    use super::*;
    use alloc::string::ToString;
    use core::cell::UnsafeCell;
    use core::ffi::c_void;
    use core::sync::atomic::AtomicUsize;
    use viper_rt::win32;

    use crate::fs_scan;
    use crate::unity_voice::{
        extract_voicebundle_clips_filtered, parse_voice_jsondb_hints_with_persona,
        scan_voicebundle_names, FmodVorbisTable,
    };
    use crate::vam_parser::{extract_var_audio_entry, extract_var_voice_assets};

    const MAX_CLIPS_PER_BUCKET: usize = 20;
    const MAX_SFX_CLIPS: usize = 24;
    const MAX_VOICE_VAR_BYTES: usize = 384 * 1024 * 1024;
    const MAX_VOICEBUNDLE_BYTES: usize = 256 * 1024 * 1024;
    const MAX_FSB_SCAN_PER_BUNDLE: usize = 8192;
    static LOGGED_SPICY_NO_VOICES: AtomicBool = AtomicBool::new(false);

    const NUM_WAVE_BUFS: usize = 4;
    const WAVE_MAPPER: u32 = 0xFFFF_FFFF;
    const WAVE_FORMAT_PCM: u16 = 1;
    const WHDR_DONE: u32 = 0x0000_0001;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WaveFormatEx {
        format_tag: u16,
        channels: u16,
        samples_per_sec: u32,
        avg_bytes_per_sec: u32,
        block_align: u16,
        bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C)]
    struct WaveHdr {
        data: *mut u8,
        buffer_length: u32,
        bytes_recorded: u32,
        user: usize,
        flags: u32,
        loops: u32,
        next: *mut WaveHdr,
        reserved: usize,
    }

    type HWaveOut = *mut c_void;
    type FnWaveOutOpen = unsafe extern "system" fn(*mut HWaveOut, u32, *const WaveFormatEx, usize, usize, u32) -> u32;
    type FnWaveOutPrep = unsafe extern "system" fn(HWaveOut, *mut WaveHdr, u32) -> u32;
    type FnWaveOutWrite = unsafe extern "system" fn(HWaveOut, *mut WaveHdr, u32) -> u32;
    type FnWaveOutUnprep = unsafe extern "system" fn(HWaveOut, *mut WaveHdr, u32) -> u32;
    type FnWaveOutReset = unsafe extern "system" fn(HWaveOut) -> u32;
    type FnWaveOutClose = unsafe extern "system" fn(HWaveOut) -> u32;
    type FnCreateThread = unsafe extern "system" fn(*mut c_void, usize, unsafe extern "system" fn(*mut c_void) -> u32, *mut c_void, u32, *mut u32) -> *mut c_void;
    type FnSleep = unsafe extern "system" fn(u32);
    type FnWaitSingle = unsafe extern "system" fn(*mut c_void, u32) -> u32;
    type FnCloseHandle = unsafe extern "system" fn(*mut c_void) -> i32;
    type FnLoadLibraryW = unsafe extern "system" fn(*const u16) -> usize;

    struct WinmmApi {
        open: FnWaveOutOpen,
        prep: FnWaveOutPrep,
        write: FnWaveOutWrite,
        unprep: FnWaveOutUnprep,
        reset: FnWaveOutReset,
        close: FnWaveOutClose,
        create_thread: FnCreateThread,
        sleep: FnSleep,
        wait_single: FnWaitSingle,
        close_handle: FnCloseHandle,
    }

    fn resolve_k(name: &str) -> Option<*const c_void> {
        unsafe {
            win32::resolve_proc("kernelbase.dll", name)
                .or_else(|| win32::resolve_proc("kernel32.dll", name))
        }
    }

    fn load_winmm_api() -> Option<WinmmApi> {
        let ll_ptr = resolve_k("LoadLibraryW")?;
        let load_lib: FnLoadLibraryW = unsafe { core::mem::transmute(ll_ptr) };
        let wname: [u16; 10] = [
            b'w' as u16, b'i' as u16, b'n' as u16, b'm' as u16, b'm' as u16,
            b'.' as u16, b'd' as u16, b'l' as u16, b'l' as u16, 0,
        ];
        let hmod = unsafe { load_lib(wname.as_ptr()) };
        if hmod < 0x1_0000 {
            return None;
        }
        let get_w = |sym: &str| -> Option<*const c_void> {
            unsafe {
                win32::find_export(hmod as *const u8, sym)
                    .or_else(|| win32::resolve_proc("winmm.dll", sym))
            }
        };
        Some(WinmmApi {
            open: unsafe { core::mem::transmute(get_w("waveOutOpen")?) },
            prep: unsafe { core::mem::transmute(get_w("waveOutPrepareHeader")?) },
            write: unsafe { core::mem::transmute(get_w("waveOutWrite")?) },
            unprep: unsafe { core::mem::transmute(get_w("waveOutUnprepareHeader")?) },
            reset: unsafe { core::mem::transmute(get_w("waveOutReset")?) },
            close: unsafe { core::mem::transmute(get_w("waveOutClose")?) },
            create_thread: unsafe { core::mem::transmute(resolve_k("CreateThread")?) },
            sleep: unsafe { core::mem::transmute(resolve_k("Sleep")?) },
            wait_single: unsafe { core::mem::transmute(resolve_k("WaitForSingleObject")?) },
            close_handle: unsafe { core::mem::transmute(resolve_k("CloseHandle")?) },
        })
    }

    enum AudioCmd {
        Play {
            slot: usize,
            name_hint: String,
            bytes: Vec<u8>,
            looped: bool,
            group: MixGroup,
            gain: f32,
            pitch: f32,
        },
        StopSlot(usize),
        StopAll,
        SetSpeed(f32),
        SetPaused(bool),
        UpdateOptions {
            music_vol: f32,
            voice_vol: f32,
        },
        Shutdown,
    }

    struct CmdQueue {
        lock: AtomicBool,
        cmds: UnsafeCell<Vec<AudioCmd>>,
    }
    unsafe impl Sync for CmdQueue {}

    impl CmdQueue {
        const fn new() -> Self {
            Self {
                lock: AtomicBool::new(false),
                cmds: UnsafeCell::new(Vec::new()),
            }
        }
        fn push(&self, cmd: AudioCmd) {
            while self
                .lock
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                core::hint::spin_loop();
            }
            unsafe {
                let v = &mut *self.cmds.get();
                if v.len() < 64 {
                    v.push(cmd);
                }
            }
            self.lock.store(false, Ordering::Release);
        }
        fn drain_into(&self, out: &mut Vec<AudioCmd>) {
            if self
                .lock
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                return;
            }
            unsafe {
                let v = &mut *self.cmds.get();
                out.append(v);
            }
            self.lock.store(false, Ordering::Release);
        }
    }

    static CMD_Q: CmdQueue = CmdQueue::new();
    static THREAD_RUNNING: AtomicBool = AtomicBool::new(false);
    static THREAD_HANDLE: AtomicUsize = AtomicUsize::new(0);
    static VOICE_SLOT_BUSY: AtomicBool = AtomicBool::new(false);
    static SQUISH_SLOT_BUSY: AtomicBool = AtomicBool::new(false);
    static ORAL_SLOT_BUSY: AtomicBool = AtomicBool::new(false);

    unsafe extern "system" fn audio_worker_main(_param: *mut c_void) -> u32 {
        let Some(api) = load_winmm_api() else {
            THREAD_RUNNING.store(false, Ordering::Release);
            return 0;
        };
        let fmt = WaveFormatEx {
            format_tag: WAVE_FORMAT_PCM,
            channels: 2,
            samples_per_sec: OUTPUT_RATE,
            avg_bytes_per_sec: OUTPUT_RATE * 4,
            block_align: 4,
            bits_per_sample: 16,
            cb_size: 0,
        };
        let mut hwo: HWaveOut = core::ptr::null_mut();
        let rc = (api.open)(&mut hwo, WAVE_MAPPER, &fmt, 0, 0, 0);
        if rc != 0 || hwo.is_null() {
            viper::log!("vam-anim: audio waveOutOpen failed (rc={rc})");
            THREAD_RUNNING.store(false, Ordering::Release);
            return 0;
        }

        let mut bufs: [Vec<i16>; NUM_WAVE_BUFS] = [
            vec![0i16; MIX_FRAMES * 2],
            vec![0i16; MIX_FRAMES * 2],
            vec![0i16; MIX_FRAMES * 2],
            vec![0i16; MIX_FRAMES * 2],
        ];
        let mut hdrs: [WaveHdr; NUM_WAVE_BUFS] = core::array::from_fn(|i| WaveHdr {
            data: bufs[i].as_mut_ptr() as *mut u8,
            buffer_length: (MIX_FRAMES * 4) as u32,
            bytes_recorded: 0,
            user: 0,
            flags: 0,
            loops: 0,
            next: core::ptr::null_mut(),
            reserved: 0,
        });
        let mut prepared = [false; NUM_WAVE_BUFS];
        let mut in_flight = [false; NUM_WAVE_BUFS];
        for i in 0..NUM_WAVE_BUFS {
            if (api.prep)(hwo, &mut hdrs[i], core::mem::size_of::<WaveHdr>() as u32) == 0 {
                prepared[i] = true;
            }
        }

        let mut mixer = SoftwareMixer::new();
        let mut local_cmds: Vec<AudioCmd> = Vec::with_capacity(16);
        let mut shutting_down = false;

        while !shutting_down {
            local_cmds.clear();
            CMD_Q.drain_into(&mut local_cmds);
            for cmd in local_cmds.drain(..) {
                match cmd {
                    AudioCmd::Play {
                        slot,
                        name_hint,
                        bytes,
                        looped,
                        group,
                        gain,
                        pitch,
                    } => {
                        if slot < MAX_MIX_CHANNELS {
                            mixer.channels[slot] =
                                MixChannel::new(&name_hint, bytes, looped, group, gain, pitch);
                        }
                    }
                    AudioCmd::StopSlot(s) => {
                        if s < MAX_MIX_CHANNELS {
                            mixer.channels[s] = None;
                        }
                    }
                    AudioCmd::StopAll => {
                        mixer.stop_all();
                        let _ = (api.reset)(hwo);
                        for f in &mut in_flight {
                            *f = false;
                        }
                    }
                    AudioCmd::SetSpeed(sp) => {
                        mixer.speed = sp.clamp(0.25, 2.5);
                    }
                    AudioCmd::SetPaused(p) => {
                        if mixer.paused != p {
                            mixer.paused = p;
                            if p {
                                // Flush in-flight waveOut ring immediately so pause-menu silence
                                // is instant while keeping every MixChannel cursor exact!
                                let _ = (api.reset)(hwo);
                                for f in &mut in_flight {
                                    *f = false;
                                }
                            }
                        }
                    }
                    AudioCmd::UpdateOptions { music_vol, voice_vol } => {
                        mixer.music_vol = music_vol;
                        mixer.voice_vol = voice_vol;
                    }
                    AudioCmd::Shutdown => {
                        shutting_down = true;
                    }
                }
            }

            let active_cnt = mixer.channels.iter().filter(|c| c.is_some()).count() as u32;
            ACTIVE_TRACKS_COUNT.store(active_cnt, Ordering::Relaxed);
            VOICE_SLOT_BUSY.store(mixer.channels[CH_VOICE].is_some(), Ordering::Relaxed);
            SQUISH_SLOT_BUSY.store(mixer.channels[CH_SQUISH].is_some(), Ordering::Relaxed);
            ORAL_SLOT_BUSY.store(mixer.channels[CH_ORAL].is_some(), Ordering::Relaxed);

            if !mixer.has_active() || mixer.paused {
                LIPSYNC_ENV_BITS.store(0, Ordering::Relaxed);
                (api.sleep)(15);
                continue;
            }

            let mut submitted = false;
            for i in 0..NUM_WAVE_BUFS {
                if !prepared[i] {
                    continue;
                }
                let done = !in_flight[i] || (hdrs[i].flags & WHDR_DONE) != 0;
                if done {
                    mixer.render_i16(&mut bufs[i]);
                    LIPSYNC_ENV_BITS.store(mixer.lipsync_env.to_bits(), Ordering::Relaxed);
                    hdrs[i].flags &= !WHDR_DONE;
                    if (api.write)(hwo, &mut hdrs[i], core::mem::size_of::<WaveHdr>() as u32) == 0 {
                        in_flight[i] = true;
                        submitted = true;
                    }
                }
            }
            if !submitted {
                (api.sleep)(6);
            }
        }

        let _ = (api.reset)(hwo);
        for i in 0..NUM_WAVE_BUFS {
            if prepared[i] {
                let _ = (api.unprep)(hwo, &mut hdrs[i], core::mem::size_of::<WaveHdr>() as u32);
            }
        }
        let _ = (api.close)(hwo);
        ACTIVE_TRACKS_COUNT.store(0, Ordering::Relaxed);
        VOICE_SLOT_BUSY.store(false, Ordering::Relaxed);
        SQUISH_SLOT_BUSY.store(false, Ordering::Relaxed);
        ORAL_SLOT_BUSY.store(false, Ordering::Relaxed);
        LIPSYNC_ENV_BITS.store(0, Ordering::Relaxed);
        THREAD_RUNNING.store(false, Ordering::Release);
        0
    }

    fn ensure_worker_started() -> bool {
        if THREAD_RUNNING.load(Ordering::Acquire) {
            return true;
        }
        let Some(api) = load_winmm_api() else {
            return false;
        };
        if THREAD_RUNNING
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return true;
        }
        let h = unsafe {
            (api.create_thread)(
                core::ptr::null_mut(),
                0,
                audio_worker_main,
                core::ptr::null_mut(),
                0,
                core::ptr::null_mut(),
            )
        };
        if h.is_null() {
            THREAD_RUNNING.store(false, Ordering::Release);
            return false;
        }
        THREAD_HANDLE.store(h as usize, Ordering::Release);
        push_options();
        true
    }

    pub fn push_options() {
        let mv = if MUSIC_ENABLED.load(Ordering::Relaxed) {
            (MUSIC_VOL_PCT.load(Ordering::Relaxed) as f32) * 0.01
        } else {
            0.0
        };
        let vv = if VOICE_ENABLED.load(Ordering::Relaxed) {
            (VOICE_VOL_PCT.load(Ordering::Relaxed) as f32) * 0.01
        } else {
            0.0
        };
        CMD_Q.push(AudioCmd::UpdateOptions {
            music_vol: mv,
            voice_vol: vv,
        });
    }

    pub fn set_speed(speed: f32) {
        if THREAD_RUNNING.load(Ordering::Acquire) {
            CMD_Q.push(AudioCmd::SetSpeed(speed));
        }
    }

    pub fn set_paused(paused: bool) {
        if THREAD_RUNNING.load(Ordering::Acquire) {
            CMD_Q.push(AudioCmd::SetPaused(paused));
        }
    }

    /// Cached voice clip entry on disk or pre-extracted from a VAMMoan `.var`.
    enum VoiceSource {
        FilePath(String),
        Memory(String, Vec<u8>),
    }

    /// Isolated voice bank for ONE engine (`0` = VAMMoan 1, `1` = VAMMoan 2).
    /// Strictly keeps ONE selected persona in `buckets[0..9]` (NEVER mixing voices!) and
    /// pack-level squish/slap SFX in `buckets[9]`.
    struct PackBank {
        pack_idx: usize,
        var_paths: Vec<String>,
        loose_bundles: Vec<String>,
        loose_audio: Vec<(String, VoiceBucket, String, PersonaKind)>,
        personas: Vec<DiscoveredPersona>,
        loaded_persona: String,
        loaded_kind: Option<PersonaKind>,
        buckets: [Vec<VoiceSource>; NUM_VOICE_BUCKETS],
        last_picked: [usize; NUM_VOICE_BUCKETS],
    }

    impl PackBank {
        const fn new(pack_idx: usize) -> Self {
            Self {
                pack_idx,
                var_paths: Vec::new(),
                loose_bundles: Vec::new(),
                loose_audio: Vec::new(),
                personas: Vec::new(),
                loaded_persona: String::new(),
                loaded_kind: None,
                buckets: [
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                ],
                last_picked: [usize::MAX; NUM_VOICE_BUCKETS],
            }
        }

        fn clear_loaded(&mut self) {
            for b in &mut self.buckets {
                b.clear();
            }
            self.last_picked = [usize::MAX; NUM_VOICE_BUCKETS];
            self.loaded_persona.clear();
            self.loaded_kind = None;
        }

        fn vocal_count(&self) -> usize {
            self.buckets[0..9].iter().map(|v| v.len()).sum::<usize>()
                + self.buckets[VoiceBucket::OneLiner as usize].len()
        }

        fn sfx_count(&self) -> usize {
            self.buckets[VoiceBucket::Squish as usize].len()
        }

        fn total_count(&self) -> usize {
            self.vocal_count() + self.sfx_count()
        }

        fn record_persona(&mut self, name: &str, kind: PersonaKind, bucket: VoiceBucket) {
            if kind == PersonaKind::SharedSfx || bucket == VoiceBucket::Squish {
                return;
            }
            let bit = 1u16 << (bucket as usize);
            if let Some(p) = self.personas.iter_mut().find(|p| p.name.eq_ignore_ascii_case(name)) {
                p.clip_count += 1;
                p.bucket_mask |= bit;
            } else if self.personas.len() < 64 {
                self.personas.push(DiscoveredPersona {
                    name: String::from(name),
                    kind,
                    clip_count: 1,
                    bucket_mask: bit,
                });
            }
        }

        fn sort_personas(&mut self) {
            // Natural Female voices FIRST (richest vocal bucket coverage first, then alphabetical),
            // followed by Male, then Robot/FX!
            self.personas.sort_by(|a, b| {
                a.kind
                    .sort_rank()
                    .cmp(&b.kind.sort_rank())
                    .then_with(|| b.bucket_mask.count_ones().cmp(&a.bucket_mask.count_ones()))
                    .then_with(|| b.clip_count.cmp(&a.clip_count))
                    .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
            });
        }

        fn sample_names_summary(&self) -> String {
            const TAGS: [&str; NUM_VOICE_BUCKETS] = [
                "br", "ks", "bj", "i0", "i1", "i2", "i3", "i4", "og", "sq", "ol",
            ];
            let mut parts: Vec<String> = Vec::new();
            for (bi, tag) in TAGS.iter().enumerate() {
                if self.buckets[bi].is_empty() {
                    continue;
                }
                let mut names: Vec<String> = Vec::new();
                for src in self.buckets[bi].iter().take(3) {
                    let raw = match src {
                        VoiceSource::FilePath(p) => p.as_str(),
                        VoiceSource::Memory(n, _) => n.as_str(),
                    };
                    let short = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
                    names.push(String::from(short));
                }
                parts.push(format!("{tag}=[{}]", names.join(",")));
            }
            parts.join(" ")
        }

        fn push_memory_clip(&mut self, bucket: VoiceBucket, name: String, bytes: Vec<u8>) -> bool {
            let bi = bucket as usize;
            let cap = if bucket == VoiceBucket::Squish {
                MAX_SFX_CLIPS
            } else {
                MAX_CLIPS_PER_BUCKET
            };
            if self.buckets[bi].len() >= cap {
                return false;
            }
            self.buckets[bi].push(VoiceSource::Memory(name, bytes));
            true
        }

        /// Loads ONLY `target_persona` (isolated 1-voice vocal pool!) + pack `Squish` SFX from
        /// this pack's discovered `.var` archives & loose files.
        fn load_persona_audio(
            &mut self,
            target_persona: &str,
            target_kind: PersonaKind,
            vorbis_tbl: &mut Option<FmodVorbisTable>,
        ) {
            self.clear_loaded();
            self.loaded_persona = String::from(target_persona);
            self.loaded_kind = Some(target_kind);

            // 1. Loose audio files (V1 `voices/` folder)
            let loose_copy = self.loose_audio.clone();
            for (path, b, persona, kind) in loose_copy {
                let accept = if b == VoiceBucket::Squish {
                    true
                } else {
                    persona.eq_ignore_ascii_case(target_persona) && kind == target_kind
                };
                if accept {
                    let bi = b as usize;
                    let cap = if b == VoiceBucket::Squish { MAX_SFX_CLIPS } else { MAX_CLIPS_PER_BUCKET };
                    if self.buckets[bi].len() < cap {
                        self.buckets[bi].push(VoiceSource::FilePath(path));
                    }
                }
            }

            // 2. Loose UnityFS bundles
            let loose_bundles = self.loose_bundles.clone();
            for bpath in loose_bundles {
                if let Some(bb) = fs_scan::read_file_bytes(&bpath, MAX_VOICEBUNDLE_BYTES) {
                    if vorbis_tbl.is_none() {
                        *vorbis_tbl = FmodVorbisTable::load();
                    }
                    if let Some(ref tbl) = *vorbis_tbl {
                        self.extract_bundle_for_persona(
                            &bb,
                            &bpath,
                            &[],
                            is_shared_sfx_bundle(&bpath),
                            target_persona,
                            target_kind,
                            tbl,
                        );
                    }
                }
            }

            // 3. `.var` archives belonging to this pack (VAMMoan 1 OR VAMMoan 2)
            let vars = self.var_paths.clone();
            for vpath in vars {
                let Some(vb) = fs_scan::read_file_bytes(&vpath, MAX_VOICE_VAR_BYTES) else {
                    continue;
                };
                let assets = extract_var_voice_assets(&vb, MAX_VOICEBUNDLE_BYTES);
                let mut hints: Vec<VoiceHint> = Vec::new();
                for (_, jb) in &assets.hint_files {
                    hints.extend(parse_voice_jsondb_hints_with_persona(jb));
                }
                if !assets.bundles.is_empty() {
                    if vorbis_tbl.is_none() {
                        *vorbis_tbl = FmodVorbisTable::load();
                    }
                    if let Some(ref tbl) = *vorbis_tbl {
                        for (bname, bbytes) in &assets.bundles {
                            let is_shared = is_shared_sfx_bundle(bname);
                            self.extract_bundle_for_persona(
                                bbytes,
                                bname,
                                &hints,
                                is_shared,
                                target_persona,
                                target_kind,
                                tbl,
                            );
                        }
                    }
                }
                let mut direct = assets.direct_audio;
                if direct.is_empty() && assets.bundles.is_empty() {
                    direct = carve_embedded_audio_streams(&vb, &vpath, 64);
                }
                for (idx, (ename, bytes)) in direct.into_iter().enumerate() {
                    let is_shared = is_shared_sfx_bundle(&ename);
                    let (b, persona, kind) =
                        classify_vammoan_clip_detailed(&ename, &hints, is_shared, idx);
                    let accept = if b == VoiceBucket::Squish {
                        true
                    } else if is_shared {
                        (b == VoiceBucket::Blowjob || b == VoiceBucket::Kissing)
                            && (kind == target_kind || kind == PersonaKind::SharedSfx)
                            && self.buckets[b as usize].len() < 8
                    } else {
                        persona.eq_ignore_ascii_case(target_persona)
                    };
                    if accept {
                        let _ = self.push_memory_clip(b, ename, bytes);
                    }
                }
            }

            let label = if self.pack_idx == 0 { "VAMMoan 1" } else { "VAMMoan 2" };
            let persona_list: Vec<String> = self
                .personas
                .iter()
                .take(12)
                .map(|p| format!("{}({})", p.name, p.kind.short_tag()))
                .collect();
            viper::log!(
                "vam-anim: {label} ready: persona='{}' ({}) [{} personas: {}] | {} clips (vocal={} sfx={} | br={} ks={} bj={} i0={} i1={} i2={} i3={} i4={} og={} sq={})",
                self.loaded_persona,
                target_kind.short_tag(),
                self.personas.len(),
                persona_list.join(", "),
                self.total_count(),
                self.vocal_count(),
                self.sfx_count(),
                self.buckets[0].len(),
                self.buckets[1].len(),
                self.buckets[2].len(),
                self.buckets[3].len(),
                self.buckets[4].len(),
                self.buckets[5].len(),
                self.buckets[6].len(),
                self.buckets[7].len(),
                self.buckets[8].len(),
                self.buckets[9].len(),
            );
            if self.total_count() > 0 {
                viper::log!("vam-anim: {label} samples: {}", self.sample_names_summary());
            }
        }

        fn extract_bundle_for_persona(
            &mut self,
            bbytes: &[u8],
            bname: &str,
            hints: &[VoiceHint],
            is_shared: bool,
            target_persona: &str,
            target_kind: PersonaKind,
            tbl: &FmodVorbisTable,
        ) {
            let mut pending = [0usize; NUM_VOICE_BUCKETS];
            for bi in 0..NUM_VOICE_BUCKETS {
                pending[bi] = self.buckets[bi].len();
            }
            let mut seen_idx = 0usize;
            let (_, extracted) = extract_voicebundle_clips_filtered(
                bbytes,
                bname,
                tbl,
                MAX_FSB_SCAN_PER_BUNDLE,
                |cname| {
                    let (b, persona, kind) =
                        classify_vammoan_clip_detailed(cname, hints, is_shared, seen_idx);
                    seen_idx += 1;
                    let bi = b as usize;
                    let in_shared_path = is_shared
                        || cname.to_ascii_lowercase().contains("/_sfx/")
                        || cname.to_ascii_lowercase().contains("/shared/");
                    let (accept, cap) = if b == VoiceBucket::Squish {
                        (true, MAX_SFX_CLIPS)
                    } else if in_shared_path {
                        // Shared bundles & VAMMoan 2 `/_sfx/` supply gender-matched BJ/Kiss SFX
                        // cleanly (never leaking male `m-bj*` into a Female persona!).
                        let ok = (b == VoiceBucket::Blowjob || b == VoiceBucket::Kissing)
                            && (kind == target_kind || kind == PersonaKind::SharedSfx);
                        (ok, 14)
                    } else {
                        (persona.eq_ignore_ascii_case(target_persona), MAX_CLIPS_PER_BUCKET)
                    };
                    if accept && pending[bi] < cap {
                        pending[bi] += 1;
                        Some(b)
                    } else {
                        None
                    }
                },
            );
            for (cname, cbytes, b) in extracted {
                let _ = self.push_memory_clip(b, cname, cbytes);
            }
        }

        fn pick_clip(&mut self, bucket: VoiceBucket, rng: &mut u64) -> Option<(String, Vec<u8>)> {
            let bi = bucket as usize;
            let n = self.buckets[bi].len();
            if n == 0 {
                return None;
            }
            let mut x = *rng;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *rng = x;
            let mut idx = (x as usize) % n;
            if n > 1 && idx == self.last_picked[bi] {
                idx = (idx + 1) % n;
            }
            self.last_picked[bi] = idx;
            match &self.buckets[bi][idx] {
                VoiceSource::FilePath(p) => {
                    let bytes = fs_scan::read_file_bytes(p, 16 * 1024 * 1024)?;
                    Some((p.clone(), bytes))
                }
                VoiceSource::Memory(name, bytes) => Some((name.clone(), bytes.clone())),
            }
        }

        /// Picks a vocal clip from `bucket`, falling back cleanly along nearest-neighbor VOCAL
        /// buckets of THIS SAME isolated persona (NEVER mixing personas or falling back to Squish!).
        fn pick_vocal_with_fallback(
            &mut self,
            bucket: VoiceBucket,
            rng: &mut u64,
        ) -> Option<(String, Vec<u8>)> {
            let order: &[VoiceBucket] = match bucket {
                VoiceBucket::Breathing => &[
                    VoiceBucket::Breathing,
                    VoiceBucket::Intensity0,
                    VoiceBucket::Intensity1,
                    VoiceBucket::Intensity2,
                ],
                VoiceBucket::Kissing => &[
                    VoiceBucket::Kissing,
                    VoiceBucket::Breathing,
                    VoiceBucket::Intensity0,
                    VoiceBucket::Intensity1,
                ],
                VoiceBucket::Blowjob => &[
                    VoiceBucket::Blowjob,
                    VoiceBucket::Intensity2,
                    VoiceBucket::Intensity1,
                    VoiceBucket::Breathing,
                ],
                VoiceBucket::Intensity0 => &[
                    VoiceBucket::Intensity0,
                    VoiceBucket::Breathing,
                    VoiceBucket::Intensity1,
                    VoiceBucket::Intensity2,
                ],
                VoiceBucket::Intensity1 => &[
                    VoiceBucket::Intensity1,
                    VoiceBucket::Intensity0,
                    VoiceBucket::Intensity2,
                    VoiceBucket::Breathing,
                ],
                VoiceBucket::Intensity2 => &[
                    VoiceBucket::Intensity2,
                    VoiceBucket::Intensity1,
                    VoiceBucket::Intensity3,
                    VoiceBucket::Intensity0,
                ],
                VoiceBucket::Intensity3 => &[
                    VoiceBucket::Intensity3,
                    VoiceBucket::Intensity2,
                    VoiceBucket::Intensity4,
                    VoiceBucket::Intensity1,
                ],
                VoiceBucket::Intensity4 => &[
                    VoiceBucket::Intensity4,
                    VoiceBucket::Intensity3,
                    VoiceBucket::Orgasm,
                    VoiceBucket::Intensity2,
                ],
                VoiceBucket::Orgasm => &[
                    VoiceBucket::Orgasm,
                    VoiceBucket::Intensity4,
                    VoiceBucket::Intensity3,
                    VoiceBucket::Intensity2,
                ],
                VoiceBucket::OneLiner => &[
                    VoiceBucket::OneLiner,
                    VoiceBucket::Intensity4,
                    VoiceBucket::Orgasm,
                    VoiceBucket::Intensity3,
                ],
                VoiceBucket::Squish => &[VoiceBucket::Squish],
            };
            for &b in order {
                if let Some(hit) = self.pick_clip(b, rng) {
                    return Some(hit);
                }
            }
            None
        }

        fn ui_info(&self) -> PackUiInfo {
            PackUiInfo {
                personas: self.personas.iter().map(|p| (p.name.clone(), p.kind)).collect(),
                active_persona: self.loaded_persona.clone(),
                active_kind: self.loaded_kind,
                vocal_clips: self.vocal_count(),
                sfx_clips: self.sfx_count(),
            }
        }
    }

    struct SceneMoanOverride {
        pack_idx: usize,
        cfg: VamMoanPackSettings,
        saved_user_persona: String,
        saved_user_kind: PersonaKind,
        author_label: String,
    }

    struct VoiceBank {
        scanned: bool,
        engine_mode: VamMoanEngineMode,
        settings: [VamMoanPackSettings; 2],
        packs: [PackBank; 2],
        scene_override: Option<SceneMoanOverride>,
        rng: u64,
    }

    impl VoiceBank {
        fn new() -> Self {
            Self {
                scanned: false,
                engine_mode: VamMoanEngineMode::AutoPreferV2,
                settings: [VamMoanPackSettings::default(), VamMoanPackSettings::default()],
                packs: [PackBank::new(0), PackBank::new(1)],
                scene_override: None,
                rng: 0x9E37_79B9_7F4A_7C15,
            }
        }

        fn active_pack_idx(&self) -> Option<usize> {
            if let Some(ref ov) = self.scene_override {
                if self.packs[ov.pack_idx].total_count() > 0 {
                    return Some(ov.pack_idx);
                }
            }
            match self.engine_mode {
                VamMoanEngineMode::Off => None,
                VamMoanEngineMode::VamMoan1 => {
                    (self.packs[0].total_count() > 0).then_some(0)
                }
                VamMoanEngineMode::VamMoan2 => {
                    (self.packs[1].total_count() > 0).then_some(1)
                }
                VamMoanEngineMode::AutoPreferV2 => {
                    if self.packs[1].vocal_count() > 0 {
                        Some(1)
                    } else if self.packs[0].total_count() > 0 {
                        Some(0)
                    } else if self.packs[1].total_count() > 0 {
                        Some(1)
                    } else {
                        None
                    }
                }
            }
        }

        fn active_settings(&self, pi: usize) -> &VamMoanPackSettings {
            if let Some(ref ov) = self.scene_override {
                if ov.pack_idx == pi {
                    return &ov.cfg;
                }
            }
            &self.settings[pi]
        }

        fn active_engine_and_persona(&self) -> (String, String) {
            let Some(pi) = self.active_pack_idx() else {
                return (String::from("Off"), String::from("None"));
            };
            let eng = if pi == 0 { "V1" } else { "V2" };
            let p = if self.packs[pi].loaded_persona.is_empty() {
                "Auto"
            } else {
                self.packs[pi].loaded_persona.as_str()
            };
            (String::from(eng), String::from(p))
        }

        /// Activates Scene-Driven `.var` VAMMoan override using the author's exact V1/V2 engine,
        /// voice persona, pitch, volume, slap/squish, blowjob, and intensity settings!
        fn activate_scene_override(&mut self, vammoan: &VamMoanConfig) -> bool {
            self.clear_scene_override();
            if !SCENE_DRIVEN_VAMMOAN.load(Ordering::Relaxed)
                || !vammoan.present
                || self.engine_mode == VamMoanEngineMode::Off
            {
                return false;
            }
            let has_v1 = !self.packs[0].personas.is_empty() || self.packs[0].total_count() > 0;
            let has_v2 = !self.packs[1].personas.is_empty() || self.packs[1].total_count() > 0;
            if !has_v1 && !has_v2 {
                return false;
            }

            let voice_in = |pi: usize| -> bool {
                !vammoan.voice.is_empty()
                    && self.packs[pi]
                        .personas
                        .iter()
                        .any(|p| p.name.eq_ignore_ascii_case(&vammoan.voice))
            };
            let pi = match vammoan.version {
                1 => {
                    if has_v1 {
                        0
                    } else {
                        1
                    }
                }
                2 => {
                    if has_v2 {
                        1
                    } else {
                        0
                    }
                }
                _ => {
                    if voice_in(0) {
                        0
                    } else if voice_in(1) {
                        1
                    } else if has_v1 {
                        0
                    } else {
                        1
                    }
                }
            };

            let mut cfg = self.settings[pi].clone();
            if !vammoan.voice.is_empty() {
                cfg.persona = vammoan.voice.clone();
            }
            if vammoan.pitch.is_finite() && vammoan.pitch >= 0.5 && vammoan.pitch <= 1.6 {
                cfg.pitch_pct = ((vammoan.pitch * 100.0) + 0.5) as u32;
            }
            if vammoan.volume.is_finite() && vammoan.volume > 0.05 {
                let v = (vammoan.volume * 100.0).clamp(15.0, 100.0) as u32;
                cfg.volume_pct = v;
            }
            cfg.squish_enabled = vammoan.squishes_enabled || vammoan.slaps_enabled;
            if vammoan.slap_volume.is_finite() && vammoan.slap_volume > 0.01 {
                cfg.squish_vol_pct = ((vammoan.slap_volume * 100.0).clamp(10.0, 100.0)) as u32;
            }
            cfg.blowjob_enabled = vammoan.blowjob_enabled;
            cfg.breathing_enabled = vammoan.breathing_enabled;
            cfg.intensity_max = vammoan.max_intensity.min(4);
            if cfg.intensity_min > cfg.intensity_max {
                cfg.intensity_min = 0;
            }

            let saved_persona = self.packs[pi].loaded_persona.clone();
            let saved_kind = self.packs[pi].loaded_kind.unwrap_or(PersonaKind::Female);

            let req = if vammoan.voice.is_empty() {
                "auto"
            } else {
                vammoan.voice.as_str()
            };
            if let Some((pname, pkind)) = select_persona_for_pack(&self.packs[pi].personas, req) {
                if !self.packs[pi].loaded_persona.eq_ignore_ascii_case(&pname) {
                    let mut vorbis_tbl: Option<FmodVorbisTable> = None;
                    self.packs[pi].load_persona_audio(&pname, pkind, &mut vorbis_tbl);
                }
            }

            let tag = if pi == 0 { "V1" } else { "V2" };
            let author_label = format!(
                "{tag} '{}' (pitch={:.2} sq={} bj={} max=I{})",
                self.packs[pi].loaded_persona,
                (cfg.pitch_pct as f32) * 0.01,
                cfg.squish_enabled,
                cfg.blowjob_enabled,
                cfg.intensity_max
            );
            viper::log!("vam-anim: scene-driven VAMMoan active -> {author_label}");
            self.scene_override = Some(SceneMoanOverride {
                pack_idx: pi,
                cfg,
                saved_user_persona: saved_persona,
                saved_user_kind: saved_kind,
                author_label,
            });
            self.update_voice_counts();
            true
        }

        fn clear_scene_override(&mut self) {
            let Some(ov) = self.scene_override.take() else {
                return;
            };
            if !ov.saved_user_persona.is_empty()
                && !self.packs[ov.pack_idx]
                    .loaded_persona
                    .eq_ignore_ascii_case(&ov.saved_user_persona)
            {
                let mut vorbis_tbl: Option<FmodVorbisTable> = None;
                self.packs[ov.pack_idx].load_persona_audio(
                    &ov.saved_user_persona,
                    ov.saved_user_kind,
                    &mut vorbis_tbl,
                );
            }
            self.update_voice_counts();
        }

        fn update_voice_counts(&self) {
            let total = self.packs[0].total_count() + self.packs[1].total_count();
            VOICE_CLIPS_FOUND.store(total as u32, Ordering::Relaxed);
            if total > 0 {
                LOGGED_SPICY_NO_VOICES.store(false, Ordering::Relaxed);
            }
            if let Some(pi) = self.active_pack_idx() {
                VOICE_VOL_PCT.store(
                    self.active_settings(pi).volume_pct.min(100),
                    Ordering::Release,
                );
            }
        }

        fn ensure_scanned(&mut self, roots: &[String]) {
            if self.scanned {
                return;
            }
            self.scanned = true;
            let mut vorbis_tbl: Option<FmodVorbisTable> = None;

            for r in roots {
                let base = r.trim_end_matches(['\\', '/']);

                // 1. Loose audio files -> VAMMoan 1 (`packs[0]`)
                for sub in ["voices", "vammoan", "VAMMoan", "Custom\\Scripts\\VAMMoan"] {
                    let dir = format!("{base}\\{sub}");
                    let mut files = Vec::new();
                    fs_scan::scan_audio_files_recursive(&dir, 4, &mut files);
                    for f in files {
                        if let Some(b) = classify_voice_clip(&f.path) {
                            let (persona, kind) =
                                extract_persona_from_path_or_name(&f.path, None, false);
                            self.packs[0].record_persona(&persona, kind, b);
                            self.packs[0].loose_audio.push((f.path, b, persona, kind));
                        }
                    }
                }

                // 2. Loose UnityFS bundles -> V1 or V2 by filename
                let mut loose_bundles = Vec::new();
                fs_scan::scan_voicebundle_files_recursive(base, 4, &mut loose_bundles);
                loose_bundles.sort_by_key(|f| if is_shared_sfx_bundle(&f.path) { 1u8 } else { 0u8 });
                for bf in loose_bundles {
                    let pi = usize::from(is_vammoan2_archive(&bf.file_name));
                    if let Some(bb) = fs_scan::read_file_bytes(&bf.path, MAX_VOICEBUNDLE_BYTES) {
                        if vorbis_tbl.is_none() {
                            vorbis_tbl = FmodVorbisTable::load();
                        }
                        if let Some(ref tbl) = vorbis_tbl {
                            let is_shared = is_shared_sfx_bundle(&bf.path);
                            let (_, names, _) = scan_voicebundle_names(
                                &bb,
                                &bf.stem,
                                tbl,
                                MAX_FSB_SCAN_PER_BUNDLE,
                            );
                            for (idx, cname) in names.iter().enumerate() {
                                let (b, persona, kind) =
                                    classify_vammoan_clip_detailed(cname, &[], is_shared, idx);
                                if !is_shared {
                                    self.packs[pi].record_persona(&persona, kind, b);
                                }
                            }
                            self.packs[pi].loose_bundles.push(bf.path);
                        }
                    }
                }

                // 3. Dropped `*vammoan*.var` / `*voice*.var` / `*moan*.var` archives, cleanly
                //    routed into VAMMoan 1 (`packs[0]`) vs VAMMoan 2 (`packs[1]`)!
                let mut vars = Vec::new();
                fs_scan::scan_var_files_recursive(base, 2, &mut vars);
                for vf in vars {
                    let lo = vf.file_name.to_ascii_lowercase();
                    if !(lo.contains("vammoan") || lo.contains("voice") || lo.contains("moan")) {
                        continue;
                    }
                    let pi = usize::from(is_vammoan2_archive(&vf.file_name));
                    let Some(vb) = fs_scan::read_file_bytes(&vf.path, MAX_VOICE_VAR_BYTES) else {
                        viper::log!(
                            "vam-anim: could not read voice archive '{}' ({} MB > cap)",
                            vf.file_name,
                            vf.size / (1024 * 1024)
                        );
                        continue;
                    };

                    let assets = extract_var_voice_assets(&vb, MAX_VOICEBUNDLE_BYTES);
                    let mut hints: Vec<VoiceHint> = Vec::new();
                    for (_, jb) in &assets.hint_files {
                        hints.extend(parse_voice_jsondb_hints_with_persona(jb));
                    }

                    let mut var_fsb_found = 0usize;
                    let mut sample_paths: Vec<String> = Vec::new();
                    if !assets.bundles.is_empty() {
                        if vorbis_tbl.is_none() {
                            vorbis_tbl = FmodVorbisTable::load();
                        }
                        if let Some(ref tbl) = vorbis_tbl {
                            for (bname, bbytes) in &assets.bundles {
                                let is_shared = is_shared_sfx_bundle(bname);
                                let (fsb_seen, names, containers) = scan_voicebundle_names(
                                    bbytes,
                                    bname,
                                    tbl,
                                    MAX_FSB_SCAN_PER_BUNDLE,
                                );
                                var_fsb_found += fsb_seen;
                                if sample_paths.len() < 4 {
                                    for c in containers {
                                        if sample_paths.len() < 4 {
                                            sample_paths.push(c);
                                        }
                                    }
                                }
                                for (idx, cname) in names.iter().enumerate() {
                                    let (b, persona, kind) = classify_vammoan_clip_detailed(
                                        cname,
                                        &hints,
                                        is_shared,
                                        idx,
                                    );
                                    if !is_shared
                                        && !cname.to_ascii_lowercase().contains("/_sfx/")
                                        && !cname.to_ascii_lowercase().contains("/shared/")
                                    {
                                        self.packs[pi].record_persona(&persona, kind, b);
                                    }
                                }
                            }
                        }
                    }

                    for (idx, (ename, _)) in assets.direct_audio.iter().enumerate() {
                        let is_shared = is_shared_sfx_bundle(ename);
                        let (b, persona, kind) =
                            classify_vammoan_clip_detailed(ename, &hints, is_shared, idx);
                        if !is_shared {
                            self.packs[pi].record_persona(&persona, kind, b);
                        }
                    }

                    self.packs[pi].var_paths.push(vf.path.clone());
                    let tag = if pi == 0 { "V1" } else { "V2" };
                    viper::log!(
                        "vam-anim: discovered {tag} archive '{}' ({} MB | bundles={} hints={} fsb={} personas={} | paths=[{}])",
                        vf.file_name,
                        vf.size / (1024 * 1024),
                        assets.bundles.len(),
                        hints.len(),
                        var_fsb_found,
                        self.packs[pi].personas.len(),
                        sample_paths.join(", ")
                    );
                }
            }

            // Sort personas Female-first and load ONLY the selected persona for V1 and V2!
            for pi in 0..2 {
                self.packs[pi].sort_personas();
                let req = self.settings[pi].persona.clone();
                if let Some((pname, pkind)) =
                    select_persona_for_pack(&self.packs[pi].personas, &req)
                {
                    self.packs[pi].load_persona_audio(&pname, pkind, &mut vorbis_tbl);
                } else if !self.packs[pi].var_paths.is_empty()
                    || !self.packs[pi].loose_bundles.is_empty()
                {
                    self.packs[pi].load_persona_audio("Default Female", PersonaKind::Female, &mut vorbis_tbl);
                }
            }
            self.update_voice_counts();
        }

        fn apply_config(
            &mut self,
            engine: VamMoanEngineMode,
            vm1: &VamMoanPackSettings,
            vm2: &VamMoanPackSettings,
            _roots: &[String],
        ) {
            self.engine_mode = engine;
            self.settings[0] = vm1.clone();
            self.settings[1] = vm2.clone();

            if self.scanned {
                let mut vorbis_tbl: Option<FmodVorbisTable> = None;
                for pi in 0..2 {
                    if self.packs[pi].personas.is_empty() {
                        continue;
                    }
                    let req = self.settings[pi].persona.clone();
                    if let Some((pname, pkind)) =
                        select_persona_for_pack(&self.packs[pi].personas, &req)
                    {
                        if !self.packs[pi].loaded_persona.eq_ignore_ascii_case(&pname) {
                            self.packs[pi].load_persona_audio(&pname, pkind, &mut vorbis_tbl);
                        }
                    }
                }
            }
            self.update_voice_counts();
        }

        fn pick_active_vocal(
            &mut self,
            raw_bucket: VoiceBucket,
            scene_pitch: f32,
            base_cadence_ms: u64,
        ) -> Option<(String, Vec<u8>, f32, f32, u64, VoiceBucket)> {
            let pi = self.active_pack_idx()?;
            let cfg = self.active_settings(pi).clone();
            let (mapped_bucket, abs_gain) = cfg.apply_to_vocal_bucket(raw_bucket)?;
            // Relative gain because `mixer.voice_vol` already applies `cfg.volume_pct * 0.01`.
            let pack_vol = (cfg.volume_pct.max(1) as f32) * 0.01;
            let rel_gain = (abs_gain / pack_vol).clamp(0.05, 1.25);
            let pitch = cfg.effective_pitch(scene_pitch);
            let cadence = cfg.scale_cadence_ms(base_cadence_ms);
            let (name, bytes) = self.packs[pi].pick_vocal_with_fallback(mapped_bucket, &mut self.rng)?;
            Some((name, bytes, rel_gain, pitch, cadence, mapped_bucket))
        }

        fn active_cadence_ms(&self, base_cadence_ms: u64) -> Option<u64> {
            let pi = self.active_pack_idx()?;
            Some(self.active_settings(pi).scale_cadence_ms(base_cadence_ms))
        }

        /// Picks a concurrent oral/wet/kissing SFX clip for `CH_ORAL` (never blocking `CH_VOICE`
        /// vocals or `CH_SQUISH` slaps!). Falls back cleanly to the sibling pack's shared oral SFX
        /// if the active pack lacks oral clips.
        fn pick_active_oral(
            &mut self,
            bucket: VoiceBucket,
            scene_pitch: f32,
        ) -> Option<(String, Vec<u8>, f32, f32)> {
            let pi = self.active_pack_idx()?;
            let cfg = self.active_settings(pi).clone();
            if bucket == VoiceBucket::Blowjob && !cfg.blowjob_enabled {
                return None;
            }
            let pitch = cfg.effective_pitch(scene_pitch);
            let other = 1 - pi;
            let hit = self.packs[pi]
                .pick_clip(bucket, &mut self.rng)
                .or_else(|| self.packs[other].pick_clip(bucket, &mut self.rng))?;
            Some((hit.0, hit.1, 0.85, pitch))
        }

        fn pick_active_squish(&mut self) -> Option<(String, Vec<u8>, f32)> {
            let pi = self.active_pack_idx()?;
            let cfg = self.active_settings(pi);
            let abs_gain = cfg.squish_gain();
            if abs_gain <= 0.001 {
                return None;
            }
            let pack_vol = (cfg.volume_pct.max(1) as f32) * 0.01;
            let rel_gain = (abs_gain / pack_vol).clamp(0.05, 1.0);
            // Prefer active pack's own Squish SFX, falling back to the other pack's Squish SFX
            // (SFX are voice-independent skin/wet sounds!).
            let other = 1 - pi;
            let hit = self.packs[pi]
                .pick_clip(VoiceBucket::Squish, &mut self.rng)
                .or_else(|| self.packs[other].pick_clip(VoiceBucket::Squish, &mut self.rng))?;
            Some((hit.0, hit.1, rel_gain))
        }
    }

    struct ActiveAudioSession {
        source_path: String,
        roots: Vec<String>,
        url_clips: Vec<UrlAudioClip>,
        audio_events: Vec<AudioTriggerEvent>,
        moan_events: Vec<MoanTriggerEvent>,
        has_explicit_moan: bool,
        scene_driven: bool,
        moan_state: MoanState,
        moan_pitch: f32,
        squishes_on: bool,
        prev_t: f32,
        last_voice_ms: u64,
        last_squish_ms: u64,
        last_oral_ms: u64,
        last_vocal_tag: String,
        last_trigger_label: String,
        receiver_slots: [String; 4],
        /// Cached `.var` bytes (only loaded lazily if this clip actually triggers audio!).
        var_bytes_cache: Option<Vec<u8>>,
        var_cache_attempted: bool,
        logged_missing: Vec<String>,
    }

    struct SpicyAudioSession {
        state: SpicyAudioState,
        last_rx_ms: u64,
        last_voice_ms: u64,
        last_squish_ms: u64,
        last_oral_ms: u64,
        tick_counter: u32,
        last_was_blowjob: bool,
        last_climax: bool,
        last_vocal_tag: String,
    }

    struct SessionCell {
        session: UnsafeCell<Option<ActiveAudioSession>>,
        spicy: UnsafeCell<Option<SpicyAudioSession>>,
        voices: UnsafeCell<Option<VoiceBank>>,
    }
    unsafe impl Sync for SessionCell {}

    static SESSION: SessionCell = SessionCell {
        session: UnsafeCell::new(None),
        spicy: UnsafeCell::new(None),
        voices: UnsafeCell::new(None),
    };

    unsafe fn voice_bank_mut() -> &'static mut VoiceBank {
        let slot = &mut *SESSION.voices.get();
        slot.get_or_insert_with(VoiceBank::new)
    }

    pub fn apply_vammoan_config(
        engine: VamMoanEngineMode,
        vm1: &VamMoanPackSettings,
        vm2: &VamMoanPackSettings,
        roots: &[String],
    ) {
        unsafe {
            let vb = voice_bank_mut();
            vb.apply_config(engine, vm1, vm2, roots);
        }
        push_options();
    }

    pub fn ensure_voices_scanned(roots: &[String]) {
        unsafe {
            let vb = voice_bank_mut();
            vb.ensure_scanned(roots);
        }
        push_options();
    }

    pub fn pack_ui_info(pack_idx: usize) -> PackUiInfo {
        if pack_idx >= 2 {
            return PackUiInfo::default();
        }
        unsafe {
            let vb = voice_bank_mut();
            vb.packs[pack_idx].ui_info()
        }
    }

    fn resolve_audio_bytes(sess: &mut ActiveAudioSession, clip_name: &str) -> Option<(String, Vec<u8>)> {
        let url_hint = sess
            .url_clips
            .iter()
            .find(|u| u.display_name.eq_ignore_ascii_case(clip_name))
            .map(|u| u.url.clone());

        // 1. Primary `.var` archive (if source is a `.var` OR sibling `.var` exists next to `.json`!)
        let is_var = sess.source_path.to_ascii_lowercase().ends_with(".var");
        if is_var && !sess.var_cache_attempted {
            sess.var_cache_attempted = true;
            sess.var_bytes_cache = fs_scan::read_file_bytes(&sess.source_path, 320 * 1024 * 1024);
        }
        if let Some(ref vb) = sess.var_bytes_cache {
            if let Some(found) = extract_var_audio_entry(vb, clip_name, url_hint.as_deref()) {
                return Some(found);
            }
        }

        // 2. Loose audio files under `<root>\Custom\Sounds\`, `<root>\audio\`, `<root>\sounds\`, or next to source
        let target_base = clip_name
            .rsplit(['/', '\\', ':'])
            .next()
            .unwrap_or(clip_name)
            .to_ascii_lowercase();
        let mut search_dirs: Vec<String> = Vec::new();
        if let Some(slash) = sess.source_path.rfind(['\\', '/']) {
            search_dirs.push(sess.source_path[..slash].to_string());
        }
        for r in &sess.roots {
            search_dirs.push(r.clone());
        }
        for dir in &search_dirs {
            let mut files = Vec::new();
            fs_scan::scan_audio_files_recursive(dir, 4, &mut files);
            for f in files {
                if f.file_name.to_ascii_lowercase() == target_base {
                    if let Some(bytes) = fs_scan::read_file_bytes(&f.path, 32 * 1024 * 1024) {
                        return Some((f.file_name, bytes));
                    }
                }
            }
        }

        // 3. Sibling `.var` packages (e.g. `CuddleMocap.012-Cyber-Striptease.4.var` next to extracted
        //    `012 Cyber Striptease.json`, OR external music dependency like `CuddleMocap.CMC-Music*.var`!)
        let pkg_prefix = url_hint.as_deref().and_then(|u| {
            let p = u.split(":/").next()?;
            if p.eq_ignore_ascii_case("SELF") {
                None
            } else {
                // Strip `.latest` / `.3` version suffix to match `Creator.Package.*.var`
                Some(p.trim_end_matches(".latest").to_ascii_lowercase())
            }
        });
        for r in &sess.roots {
            let mut vars = Vec::new();
            fs_scan::scan_var_files_recursive(r, 2, &mut vars);
            // Prioritize matching dependency package prefix first!
            if let Some(ref pref) = pkg_prefix {
                vars.sort_by_key(|v| {
                    let lo = v.file_name.to_ascii_lowercase();
                    if lo.starts_with(pref.as_str()) { 0usize } else { 1usize }
                });
            }
            for vf in vars {
                if vf.path.eq_ignore_ascii_case(&sess.source_path) {
                    continue;
                }
                if let Some(vb) = fs_scan::read_file_bytes(&vf.path, 320 * 1024 * 1024) {
                    if let Some(found) = extract_var_audio_entry(&vb, clip_name, url_hint.as_deref()) {
                        return Some(found);
                    }
                }
            }
        }
        None
    }

    fn slot_for_receiver(sess: &mut ActiveAudioSession, receiver_atom: &str) -> usize {
        for i in 0..4 {
            if sess.receiver_slots[i].eq_ignore_ascii_case(receiver_atom) {
                return i;
            }
        }
        for i in 0..4 {
            if sess.receiver_slots[i].is_empty() {
                sess.receiver_slots[i] = receiver_atom.to_string();
                return i;
            }
        }
        sess.receiver_slots[0] = receiver_atom.to_string();
        0
    }

    pub fn start_clip_audio(
        source_path: &str,
        roots: &[String],
        url_clips: &[UrlAudioClip],
        vammoan: &VamMoanConfig,
        audio_events: &[AudioTriggerEvent],
        moan_events: &[MoanTriggerEvent],
        speed: f32,
    ) {
        stop_all();
        let has_explicit_moan = !moan_events.is_empty();
        let scene_driven = unsafe {
            let vb = voice_bank_mut();
            vb.ensure_scanned(roots);
            vb.activate_scene_override(vammoan)
        };
        let voices_avail = VOICE_CLIPS_FOUND.load(Ordering::Relaxed) > 0;
        let need_worker = !audio_events.is_empty() || (voices_avail && (has_explicit_moan || vammoan.present || true));
        if need_worker {
            let _ = ensure_worker_started();
            set_speed(speed);
            push_options();
        }
        unsafe {
            *SESSION.session.get() = Some(ActiveAudioSession {
                source_path: source_path.to_string(),
                roots: roots.to_vec(),
                url_clips: url_clips.to_vec(),
                audio_events: audio_events.to_vec(),
                moan_events: moan_events.to_vec(),
                has_explicit_moan,
                scene_driven,
                moan_state: if has_explicit_moan {
                    MoanState::Disabled
                } else {
                    MoanState::Breathing
                },
                moan_pitch: if vammoan.pitch.is_finite() && vammoan.pitch > 0.4 {
                    vammoan.pitch
                } else {
                    1.0
                },
                squishes_on: vammoan.squishes_enabled || vammoan.slaps_enabled,
                prev_t: -1.0,
                last_voice_ms: 0,
                last_squish_ms: 0,
                last_oral_ms: 0,
                last_vocal_tag: String::new(),
                last_trigger_label: String::from(if has_explicit_moan {
                    "Armed (.var timeline)"
                } else {
                    "Contact-driven"
                }),
                receiver_slots: [String::new(), String::new(), String::new(), String::new()],
                var_bytes_cache: None,
                var_cache_attempted: false,
                logged_missing: Vec::new(),
            });
        }
        if !audio_events.is_empty() || !moan_events.is_empty() || scene_driven {
            viper::log!(
                "vam-anim: audio session armed ({} music/sfx triggers, {} VAMMoan triggers, scene_driven={}, {} voice clips)",
                audio_events.len(),
                moan_events.len(),
                scene_driven,
                VOICE_CLIPS_FOUND.load(Ordering::Relaxed)
            );
        }
    }

    pub fn tick_sync(
        clip_time_sec: f32,
        now_ms: u64,
        paired_active: bool,
        contact_mode: i64,
        oral_role: i64,
    ) {
        let sess_opt = unsafe { &mut *SESSION.session.get() };
        let Some(sess) = sess_opt.as_mut() else {
            return;
        };

        let (fired_a, fired_m, wrapped) =
            collect_fired_triggers(sess.prev_t, clip_time_sec, &sess.audio_events, &sess.moan_events);
        sess.prev_t = clip_time_sec;

        if wrapped {
            // On clip loop wrap, reset scene music slots so loop restarts cleanly in sync!
            for s in 0..4 {
                CMD_Q.push(AudioCmd::StopSlot(s));
            }
        }

        // 1. Fire scene music / drums / SFX triggers
        if MUSIC_ENABLED.load(Ordering::Relaxed) && !fired_a.is_empty() {
            let events_copy: Vec<AudioTriggerEvent> =
                fired_a.iter().map(|&i| sess.audio_events[i].clone()).collect();
            for ev in events_copy {
                let slot = slot_for_receiver(sess, &ev.receiver_atom);
                match ev.kind {
                    AudioTriggerKind::Stop => {
                        CMD_Q.push(AudioCmd::StopSlot(slot));
                    }
                    AudioTriggerKind::PlayNow | AudioTriggerKind::PlayNowLoop => {
                        if let Some((name, bytes)) = resolve_audio_bytes(sess, &ev.clip_name) {
                            if ensure_worker_started() {
                                let looped = ev.kind == AudioTriggerKind::PlayNowLoop;
                                viper::log!(
                                    "vam-anim: audio play slot={slot} '{}' ({} KB, loop={looped})",
                                    ev.clip_name,
                                    bytes.len() / 1024
                                );
                                CMD_Q.push(AudioCmd::Play {
                                    slot,
                                    name_hint: name,
                                    bytes,
                                    looped,
                                    group: MixGroup::Music,
                                    gain: 0.72,
                                    pitch: 1.0,
                                });
                            }
                        } else if !sess
                            .logged_missing
                            .iter()
                            .any(|x| x.eq_ignore_ascii_case(&ev.clip_name))
                        {
                            sess.logged_missing.push(ev.clip_name.clone());
                            viper::log!(
                                "vam-anim: audio clip '{}' not found in .var or mods\\vam_anims\\",
                                ev.clip_name
                            );
                        }
                    }
                }
            }
        }

        // 2. Advance VAMMoan state from timeline triggers (or live paired contact fallback)
        for &mi in &fired_m {
            let ev = sess.moan_events[mi];
            if let Some(st) = ev.state {
                sess.moan_state = st;
                sess.last_trigger_label = format!("{} @{:.1}s", st.label(), ev.time_sec);
            }
            if let Some(sq) = ev.set_squishes {
                sess.squishes_on = sq;
                if ev.state.is_none() {
                    sess.last_trigger_label = format!(
                        "Squish={} @{:.1}s",
                        if sq { "ON" } else { "OFF" },
                        ev.time_sec
                    );
                }
            }
        }

        if VOICE_ENABLED.load(Ordering::Relaxed) && VOICE_CLIPS_FOUND.load(Ordering::Relaxed) > 0 {
            let (eff_state, eff_squish) = if sess.has_explicit_moan {
                (sess.moan_state, sess.squishes_on)
            } else if paired_active {
                fallback_moan_for_contact_mode(contact_mode, oral_role)
            } else {
                (MoanState::Disabled, false)
            };

            // 3-Channel Polyphonic Unison: CH_VOICE (Vocals) + CH_SQUISH (Slaps) + CH_ORAL (Oral/Kiss SFX)
            let oral_ch_bucket = if eff_state == MoanState::Blowjob || (paired_active && contact_mode == 2) {
                Some(VoiceBucket::Blowjob)
            } else if eff_state == MoanState::Kissing {
                Some(VoiceBucket::Kissing)
            } else {
                None
            };

            if let Some(bucket) = VoiceBucket::from_moan_state(eff_state) {
                let vb = unsafe { voice_bank_mut() };
                if let Some(cadence) = vb.active_cadence_ms(bucket.cadence_ms()) {
                    if !VOICE_SLOT_BUSY.load(Ordering::Relaxed)
                        && now_ms.saturating_sub(sess.last_voice_ms) >= cadence
                    {
                        // When scene-driven override is active, `cfg.pitch_pct` already holds the
                        // author's pitch so pass `1.0` to avoid double-multiplying pitch!
                        let scene_p = if sess.scene_driven { 1.0 } else { sess.moan_pitch };
                        if let Some((name, bytes, rel_gain, pitch, _, mapped_b)) =
                            vb.pick_active_vocal(bucket, scene_p, bucket.cadence_ms())
                        {
                            if ensure_worker_started() {
                                sess.last_voice_ms = now_ms;
                                sess.last_vocal_tag = String::from(mapped_b.short_tag());
                                LIPSYNC_STYLE.store(mapped_b.lipsync_style() as u32, Ordering::Relaxed);
                                CMD_Q.push(AudioCmd::Play {
                                    slot: CH_VOICE,
                                    name_hint: name,
                                    bytes,
                                    looped: false,
                                    group: MixGroup::Voice,
                                    gain: rel_gain,
                                    pitch,
                                });
                            }
                        }
                    }
                }
            }

            if let Some(ob) = oral_ch_bucket {
                let oral_cad = if ob == VoiceBucket::Blowjob { 1050 } else { 1550 };
                if !ORAL_SLOT_BUSY.load(Ordering::Relaxed)
                    && now_ms.saturating_sub(sess.last_oral_ms) >= oral_cad
                {
                    let vb = unsafe { voice_bank_mut() };
                    let scene_p = if sess.scene_driven { 1.0 } else { sess.moan_pitch };
                    if let Some((name, bytes, rel_gain, pitch)) = vb.pick_active_oral(ob, scene_p) {
                        if ensure_worker_started() {
                            sess.last_oral_ms = now_ms;
                            CMD_Q.push(AudioCmd::Play {
                                slot: CH_ORAL,
                                name_hint: name,
                                bytes,
                                looped: false,
                                group: MixGroup::Voice,
                                gain: rel_gain,
                                pitch,
                            });
                        }
                    }
                }
            }

            if eff_squish
                && !SQUISH_SLOT_BUSY.load(Ordering::Relaxed)
                && now_ms.saturating_sub(sess.last_squish_ms) >= VoiceBucket::Squish.cadence_ms()
            {
                let vb = unsafe { voice_bank_mut() };
                if let Some((name, bytes, rel_gain)) = vb.pick_active_squish() {
                    if ensure_worker_started() {
                        sess.last_squish_ms = now_ms;
                        CMD_Q.push(AudioCmd::Play {
                            slot: CH_SQUISH,
                            name_hint: name,
                            bytes,
                            looped: false,
                            group: MixGroup::Voice,
                            gain: rel_gain,
                            pitch: 1.0,
                        });
                    }
                }
            }
        }
    }

    pub fn stop_spicy_audio() {
        let was_active = unsafe { (*SESSION.spicy.get()).take().is_some() };
        SPICY_VAMMOAN_ACTIVE.store(false, Ordering::Release);
        if was_active && THREAD_RUNNING.load(Ordering::Acquire) {
            // Only clear voice, squish & oral channels if no VaM clip audio session owns them.
            let vam_owns = unsafe { (*SESSION.session.get()).is_some() };
            if !vam_owns {
                CMD_Q.push(AudioCmd::StopSlot(CH_VOICE));
                CMD_Q.push(AudioCmd::StopSlot(CH_SQUISH));
                CMD_Q.push(AudioCmd::StopSlot(CH_ORAL));
            }
        }
    }

    pub fn on_spicy_audio_state(
        st: SpicyAudioState,
        roots: &[String],
        now_ms: u64,
        vam_playing: bool,
    ) -> bool {
        let visf_on = VISF_VAMMOAN_ENABLED.load(Ordering::Relaxed);
        let voice_on = VOICE_ENABLED.load(Ordering::Relaxed);
        if !should_drive_spicy_vammoan(vam_playing, visf_on, voice_on, &st) {
            stop_spicy_audio();
            return false;
        }
        unsafe {
            let vb = voice_bank_mut();
            vb.ensure_scanned(roots);
        }
        if VOICE_CLIPS_FOUND.load(Ordering::Relaxed) == 0 {
            if !LOGGED_SPICY_NO_VOICES.swap(true, Ordering::AcqRel) {
                viper::log!(
                    "vam-anim: received spicy:audio_state (src={} mode={} oral={} role={} act={} stage='{}') but 0 VAMMoan voice clips loaded",
                    st.source,
                    st.mode,
                    st.oral,
                    st.oral_role,
                    st.resolved_activity().label(),
                    st.stage
                );
            }
            stop_spicy_audio();
            return false;
        }
        let slot = unsafe { &mut *SESSION.spicy.get() };
        let is_new = slot.is_none();
        match slot.as_mut() {
            Some(s) => {
                s.state = st;
                s.last_rx_ms = now_ms.max(1);
            }
            None => {
                viper::log!(
                    "vam-anim: VISF/Intimacy VAMMoan active (src={} act={} role={} mode={} oral={} stage='{}' voices={})",
                    st.source,
                    st.resolved_activity().label(),
                    st.oral_role,
                    st.mode,
                    st.oral,
                    st.stage,
                    VOICE_CLIPS_FOUND.load(Ordering::Relaxed)
                );
                *slot = Some(SpicyAudioSession {
                    state: st,
                    last_rx_ms: now_ms.max(1),
                    last_voice_ms: 0,
                    last_squish_ms: 0,
                    last_oral_ms: 0,
                    tick_counter: 0,
                    last_was_blowjob: false,
                    last_climax: false,
                    last_vocal_tag: String::new(),
                });
            }
        }
        SPICY_VAMMOAN_ACTIVE.store(true, Ordering::Release);
        if is_new && ensure_worker_started() {
            set_speed(1.0);
            push_options();
        }
        tick_spicy_audio(now_ms, vam_playing)
    }

    pub fn tick_spicy_audio(now_ms: u64, vam_playing: bool) -> bool {
        let visf_on = VISF_VAMMOAN_ENABLED.load(Ordering::Relaxed);
        let voice_on = VOICE_ENABLED.load(Ordering::Relaxed);
        let slot = unsafe { &mut *SESSION.spicy.get() };
        let Some(sess) = slot.as_mut() else {
            SPICY_VAMMOAN_ACTIVE.store(false, Ordering::Release);
            return false;
        };
        if !should_drive_spicy_vammoan(vam_playing, visf_on, voice_on, &sess.state)
            || is_spicy_audio_stale(sess.last_rx_ms, now_ms)
        {
            stop_spicy_audio();
            return false;
        }
        if VOICE_CLIPS_FOUND.load(Ordering::Relaxed) == 0 {
            if !LOGGED_SPICY_NO_VOICES.swap(true, Ordering::AcqRel) {
                viper::log!(
                    "vam-anim: received spicy:audio_state (src={} mode={} oral={} stage='{}') but 0 VAMMoan voice clips loaded",
                    sess.state.source,
                    sess.state.mode,
                    sess.state.oral,
                    sess.state.stage
                );
            }
            stop_spicy_audio();
            return false;
        }

        let plan = select_spicy_unison_plan(&sess.state, sess.last_was_blowjob, sess.tick_counter);
        let climax_rising = sess.state.climax && !sess.last_climax;
        sess.last_climax = sess.state.climax;

        // Channel 1 (`CH_VOICE`): Vocals (pleasure moans, breathing, orgasm, one-liners)
        if let Some(bucket) = plan.vocal_bucket {
            let vb = unsafe { voice_bank_mut() };
            if let Some(eff_cadence) = vb.active_cadence_ms(plan.vocal_cadence_ms) {
                let ready = climax_rising
                    || (!VOICE_SLOT_BUSY.load(Ordering::Relaxed)
                        && now_ms.saturating_sub(sess.last_voice_ms) >= eff_cadence);
                if ready {
                    if let Some((name, bytes, rel_gain, pitch, _, mapped_b)) =
                        vb.pick_active_vocal(bucket, 1.0, plan.vocal_cadence_ms)
                    {
                        if ensure_worker_started() {
                            sess.last_voice_ms = now_ms;
                            sess.tick_counter = sess.tick_counter.wrapping_add(1);
                            sess.last_was_blowjob = mapped_b == VoiceBucket::Blowjob;
                            sess.last_vocal_tag = String::from(mapped_b.short_tag());
                            LIPSYNC_STYLE.store(mapped_b.lipsync_style() as u32, Ordering::Relaxed);
                            CMD_Q.push(AudioCmd::Play {
                                slot: CH_VOICE,
                                name_hint: name,
                                bytes,
                                looped: false,
                                group: MixGroup::Voice,
                                gain: (rel_gain * plan.vocal_scale).clamp(0.05, 1.25),
                                pitch,
                            });
                        }
                    }
                }
            }
        }

        // Channel 2 (`CH_ORAL`): Concurrent Wet Oral / Licking / Blowjob / Kissing SFX in UNISON!
        if let Some(ob) = plan.oral_bucket {
            if !ORAL_SLOT_BUSY.load(Ordering::Relaxed)
                && now_ms.saturating_sub(sess.last_oral_ms) >= plan.oral_cadence_ms
            {
                let vb = unsafe { voice_bank_mut() };
                if let Some((name, bytes, rel_gain, pitch)) = vb.pick_active_oral(ob, 1.0) {
                    if ensure_worker_started() {
                        sess.last_oral_ms = now_ms;
                        CMD_Q.push(AudioCmd::Play {
                            slot: CH_ORAL,
                            name_hint: name,
                            bytes,
                            looped: false,
                            group: MixGroup::Voice,
                            gain: (rel_gain * plan.oral_scale).clamp(0.05, 1.15),
                            pitch,
                        });
                    }
                }
            }
        }

        // Channel 3 (`CH_SQUISH`): Concurrent Skin Slaps & Wet Squishes in UNISON!
        if plan.squish_on
            && !SQUISH_SLOT_BUSY.load(Ordering::Relaxed)
            && now_ms.saturating_sub(sess.last_squish_ms) >= plan.squish_cadence_ms
        {
            let vb = unsafe { voice_bank_mut() };
            if let Some((name, bytes, rel_gain)) = vb.pick_active_squish() {
                if ensure_worker_started() {
                    sess.last_squish_ms = now_ms;
                    CMD_Q.push(AudioCmd::Play {
                        slot: CH_SQUISH,
                        name_hint: name,
                        bytes,
                        looped: false,
                        group: MixGroup::Voice,
                        gain: (rel_gain * plan.squish_scale).clamp(0.05, 1.0),
                        pitch: 1.0,
                    });
                }
            }
        }
        true
    }

    pub fn live_hud_snapshot() -> AudioHudSnapshot {
        let mut out = AudioHudSnapshot::default();
        let (ls_env, _) = live_lipsync_state();
        out.vocal_busy = VOICE_SLOT_BUSY.load(Ordering::Relaxed);
        out.squish_busy = SQUISH_SLOT_BUSY.load(Ordering::Relaxed);
        out.oral_busy = ORAL_SLOT_BUSY.load(Ordering::Relaxed);
        out.lipsync_pct = (ls_env * 100.0).clamp(0.0, 100.0) as u8;

        let vb = unsafe { voice_bank_mut() };
        let (eng, persona) = vb.active_engine_and_persona();
        out.engine = eng;
        out.persona = persona;

        if let Some(sess) = unsafe { (*SESSION.session.get()).as_ref() } {
            out.active = true;
            out.driver = if sess.scene_driven {
                if let Some(ref ov) = vb.scene_override {
                    format!("VaM .var ({})", ov.author_label)
                } else {
                    String::from("VaM .var (Author)")
                }
            } else {
                String::from("VaM (Manual)")
            };
            out.activity = String::from(sess.moan_state.label());
            let (tier, pct) = match sess.moan_state {
                MoanState::Disabled => (0, 0),
                MoanState::Breathing | MoanState::Kissing => (0, 15),
                MoanState::Intensity0 => (0, 20),
                MoanState::Intensity1 => (1, 38),
                MoanState::Intensity2 | MoanState::Blowjob => (2, 58),
                MoanState::Intensity3 => (3, 78),
                MoanState::Intensity4 | MoanState::OneLiner => (4, 92),
                MoanState::Orgasm => (4, 100),
            };
            out.intensity_tier = tier;
            out.arousal_pct = pct;
            out.climax = sess.moan_state == MoanState::Orgasm;
            out.last_vocal = sess.last_vocal_tag.clone();
            out.last_trigger = sess.last_trigger_label.clone();
            return out;
        }

        if let Some(sess) = unsafe { (*SESSION.spicy.get()).as_ref() } {
            let st = &sess.state;
            out.active = true;
            out.driver = if st.source.eq_ignore_ascii_case("hc") {
                String::from("Hot-CofVIe Arousal")
            } else {
                String::from("VISF Arousal")
            };
            let act = st.resolved_activity();
            out.activity = String::from(act.label());
            out.stage = st.stage.clone();
            out.arousal_pct = (st.arousal * 100.0).clamp(0.0, 100.0) as u8;
            out.intensity_tier = if st.climax || st.arousal >= 0.85 {
                4
            } else if st.arousal >= 0.66 {
                3
            } else if st.arousal >= 0.44 {
                2
            } else if st.arousal >= 0.22 {
                1
            } else {
                0
            };
            out.thrust_pct = (st.thrust * 100.0).clamp(0.0, 100.0) as u8;
            out.depth_pct = (st.depth * 100.0).clamp(0.0, 100.0) as u8;
            out.climax = st.climax;
            out.last_vocal = sess.last_vocal_tag.clone();
            return out;
        }

        out
    }

    pub fn stop_all() {
        unsafe {
            *SESSION.session.get() = None;
            *SESSION.spicy.get() = None;
            if let Some(vb) = (*SESSION.voices.get()).as_mut() {
                vb.clear_scene_override();
            }
        }
        SPICY_VAMMOAN_ACTIVE.store(false, Ordering::Release);
        LIPSYNC_ENV_BITS.store(0, Ordering::Release);
        if THREAD_RUNNING.load(Ordering::Acquire) {
            CMD_Q.push(AudioCmd::StopAll);
        }
    }

    pub fn rescan_voices(roots: &[String]) {
        unsafe {
            let vb = voice_bank_mut();
            let engine = vb.engine_mode;
            let cfg0 = vb.settings[0].clone();
            let cfg1 = vb.settings[1].clone();
            *vb = VoiceBank::new();
            vb.engine_mode = engine;
            vb.settings = [cfg0, cfg1];
            vb.ensure_scanned(roots);
        }
        push_options();
    }

    pub fn shutdown() {
        stop_all();
        if THREAD_RUNNING.load(Ordering::Acquire) {
            CMD_Q.push(AudioCmd::Shutdown);
            let h = THREAD_HANDLE.swap(0, Ordering::AcqRel);
            if h != 0 {
                if let Some(api) = load_winmm_api() {
                    unsafe {
                        let _ = (api.wait_single)(h as *mut c_void, 500);
                        let _ = (api.close_handle)(h as *mut c_void);
                    }
                }
            }
        }
    }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64", not(test))))]
mod runtime {
    use super::*;
    pub fn apply_vammoan_config(
        _engine: VamMoanEngineMode,
        _vm1: &VamMoanPackSettings,
        _vm2: &VamMoanPackSettings,
        _roots: &[String],
    ) {
    }
    pub fn ensure_voices_scanned(_roots: &[String]) {}
    pub fn pack_ui_info(_pack_idx: usize) -> PackUiInfo {
        PackUiInfo::default()
    }
    pub fn live_hud_snapshot() -> AudioHudSnapshot {
        AudioHudSnapshot::default()
    }
    pub fn push_options() {}
    pub fn set_speed(_speed: f32) {}
    pub fn set_paused(_paused: bool) {}
    #[allow(dead_code)]
    pub fn start_clip_audio(
        _source_path: &str,
        _roots: &[String],
        _url_clips: &[UrlAudioClip],
        _vammoan: &VamMoanConfig,
        _audio_events: &[AudioTriggerEvent],
        _moan_events: &[MoanTriggerEvent],
        _speed: f32,
    ) {
    }
    #[allow(dead_code)]
    pub fn tick_sync(
        _clip_time_sec: f32,
        _now_ms: u64,
        _paired_active: bool,
        _contact_mode: i64,
        _oral_role: i64,
    ) {
    }
    #[allow(dead_code)]
    pub fn on_spicy_audio_state(
        _st: SpicyAudioState,
        _roots: &[String],
        _now_ms: u64,
        _vam_playing: bool,
    ) -> bool {
        false
    }
    #[allow(dead_code)]
    pub fn tick_spicy_audio(_now_ms: u64, _vam_playing: bool) -> bool {
        false
    }
    #[allow(dead_code)]
    pub fn stop_spicy_audio() {}
    #[allow(dead_code)]
    pub fn stop_all() {}
    #[allow(dead_code)]
    pub fn rescan_voices(_roots: &[String]) {}
    #[allow(dead_code)]
    pub fn shutdown() {}
}

#[allow(unused_imports)]
pub use runtime::{
    on_spicy_audio_state, rescan_voices, shutdown, start_clip_audio, stop_all, stop_spicy_audio,
    tick_spicy_audio, tick_sync,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_wav_16bit_mono(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn wav_and_ogg_vorbis_decode_and_mix_cleanly() {
        // 1. Synthetic WAV 44.1 kHz sine tone
        let mut tone = Vec::with_capacity(2048);
        for i in 0..2048 {
            let phase = (i as f32) * 0.08;
            tone.push((phase.sin() * 16000.0) as i16);
        }
        let wav = build_test_wav_16bit_mono(44_100, &tone);
        assert_eq!(AudioCodec::detect("test.wav", &wav), Some(AudioCodec::Wav));

        let mut mixer = SoftwareMixer::new();
        mixer.channels[0] = MixChannel::new("test.wav", wav, false, MixGroup::Music, 0.8, 1.0);
        assert!(mixer.channels[0].is_some());

        // 2. Real Ogg Vorbis stream decoded via `rustb_vorbis` (`#![no_std]` pure Rust!)
        let tiny_ogg = rustb_vorbis::__doctest_tiny_ogg();
        assert_eq!(AudioCodec::detect("clip.ogg", &tiny_ogg), Some(AudioCodec::OggVorbis));
        mixer.channels[1] = MixChannel::new("clip.ogg", tiny_ogg, true, MixGroup::Voice, 0.9, 1.0);
        assert!(mixer.channels[1].is_some());

        let mut out = vec![0i16; MIX_FRAMES * 2];
        mixer.render_i16(&mut out);
        let peak = out.iter().map(|&s| (s as i32).abs()).max().unwrap_or(0);
        assert!(peak > 2000, "mixed WAV+OGG output must have audible signal, peak={peak}");
    }

    #[test]
    fn vammoan_voice_bucket_classifier_and_timeline_sync() {
        assert_eq!(classify_voice_clip("voices/Skye/breathing_01.ogg"), Some(VoiceBucket::Breathing));
        assert_eq!(classify_voice_clip("voices/bj_slurp_03.wav"), Some(VoiceBucket::Blowjob));
        assert_eq!(classify_voice_clip("voices/intensity3_moan_02.ogg"), Some(VoiceBucket::Intensity3));
        assert_eq!(classify_voice_clip("voices/orgasm_peak.mp3"), Some(VoiceBucket::Orgasm));
        assert_eq!(classify_voice_clip("voices/wet_squish_04.ogg"), Some(VoiceBucket::Squish));

        let a_evs = vec![
            AudioTriggerEvent {
                start_sec: 1.1,
                end_sec: 238.6,
                kind: AudioTriggerKind::PlayNowLoop,
                receiver_atom: String::from("AudioSource"),
                clip_name: String::from("CMC012R P1.ogg"),
            },
            AudioTriggerEvent {
                start_sec: 1.1,
                end_sec: 238.6,
                kind: AudioTriggerKind::PlayNowLoop,
                receiver_atom: String::from("AudioSourceD"),
                clip_name: String::from("CMC012R P1 Drums.ogg"),
            },
        ];
        let m_evs = vec![
            MoanTriggerEvent {
                time_sec: 0.0,
                state: Some(MoanState::Disabled),
                set_squishes: Some(false),
            },
            MoanTriggerEvent {
                time_sec: 15.0,
                state: Some(MoanState::Intensity3),
                set_squishes: Some(true),
            },
        ];
        let (fa0, fm0, w0) = collect_fired_triggers(-1.0, 0.2, &a_evs, &m_evs);
        assert!(fa0.is_empty() && fm0 == vec![0] && !w0);
        let (fa1, fm1, w1) = collect_fired_triggers(0.2, 1.2, &a_evs, &m_evs);
        assert_eq!(fa1, vec![0, 1]);
        assert!(fm1.is_empty() && !w1);
        let (_, fm2, _) = collect_fired_triggers(14.8, 15.2, &a_evs, &m_evs);
        assert_eq!(fm2, vec![1]);
        // Loop wrap back to t=0.05 fires t=0 trigger and flags `wrapped=true`!
        let (_, fm_wrap, wrapped) = collect_fired_triggers(239.0, 0.05, &a_evs, &m_evs);
        assert!(wrapped && fm_wrap == vec![0]);
    }

    #[test]
    fn real_scenes_parse_audio_and_vammoan_triggers_and_vama_v6_roundtrip() {
        for (label, rel, expect_audio, expect_moan) in [
            (
                "012",
                "/../inbox/bobinson-vam-anims/cyber-striptease/Saves/scene/CuddleMocap/012 Cyber Striptease.json.gz",
                true,
                false,
            ),
            (
                "049",
                "/../inbox/bobinson-vam-anims/confident-part3/Saves/scene/CuddleMocap/049 Confident - Part 3.json.gz",
                true,
                true,
            ),
        ] {
            let path = format!("{}{}", env!("CARGO_MANIFEST_DIR"), rel);
            if !std::path::Path::new(&path).exists() {
                continue;
            }
            let gz = std::fs::read(&path).expect("read gz");
            let mut i = 10usize;
            if (gz[3] & 0x08) != 0 {
                while i < gz.len() && gz[i] != 0 {
                    i += 1;
                }
                i += 1;
            }
            let raw = miniz_oxide::inflate::decompress_to_vec(&gz[i..gz.len() - 8]).expect("gunzip");
            let arch = crate::vam_parser::parse_vam_scene_json(&raw, label, 123, 456).expect("parse");

            if expect_audio {
                assert!(!arch.url_audio_clips.is_empty(), "{label} must parse URLAudioClipManager");
                let total_a: usize = arch.clips.iter().map(|c| c.audio_events.len()).sum();
                assert!(total_a >= 2, "{label} must parse AudioSource triggers, got {total_a}");
            }
            if expect_moan {
                assert!(arch.vammoan.present, "{label} must detect VAMMoan plugin storable");
                assert_eq!(arch.vammoan.voice, "Skye");
                let total_m: usize = arch.clips.iter().map(|c| c.moan_events.len()).sum();
                assert!(total_m >= 10, "{label} must parse VAMMoan intensity/orgasm triggers, got {total_m}");
            }

            // Verify VAMA v6 binary round-trip preserves ALL audio & VAMMoan metadata bit-exact!
            let bin = arch.to_bytes();
            let rt = crate::vam_parser::VamaArchive::from_bytes(&bin).expect("vama v6 rt");
            assert_eq!(rt.url_audio_clips, arch.url_audio_clips);
            assert_eq!(rt.vammoan, arch.vammoan);
            assert_eq!(rt.clips[0].audio_events, arch.clips[0].audio_events);
            assert_eq!(rt.clips[0].moan_events, arch.clips[0].moan_events);
        }
    }

    #[test]
    fn spicy_audio_state_parser_arousal_ramp_oral_and_priority_invariants() {
        // 1. Parse full Spicy Manager VISF/HC payload cleanly
        let raw = "active=1;source=visf;mode=3;oral=0;arousal=0.720;thrust=0.650;depth=0.800;climax=0;stage=Cowgirl_Fast";
        let st = SpicyAudioState::parse(raw).expect("valid spicy:audio_state");
        assert!(st.active);
        assert_eq!(st.source, "visf");
        assert_eq!(st.mode, 3);
        assert!(!st.oral);
        assert!((st.arousal - 0.72).abs() < 1e-4);
        assert!((st.thrust - 0.65).abs() < 1e-4);
        assert!((st.depth - 0.80).abs() < 1e-4);
        assert!(!st.climax);
        assert_eq!(st.stage, "Cowgirl_Fast");

        // 2. Vaginal/Anal smooth arousal ramp across Intensity0..4 + Orgasm + rhythmic Squish
        let cases: &[(f32, bool, VoiceBucket)] = &[
            (0.10, false, VoiceBucket::Intensity0),
            (0.30, false, VoiceBucket::Intensity1),
            (0.55, false, VoiceBucket::Intensity2),
            (0.75, false, VoiceBucket::Intensity3),
            (0.92, false, VoiceBucket::Intensity4),
            (0.95, true, VoiceBucket::Orgasm),
        ];
        for &(ar, clx, expected) in cases {
            let mut s = st.clone();
            s.arousal = ar;
            s.climax = clx;
            let (b, cad, sq, sq_cad) = select_spicy_voice_plan(&s, false);
            assert_eq!(b, Some(expected), "arousal={ar} climax={clx}");
            assert!(cad >= 950 && cad <= 2500);
            assert!(sq && sq_cad >= 500 && sq_cad <= 1500);
        }

        // Shallow/slow stroke suppresses squish cleanly
        let mut slow = st.clone();
        slow.depth = 0.20;
        slow.thrust = 0.15;
        let (_, _, sq_slow, _) = select_spicy_voice_plan(&slow, false);
        assert!(!sq_slow);

        // 3. Oral mode (mode=2 or oral=1) -> Blowjob + deep-stroke Squish + Breathing between strokes + Orgasm on climax
        let oral = SpicyAudioState::parse(
            "active=1;source=visf;mode=2;oral=1;arousal=0.600;thrust=0.800;depth=0.700;climax=0;stage=BJ_Deep",
        )
        .unwrap();
        let (ob, ocad, osq, osq_cad) = select_spicy_voice_plan(&oral, false);
        assert_eq!(ob, Some(VoiceBucket::Blowjob));
        assert!(ocad < 1500, "fast oral thrust should accelerate cadence: {ocad}");
        assert!(osq && osq_cad <= 950);

        let mut oral_pause = oral.clone();
        oral_pause.depth = 0.10;
        oral_pause.thrust = 0.10;
        assert_eq!(select_spicy_voice_plan(&oral_pause, true).0, Some(VoiceBucket::Breathing));

        let mut oral_clx = oral.clone();
        oral_clx.climax = true;
        assert_eq!(select_spicy_voice_plan(&oral_clx, false).0, Some(VoiceBucket::Orgasm));

        // 4. Foreplay (mode=1) -> Kissing -> Breathing -> Intensity0 -> Intensity1
        let fp0 = SpicyAudioState::parse("active=1;source=hc;mode=1;oral=0;arousal=0.10").unwrap();
        let fp1 = SpicyAudioState::parse("active=1;source=hc;mode=1;oral=0;arousal=0.40").unwrap();
        let fp2 = SpicyAudioState::parse("active=1;source=hc;mode=1;oral=0;arousal=0.70").unwrap();
        let fp3 = SpicyAudioState::parse("active=1;source=hc;mode=1;oral=0;arousal=0.88").unwrap();
        assert_eq!(select_spicy_voice_plan(&fp0, false).0, Some(VoiceBucket::Kissing));
        assert_eq!(select_spicy_voice_plan(&fp1, false).0, Some(VoiceBucket::Breathing));
        assert_eq!(select_spicy_voice_plan(&fp2, false).0, Some(VoiceBucket::Intensity0));
        assert_eq!(select_spicy_voice_plan(&fp3, false).0, Some(VoiceBucket::Intensity1));

        // 5. VaM-priority yield & active=0 stop
        assert!(should_drive_spicy_vammoan(false, true, true, &st));
        assert!(!should_drive_spicy_vammoan(true, true, true, &st)); // VaM playing yields VISF!
        assert!(!should_drive_spicy_vammoan(false, false, true, &st)); // toggle OFF
        assert!(!should_drive_spicy_vammoan(false, true, false, &st)); // voices OFF
        let stopped = SpicyAudioState::parse("active=0;source=visf;mode=0").unwrap();
        assert!(!should_drive_spicy_vammoan(false, true, true, &stopped));
        assert_eq!(select_spicy_voice_plan(&stopped, false).0, None);

        // 6. Stale heartbeat auto-stop (> 2.5 s)
        assert!(!is_spicy_audio_stale(10_000, 12_500));
        assert!(is_spicy_audio_stale(10_000, 12_501));
        assert!(is_spicy_audio_stale(0, 100));
    }

    #[test]
    fn shared_sfx_bundle_never_pollutes_vocal_buckets_and_vocal_clips_classify_cleanly() {
        assert!(is_shared_sfx_bundle("Custom/Scripts/VAMMoan/audio/voices-shared.voicebundle"));
        assert!(!is_shared_sfx_bundle("Custom/Scripts/VAMMoan/audio/voices.voicebundle"));

        // Slapping/spanking/opaque clips from `voices-shared.voicebundle` MUST go to Squish, NEVER
        // to Intensity1/2 vocal moan buckets!
        for clip in ["smack_01.ogg", "spank_04.ogg", "clap_02.ogg", "clip_1024.ogg", "voices-shared.voicebundle.ogg"] {
            assert_eq!(
                classify_vammoan_clip_with_hints(clip, &[], true, 0),
                VoiceBucket::Squish,
                "shared bundle clip '{clip}' must stay strictly in Squish SFX"
            );
            assert_eq!(
                classify_vammoan_clip_with_hints(clip, &[], true, 1),
                VoiceBucket::Squish
            );
        }
        // Explicit shared kiss & blowjob SFX still route cleanly
        assert_eq!(
            classify_vammoan_clip_with_hints("shared_kiss_01.ogg", &[], true, 0),
            VoiceBucket::Kissing
        );
        assert_eq!(
            classify_vammoan_clip_with_hints("bj_slurp_02.ogg", &[], true, 0),
            VoiceBucket::Blowjob
        );

        // Full Unity `m_Container` paths from `voices.voicebundle` classify ALL 9 vocal buckets!
        assert_eq!(
            classify_vammoan_clip_with_hints("assets/vammoan/voices/alice/breathing/01.ogg", &[], false, 0),
            VoiceBucket::Breathing
        );
        assert_eq!(
            classify_vammoan_clip_with_hints("assets/vammoan/voices/alice/kissing/01.ogg", &[], false, 0),
            VoiceBucket::Kissing
        );
        assert_eq!(
            classify_vammoan_clip_with_hints("assets/vammoan/voices/alice/blowjob/01.ogg", &[], false, 0),
            VoiceBucket::Blowjob
        );
        assert_eq!(
            classify_vammoan_clip_with_hints("assets/vammoan/voices/alice/intensity0/01.ogg", &[], false, 0),
            VoiceBucket::Intensity0
        );
        assert_eq!(
            classify_vammoan_clip_with_hints("assets/vammoan/voices/alice/intensity1/01.ogg", &[], false, 0),
            VoiceBucket::Intensity1
        );
        assert_eq!(
            classify_vammoan_clip_with_hints("assets/vammoan/voices/alice/intensity2/01.ogg", &[], false, 0),
            VoiceBucket::Intensity2
        );
        assert_eq!(
            classify_vammoan_clip_with_hints("assets/vammoan/voices/alice/intensity3/01.ogg", &[], false, 0),
            VoiceBucket::Intensity3
        );
        assert_eq!(
            classify_vammoan_clip_with_hints("assets/vammoan/voices/alice/intensity4/01.ogg", &[], false, 0),
            VoiceBucket::Intensity4
        );
        assert_eq!(
            classify_vammoan_clip_with_hints("assets/vammoan/voices/alice/orgasm/01.ogg", &[], false, 0),
            VoiceBucket::Orgasm
        );
        // Bundle name `"voices.voicebundle"` fallback does NOT force every clip into Intensity2!
        let mut seen_buckets = [false; NUM_VOICE_BUCKETS];
        for idx in 0..7 {
            let b = classify_vammoan_clip_with_hints("voices.voicebundle.ogg", &[], false, idx);
            seen_buckets[b as usize] = true;
        }
        assert!(seen_buckets[VoiceBucket::Breathing as usize]);
        assert!(seen_buckets[VoiceBucket::Intensity0 as usize]);
        assert!(seen_buckets[VoiceBucket::Intensity3 as usize]);
        assert!(seen_buckets[VoiceBucket::Orgasm as usize]);
        assert!(!seen_buckets[VoiceBucket::Squish as usize]);
    }

    #[test]
    fn real_vammoan1_and_vammoan2_clip_codes_and_persona_isolation() {
        // Every exact filename observed in bobinson's live VAMMoan 1 + VAMMoan 2 log!
        assert_eq!(classify_voice_clip("mbm_2_14.ogg"), Some(VoiceBucket::Breathing));
        assert_eq!(classify_voice_clip("mbn_0_10.ogg"), Some(VoiceBucket::Breathing));
        assert_eq!(classify_voice_clip("mbm_4_16.ogg"), Some(VoiceBucket::Breathing));
        assert_eq!(classify_voice_clip("ol_4_5_01.ogg"), Some(VoiceBucket::OneLiner));
        assert_eq!(classify_voice_clip("ol_2_4_01.ogg"), Some(VoiceBucket::OneLiner));
        assert_eq!(classify_voice_clip("op_01.ogg"), Some(VoiceBucket::Orgasm));
        assert_eq!(classify_voice_clip("r_3_05.ogg"), Some(VoiceBucket::Intensity3));
        assert_eq!(classify_voice_clip("bin_0_02.ogg"), Some(VoiceBucket::Breathing));
        assert_eq!(classify_voice_clip("bim_1_04.ogg"), Some(VoiceBucket::Breathing));
        assert_eq!(classify_voice_clip("spk_0_01.ogg"), Some(VoiceBucket::Squish));
        assert_eq!(classify_voice_clip("assets/vammoan2/_sfx/all/bj/f_bj_0_36.ogg"), Some(VoiceBucket::Blowjob));
        assert_eq!(classify_voice_clip("m_4_91.ogg"), Some(VoiceBucket::Intensity4));
        assert_eq!(classify_voice_clip("m0-08.ogg"), Some(VoiceBucket::Intensity0));
        assert_eq!(classify_voice_clip("m1-13.ogg"), Some(VoiceBucket::Intensity1));
        assert_eq!(classify_voice_clip("m2-18.ogg"), Some(VoiceBucket::Intensity2));
        assert_eq!(classify_voice_clip("m3-05.ogg"), Some(VoiceBucket::Intensity3));
        assert_eq!(classify_voice_clip("m4-15.ogg"), Some(VoiceBucket::Intensity4));
        assert_eq!(classify_voice_clip("f-bj0-05.ogg"), Some(VoiceBucket::Blowjob));
        assert_eq!(classify_voice_clip("m-bj0-50.ogg"), Some(VoiceBucket::Blowjob));
        assert_eq!(classify_voice_clip("k_02.ogg"), Some(VoiceBucket::Kissing));

        // Pussy slap & squish codes MUST route strictly to Squish (NEVER i1/i2/i3!)
        for sfx in ["psl0-09.ogg", "psl1-03.ogg", "psl1-09.ogg", "psl2-17.ogg", "sq0-09.ogg", "sqp0-18.ogg"] {
            assert_eq!(classify_voice_clip(sfx), Some(VoiceBucket::Squish), "sfx={sfx}");
            let (b, _, k) = classify_vammoan_clip_detailed(sfx, &[], false, 0);
            assert_eq!(b, VoiceBucket::Squish);
            assert_eq!(k, PersonaKind::SharedSfx);
        }

        // VAMMoan 1 vs VAMMoan 2 archive separation
        assert!(!is_vammoan2_archive("hazmhox.vammoan.25.var"));
        assert!(is_vammoan2_archive("hazmhox.vammoan2teaser.7.var"));
        assert!(is_vammoan2_archive("vamm2teaser.audiobundle"));

        // Auto persona picker strictly prefers Female over Male & Robot!
        let personas = vec![
            DiscoveredPersona {
                name: String::from("Robot Synth"),
                kind: PersonaKind::Robot,
                clip_count: 500,
                bucket_mask: 0x1FF,
            },
            DiscoveredPersona {
                name: String::from("Male Deep"),
                kind: PersonaKind::Male,
                clip_count: 400,
                bucket_mask: 0x1FF,
            },
            DiscoveredPersona {
                name: String::from("Skye"),
                kind: PersonaKind::Female,
                clip_count: 300,
                bucket_mask: 0x1FF,
            },
        ];
        assert_eq!(
            select_persona_for_pack(&personas, "auto"),
            Some((String::from("Skye"), PersonaKind::Female))
        );
        // Explicit user selection still lets user pick Male or Robot intentionally!
        assert_eq!(
            select_persona_for_pack(&personas, "Male Deep"),
            Some((String::from("Male Deep"), PersonaKind::Male))
        );

        // Separate VAMMoan 1 / VAMMoan 2 settings knobs (intensity clamp, toggles, pitch, cadence)
        let mut cfg = VamMoanPackSettings::default();
        cfg.intensity_min = 1;
        cfg.intensity_max = 3;
        cfg.breathing_enabled = false;
        cfg.blowjob_enabled = false;
        cfg.orgasm_enabled = false;
        cfg.squish_enabled = false;
        cfg.pitch_pct = 110;
        cfg.cadence_ms = 2100;
        assert_eq!(cfg.apply_to_vocal_bucket(VoiceBucket::Breathing), None);
        assert_eq!(cfg.apply_to_vocal_bucket(VoiceBucket::Blowjob), None);
        assert_eq!(cfg.apply_to_vocal_bucket(VoiceBucket::Orgasm), None);
        assert_eq!(cfg.apply_to_vocal_bucket(VoiceBucket::Intensity0).map(|x| x.0), Some(VoiceBucket::Intensity1));
        assert_eq!(cfg.apply_to_vocal_bucket(VoiceBucket::Intensity4).map(|x| x.0), Some(VoiceBucket::Intensity3));
        assert_eq!(cfg.squish_gain(), 0.0);
        assert!((cfg.effective_pitch(1.0) - 1.10).abs() < 1e-4);
        assert_eq!(cfg.scale_cadence_ms(1400), 2100);
    }

    #[test]
    fn polyphonic_unison_cunnilingus_and_lipsync_rms_envelope() {
        // 1. Cunnilingus (`oral_role=2`, `activity=cunnilingus`) plays ALL 3 channels in UNISON:
        //    Lucia pleasure moans (`CH_VOICE`), wet oral/licking SFX (`CH_ORAL`), AND soft squishes (`CH_SQUISH`)!
        let cunn = SpicyAudioState::parse(
            "active=1;source=visf;mode=2;oral=1;oral_role=2;activity=cunnilingus;arousal=0.720;thrust=0.600;depth=0.550;climax=0;stage=Cunnilingus_Fast",
        )
        .expect("parse cunnilingus");
        assert_eq!(cunn.resolved_activity(), SpicyActivity::Cunnilingus);
        let plan = select_spicy_unison_plan(&cunn, false, 0);
        assert_eq!(plan.vocal_bucket, Some(VoiceBucket::Intensity3));
        assert_eq!(plan.oral_bucket, Some(VoiceBucket::Blowjob));
        assert!(plan.squish_on, "cunnilingus deep/active stroke must layer gentle squish");

        // Backward-compat stage-name fallback if an older Spicy Manager omits `oral_role`/`activity`
        let cunn_old = SpicyAudioState::parse(
            "active=1;source=visf;mode=2;oral=1;arousal=0.500;thrust=0.400;depth=0.400;stage=Facesitting_Lick",
        )
        .unwrap();
        assert_eq!(cunn_old.resolved_activity(), SpicyActivity::Cunnilingus);

        // 2. Blowjob (`oral_role=1`) runs concurrent vocals (`CH_VOICE`) + wet oral (`CH_ORAL`) + squish (`CH_SQUISH`)!
        let bj = SpicyAudioState::parse(
            "active=1;source=visf;mode=2;oral=1;oral_role=1;activity=blowjob;arousal=0.550;thrust=0.700;depth=0.650;stage=BJ_Deep",
        )
        .unwrap();
        let bj_plan = select_spicy_unison_plan(&bj, false, 0);
        assert!(bj_plan.vocal_bucket.is_some());
        assert_eq!(bj_plan.oral_bucket, Some(VoiceBucket::Blowjob));
        assert!(bj_plan.squish_on);

        // 3. Vaginal (`mode=3`) runs vocals + skin slaps/squishes concurrently in unison!
        let vag = SpicyAudioState::parse(
            "active=1;source=visf;mode=3;oral=0;oral_role=0;activity=vaginal;arousal=0.880;thrust=0.750;depth=0.700;stage=Cowgirl",
        )
        .unwrap();
        let vag_plan = select_spicy_unison_plan(&vag, false, 3);
        assert_eq!(vag_plan.vocal_bucket, Some(VoiceBucket::OneLiner));
        assert!(vag_plan.squish_on);

        // 4. Real-time PCM RMS Lip-Sync tracks ONLY `CH_VOICE` (music on `CH_0` does NOT move lips!)
        let mut tone = Vec::with_capacity(2048);
        for i in 0..2048 {
            tone.push((((i as f32) * 0.12).sin() * 20000.0) as i16);
        }
        let wav_music = build_test_wav_16bit_mono(44_100, &tone);
        let wav_voice = build_test_wav_16bit_mono(44_100, &tone);

        let mut mixer = SoftwareMixer::new();
        let mut out = vec![0i16; MIX_FRAMES * 2];
        mixer.channels[0] = MixChannel::new("music.wav", wav_music, true, MixGroup::Music, 0.9, 1.0);
        mixer.render_i16(&mut out);
        assert!(
            mixer.lipsync_env < 0.01,
            "music-only playback must NOT trigger lip-sync (got {})",
            mixer.lipsync_env
        );

        mixer.channels[CH_VOICE] = MixChannel::new("moan.wav", wav_voice, false, MixGroup::Voice, 1.0, 1.0);
        mixer.render_i16(&mut out);
        assert!(
            mixer.lipsync_env > 0.20,
            "vocal playback on CH_VOICE must drive RMS lip-sync envelope > 0.20 (got {})",
            mixer.lipsync_env
        );

        // Stopping CH_VOICE decays lip-sync smoothly back toward 0!
        mixer.channels[CH_VOICE] = None;
        for _ in 0..14 {
            mixer.render_i16(&mut out);
        }
        assert!(
            mixer.lipsync_env < 0.05,
            "silence must decay lip-sync envelope toward 0 (got {})",
            mixer.lipsync_env
        );
    }

    #[test]
    fn real_017_var_parses_scene_driven_vammoan_v1_claire_and_42_triggers_vama_v7() {
        let path = format!(
            "{}/../inbox/bobinson-20270101-1041/CuddleMocap.017-Her-Sex-Playlist.4.var",
            env!("CARGO_MANIFEST_DIR")
        );
        if !std::path::Path::new(&path).exists() {
            return;
        }
        let raw = std::fs::read(&path).expect("read 017.var");
        let arch = crate::vam_parser::parse_vam_var_bytes(&raw, "017", 1, 2).expect("parse 017.var");
        assert!(arch.vammoan.present, "017.var must detect VAMMoan plugin");
        assert_eq!(arch.vammoan.version, 1, "017.var meta.json depends on hazmhox.vammoan.23 (V1)");
        assert_eq!(arch.vammoan.voice, "Claire");
        assert!(arch.vammoan.squishes_enabled && arch.vammoan.slaps_enabled);
        let total_m: usize = arch.clips.iter().map(|c| c.moan_events.len()).sum();
        assert!(total_m >= 35, "017.var must parse >= 35 Timeline VAMMoan triggers, got {total_m}");

        let bin = arch.to_bytes();
        let rt = crate::vam_parser::VamaArchive::from_bytes(&bin).expect("vama v7 rt");
        assert_eq!(rt.vammoan, arch.vammoan);
        assert_eq!(rt.clips.len(), arch.clips.len());
        let rt_m: usize = rt.clips.iter().map(|c| c.moan_events.len()).sum();
        assert_eq!(rt_m, total_m);
    }
}
