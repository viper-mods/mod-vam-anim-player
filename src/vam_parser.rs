//! Streaming Virt-A-Mate (`.var` ZIP & `.json`) `AcidBubbles.Timeline` parser and
//! compact `.vama` binary cache (`#![no_std]` + `alloc`).
//!
//! Avoids allocating a full JSON DOM (a single CuddleMocap scene JSON can exceed 165 MB and
//! 3 million lines); instead scans raw UTF-8 bytes in a single pass, decoding `SerializeMode=2`
//! compact hex keyframes (`A`/`B`/`C`/`D`) and `SerializeMode=0/1` dictionary keyframes directly
//! into compact 30 Hz `.vama` clips (~2 MB per 4-minute dance, `< 5 ms` reload).

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::math3d::{
    abs_f32, atan2_f32, unity_euler_deg_to_quat, unity_pos_to_rage, unity_quat_to_rage, v_add,
    Quat,
};

/// Binary `.vama` magic and format version.
pub const VAMA_MAGIC: [u8; 4] = *b"VAMA";
pub const VAMA_VERSION: u32 = 7;

/// Default uniform bake sample rate (Hz) for `.vama` clips.
pub const BAKE_FPS: f32 = 30.0;
/// Maximum allowed inflated JSON size inside a `.var` archive (256 MiB).
pub const MAX_JSON_INFLATE_BYTES: usize = 256 * 1024 * 1024;
/// Maximum frames per clip (30 Hz * 30 minutes = 54,000 frames).
pub const MAX_CLIP_FRAMES: usize = 54_000;

/// Canonical VaM `Person` `FreeControllerV3` slots (`0..NUM_VAM_CTRLS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum VamCtrl {
    Control = 0,
    Hip = 1,
    Pelvis = 2,
    Chest = 3,
    Head = 4,
    LHand = 5,
    RHand = 6,
    LFoot = 7,
    RFoot = 8,
    LKnee = 9,
    RKnee = 10,
    LElbow = 11,
    RElbow = 12,
    LArm = 13,
    RArm = 14,
    LThigh = 15,
    RThigh = 16,
}

pub const NUM_VAM_CTRLS: usize = 17;

impl VamCtrl {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "control" => Some(Self::Control),
            "hipControl" => Some(Self::Hip),
            "pelvisControl" => Some(Self::Pelvis),
            "chestControl" => Some(Self::Chest),
            "headControl" => Some(Self::Head),
            "lHandControl" => Some(Self::LHand),
            "rHandControl" => Some(Self::RHand),
            "lFootControl" => Some(Self::LFoot),
            "rFootControl" => Some(Self::RFoot),
            "lKneeControl" => Some(Self::LKnee),
            "rKneeControl" => Some(Self::RKnee),
            "lElbowControl" => Some(Self::LElbow),
            "rElbowControl" => Some(Self::RElbow),
            "lArmControl" => Some(Self::LArm),
            "rArmControl" => Some(Self::RArm),
            "lThighControl" => Some(Self::LThigh),
            "rThighControl" => Some(Self::RThigh),
            _ => None,
        }
    }

    #[inline]
    pub const fn bit(self) -> u32 {
        1u32 << (self as usize)
    }
}

/// Number of packed finger parameters per frame:
/// 2 hands × 5 fingers × 3 bends (`[0..30]`) + 2 hands × 5 proximal spreads (`[30..40]`).
pub const NUM_FINGER_PARAMS: usize = 40;

/// Canonical facial expression channels (`0..NUM_FACE_CHANNELS`) mapped from VaM `Face` morphs
/// onto GTA VI's RAGE 9 `FacialTranslation` channels.
pub const NUM_FACE_CHANNELS: usize = 16;

pub const FACE_JAW_OPEN: usize = 0;
pub const FACE_JAW_SIDE: usize = 1;
pub const FACE_LID_L: usize = 2;
pub const FACE_LID_R: usize = 3;
pub const FACE_SQUINT_L: usize = 4;
pub const FACE_SQUINT_R: usize = 5;
pub const FACE_BROW_L: usize = 6;
pub const FACE_BROW_R: usize = 7;
pub const FACE_CHEEK_L: usize = 8;
pub const FACE_CHEEK_R: usize = 9;
pub const FACE_SMILE_L: usize = 10;
pub const FACE_SMILE_R: usize = 11;
pub const FACE_FUNNEL: usize = 12;
pub const FACE_PUCKER: usize = 13;
pub const FACE_LIP_UP: usize = 14;
pub const FACE_LIP_DOWN: usize = 15;

/// One controller's Unity-space pose packed for `.vama` storage (20 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PackedCtrlPose {
    /// Position in Unity LH Y-up meters (`control`-local).
    pub pos: [f32; 3],
    /// Unit quaternion `[x, y, z, w]` in Unity LH Y-up, quantized `q * 32767`.
    pub rot_q16: [i16; 4],
}

/// One baked animation frame at uniform `fps` inside a [`VamaClip`].
#[derive(Clone, Debug, PartialEq)]
pub struct VamaFrame {
    /// Packed controller poses in ascending bit order of `clip.ctrl_mask`.
    pub ctrls: Vec<PackedCtrlPose>,
    /// Finger flexion/spread angles in degrees (`[-127..=127]`).
    /// Layout: `L thumb..pinky (prox,mid,dist)` `[0..15]`, `R thumb..pinky` `[15..30]`,
    /// `L spreads` `[30..35]`, `R spreads` `[35..40]`.
    pub fingers: [i8; NUM_FINGER_PARAMS],
    /// Canonical facial morph weights (`[-10000..=10000]` => `[-1.0..=1.0]`).
    pub face: [i16; NUM_FACE_CHANNELS],
}

/// One decoded controller pose in Unity coordinates (unpacked / interpolated).
#[derive(Clone, Copy, Debug, Default)]
pub struct SampledCtrl {
    pub present: bool,
    pub pos_u: [f32; 3],
    pub rot_u: Quat,
}

/// Fully interpolated frame at arbitrary timestamp `t` ready for [`crate::ik_solver`].
#[derive(Clone, Debug)]
pub struct SampledVamFrame {
    pub ctrls: [SampledCtrl; NUM_VAM_CTRLS],
    pub fingers_deg: [f32; NUM_FINGER_PARAMS],
    pub face: [f32; NUM_FACE_CHANNELS],
    pub has_fingers: bool,
    pub has_face: bool,
}

/// Synchronized secondary `Person` actor data attached to a [`VamaClip`] for paired 2-person playback.
#[derive(Clone, Debug, PartialEq)]
pub struct VamaPartnerClip {
    pub actor_name: String,
    /// Partner B's frame-0 horizontal offset relative to Actor A's frame-0 hip in Actor A's
    /// un-yawed RAGE 9 Z-up frame (`+X` Right, `+Y` Forward, `Z = 0` ground plane).
    pub rel_pos_r: [f32; 3],
    /// Partner B's frame-0 yaw relative to Actor A's frame-0 heading (radians, CCW around `+Z`).
    pub rel_yaw_rad: f32,
    /// Ready-to-solve clip for Partner B (animated 30 Hz frames if driven by own Timeline or
    /// cross-atom tracks, or compact 1-frame static pose if seated/watching).
    pub clip: Box<VamaClip>,
}

/// One VaM `CoreControl -> URLAudioClipManager` entry mapping clip display name -> package URL
/// (e.g. `"CMC012R P1.ogg"` -> `"SELF:/Custom/Sounds/CuddleMocap/CMC012R P1.ogg"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UrlAudioClip {
    pub display_name: String,
    pub url: String,
}

/// Parsed scene-level `VAMMoan` (V1 or V2) plugin configuration (`plugin#*_VAMMoan*` + `meta.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct VamMoanConfig {
    pub present: bool,
    /// `0` = Auto/Unknown, `1` = VAMMoan 1 (`hazmhox.vammoan.*`), `2` = VAMMoan 2 (`hazmhox.vammoan2*`).
    pub version: u8,
    pub voice: String,
    pub pitch: f32,
    pub volume: f32,
    pub squishes_enabled: bool,
    pub slaps_enabled: bool,
    pub slap_volume: f32,
    pub blowjob_enabled: bool,
    pub breathing_enabled: bool,
    pub max_intensity: u8,
}

impl Default for VamMoanConfig {
    fn default() -> Self {
        Self {
            present: false,
            version: 0,
            voice: String::new(),
            pitch: 1.0,
            volume: 1.0,
            squishes_enabled: false,
            slaps_enabled: false,
            slap_volume: 0.60,
            blowjob_enabled: true,
            breathing_enabled: true,
            max_intensity: 4,
        }
    }
}

/// Action kind for a `VamTimeline` `AudioSource` trigger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AudioTriggerKind {
    PlayNow = 0,
    PlayNowLoop = 1,
    Stop = 2,
}

impl AudioTriggerKind {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::PlayNowLoop,
            2 => Self::Stop,
            _ => Self::PlayNow,
        }
    }
}

/// One timed `AudioSource` event parsed from a clip's `VamTimeline` `Triggers[]`.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioTriggerEvent {
    pub start_sec: f32,
    pub end_sec: f32,
    pub kind: AudioTriggerKind,
    pub receiver_atom: String,
    pub clip_name: String,
}

/// Canonical `VAMMoan` (v1 & v2) voice state triggered by `VamTimeline` or live Paired contact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MoanState {
    Disabled = 0,
    Breathing = 1,
    Kissing = 2,
    Blowjob = 3,
    Intensity0 = 4,
    Intensity1 = 5,
    Intensity2 = 6,
    Intensity3 = 7,
    Intensity4 = 8,
    Orgasm = 9,
    OneLiner = 10,
}

impl MoanState {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Disabled),
            1 => Some(Self::Breathing),
            2 => Some(Self::Kissing),
            3 => Some(Self::Blowjob),
            4 => Some(Self::Intensity0),
            5 => Some(Self::Intensity1),
            6 => Some(Self::Intensity2),
            7 => Some(Self::Intensity3),
            8 => Some(Self::Intensity4),
            9 => Some(Self::Orgasm),
            10 => Some(Self::OneLiner),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Disabled => "Disabled",
            Self::Breathing => "Breathing",
            Self::Kissing => "Kissing",
            Self::Blowjob => "Blowjob",
            Self::Intensity0 => "Intensity 0",
            Self::Intensity1 => "Intensity 1",
            Self::Intensity2 => "Intensity 2",
            Self::Intensity3 => "Intensity 3",
            Self::Intensity4 => "Intensity 4",
            Self::Orgasm => "Orgasm",
            Self::OneLiner => "One-Liner",
        }
    }

    pub fn from_vammoan_target(target: &str) -> Option<Self> {
        let l = target.trim().to_ascii_lowercase();
        if l.contains("disabled") || l.contains("disable") || l == "off" || l == "stop" {
            Some(Self::Disabled)
        } else if l.contains("oneliner") || l.contains("one-liner") || l.contains("one liner") {
            Some(Self::OneLiner)
        } else if l.contains("orgasm") || l.contains("climax") {
            Some(Self::Orgasm)
        } else if l.contains("blowjob") || l.contains("oral") || l.contains("bj") {
            Some(Self::Blowjob)
        } else if l.contains("kiss") {
            Some(Self::Kissing)
        } else if l.contains("breath") {
            Some(Self::Breathing)
        } else if l.contains("intensity 4") || l.contains("intensity4") {
            Some(Self::Intensity4)
        } else if l.contains("intensity 3") || l.contains("intensity3") {
            Some(Self::Intensity3)
        } else if l.contains("intensity 2") || l.contains("intensity2") {
            Some(Self::Intensity2)
        } else if l.contains("intensity 1") || l.contains("intensity1") {
            Some(Self::Intensity1)
        } else if l.contains("intensity 0") || l.contains("intensity0") {
            Some(Self::Intensity0)
        } else {
            None
        }
    }
}

/// One timed `VAMMoan` trigger event inside a clip's `VamTimeline` `Triggers[]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoanTriggerEvent {
    pub time_sec: f32,
    pub state: Option<MoanState>,
    pub set_squishes: Option<bool>,
}

/// One ready-to-play VaM animation clip (either freshly parsed or loaded from `.vama`).
#[derive(Clone, Debug, PartialEq)]
pub struct VamaClip {
    pub name: String,
    pub segment: String,
    /// Owning VaM `Person` atom name (e.g. `"Girl"`, `"Person"`).
    pub actor_name: String,
    pub duration_sec: f32,
    pub fps: f32,
    pub looped: bool,
    /// Bitmask of [`VamCtrl`] indices present in each frame's `ctrls` slice.
    pub ctrl_mask: u32,
    pub has_fingers: bool,
    pub has_face: bool,
    /// Frame-0 hip position in RAGE 9 Z-up space (`+X` Right, `+Y` Fwd, `+Z` Up).
    pub anchor_hip_r: [f32; 3],
    /// Frame-0 facing yaw in RAGE 9 Z-up (radians around `+Z`, `0` = facing `+Y`).
    pub anchor_yaw_rad: f32,
    /// Minimum foot height in RAGE 9 Z-up meters across the clip (used for floor grounding).
    pub min_foot_z: f32,
    pub frames: Vec<VamaFrame>,
    /// Optional synchronized second `Person` actor detected in the same VaM scene.
    pub partner: Option<VamaPartnerClip>,
    /// Timed `AudioSource` playback triggers (`PlayNow` / `PlayNowLoop` / `Stop`).
    pub audio_events: Vec<AudioTriggerEvent>,
    /// Timed `VAMMoan` voice/intensity/squish triggers.
    pub moan_events: Vec<MoanTriggerEvent>,
}

impl VamaClip {
    #[inline]
    pub fn controller_count(&self) -> u32 {
        self.ctrl_mask.count_ones()
    }

    #[allow(dead_code)]
    #[inline]
    pub fn ctrl_slot(&self, ctrl: VamCtrl) -> Option<usize> {
        let bit = ctrl.bit();
        if (self.ctrl_mask & bit) == 0 {
            return None;
        }
        let lower_mask = bit - 1;
        Some((self.ctrl_mask & lower_mask).count_ones() as usize)
    }

    /// Samples this clip at `time_sec` with SLERP on controller quaternions and linear
    /// interpolation on positions, finger bends, and facial weights.
    pub fn sample(&self, time_sec: f32, loop_override: Option<bool>) -> SampledVamFrame {
        let mut out = SampledVamFrame {
            ctrls: [SampledCtrl::default(); NUM_VAM_CTRLS],
            fingers_deg: [0.0; NUM_FINGER_PARAMS],
            face: [0.0; NUM_FACE_CHANNELS],
            has_fingers: self.has_fingers,
            has_face: self.has_face,
        };
        let n = self.frames.len();
        if n == 0 {
            return out;
        }
        let dur = self.duration_sec.max(1e-3);
        let do_loop = loop_override.unwrap_or(self.looped);
        let t = if do_loop {
            let q = time_sec / dur;
            let k = (if q >= 0.0 { q as i64 } else { (q as i64) - 1 }) as f32;
            let mut m = time_sec - k * dur;
            if m < 0.0 { m += dur; }
            if m >= dur { m -= dur; }
            m.clamp(0.0, dur)
        } else {
            time_sec.clamp(0.0, dur)
        };
        let fpos = (t * self.fps).clamp(0.0, (n.saturating_sub(1)) as f32);
        let i0 = (fpos as usize).min(n - 1);
        let i1 = if i0 + 1 < n {
            i0 + 1
        } else if do_loop && n > 1 {
            0
        } else {
            i0
        };
        let frac = (fpos - i0 as f32).clamp(0.0, 1.0);
        let f0 = &self.frames[i0];
        let f1 = &self.frames[i1];

        let mut packed_idx = 0usize;
        for ci in 0..NUM_VAM_CTRLS {
            if (self.ctrl_mask & (1u32 << ci)) == 0 {
                continue;
            }
            if packed_idx < f0.ctrls.len() && packed_idx < f1.ctrls.len() {
                let a = f0.ctrls[packed_idx];
                let b = f1.ctrls[packed_idx];
                let pos = [
                    a.pos[0] + (b.pos[0] - a.pos[0]) * frac,
                    a.pos[1] + (b.pos[1] - a.pos[1]) * frac,
                    a.pos[2] + (b.pos[2] - a.pos[2]) * frac,
                ];
                let qa = Quat::unpack_i16(a.rot_q16);
                let qb = Quat::unpack_i16(b.rot_q16);
                out.ctrls[ci] = SampledCtrl {
                    present: true,
                    pos_u: pos,
                    rot_u: Quat::slerp(qa, qb, frac),
                };
            }
            packed_idx += 1;
        }
        if self.has_fingers {
            for k in 0..NUM_FINGER_PARAMS {
                let a = f0.fingers[k] as f32;
                let b = f1.fingers[k] as f32;
                out.fingers_deg[k] = a + (b - a) * frac;
            }
        }
        if self.has_face {
            const INV_FACE: f32 = 1.0 / 10_000.0;
            for k in 0..NUM_FACE_CHANNELS {
                let a = f0.face[k] as f32 * INV_FACE;
                let b = f1.face[k] as f32 * INV_FACE;
                out.face[k] = a + (b - a) * frac;
            }
        }
        out
    }
}

/// Complete parsed archive / scene bundle stored in a `.vama` file.
#[derive(Clone, Debug, PartialEq)]
pub struct VamaArchive {
    pub scene_title: String,
    pub source_size: u64,
    pub source_mtime: u64,
    pub clips: Vec<VamaClip>,
    /// Scene `URLAudioClipManager` clip URL mappings (`displayName -> SELF:/... or Pkg:/...`).
    pub url_audio_clips: Vec<UrlAudioClip>,
    /// Scene-level `VAMMoan` plugin defaults (if present).
    pub vammoan: VamMoanConfig,
}

// =================================================================================================
// 1. Compact Binary `.vama` Serialization & Loading
// =================================================================================================

fn push_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u16::MAX as usize) as u16;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(&bytes[..len as usize]);
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.data.len() {
            return None;
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Some(s)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn i8(&mut self) -> Option<i8> {
        Some(self.u8()? as i8)
    }
    fn u16(&mut self) -> Option<u16> {
        let b = self.take(2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }
    fn i16(&mut self) -> Option<i16> {
        let b = self.take(2)?;
        Some(i16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Option<u64> {
        let b = self.take(8)?;
        Some(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn f32(&mut self) -> Option<f32> {
        let b = self.take(4)?;
        Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn string(&mut self) -> Option<String> {
        let len = self.u16()? as usize;
        let b = self.take(len)?;
        Some(String::from_utf8_lossy(b).into_owned())
    }
}

fn write_clip_v3(buf: &mut Vec<u8>, c: &VamaClip, allow_partner: bool) {
    push_str(buf, &c.name);
    push_str(buf, &c.segment);
    push_str(buf, &c.actor_name);
    buf.extend_from_slice(&c.duration_sec.to_le_bytes());
    buf.extend_from_slice(&c.fps.to_le_bytes());
    buf.push(if c.looped { 1 } else { 0 });
    buf.push(if c.has_fingers { 1 } else { 0 });
    buf.push(if c.has_face { 1 } else { 0 });
    let has_partner = allow_partner && c.partner.is_some();
    buf.push(if has_partner { 1 } else { 0 });
    buf.extend_from_slice(&c.ctrl_mask.to_le_bytes());
    for v in c.anchor_hip_r {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&c.anchor_yaw_rad.to_le_bytes());
    buf.extend_from_slice(&c.min_foot_z.to_le_bytes());
    buf.extend_from_slice(&(c.frames.len() as u32).to_le_bytes());

    let n_ctrls = c.controller_count() as usize;
    for f in &c.frames {
        for ci in 0..n_ctrls {
            let cp = f.ctrls.get(ci).copied().unwrap_or_default();
            for v in cp.pos {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for q in cp.rot_q16 {
                buf.extend_from_slice(&q.to_le_bytes());
            }
        }
        if c.has_fingers {
            for &fg in &f.fingers {
                buf.push(fg as u8);
            }
        }
        if c.has_face {
            for &fc in &f.face {
                buf.extend_from_slice(&fc.to_le_bytes());
            }
        }
    }

    if let (true, Some(p)) = (allow_partner, c.partner.as_ref()) {
        push_str(buf, &p.actor_name);
        for v in p.rel_pos_r {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&p.rel_yaw_rad.to_le_bytes());
        write_clip_v3(buf, &p.clip, false);
    }

    // VAMA v6: Audio & VAMMoan timeline triggers
    let a_len = c.audio_events.len().min(512) as u16;
    buf.extend_from_slice(&a_len.to_le_bytes());
    for ev in c.audio_events.iter().take(a_len as usize) {
        buf.extend_from_slice(&ev.start_sec.to_le_bytes());
        buf.extend_from_slice(&ev.end_sec.to_le_bytes());
        buf.push(ev.kind as u8);
        push_str(buf, &ev.receiver_atom);
        push_str(buf, &ev.clip_name);
    }
    let m_len = c.moan_events.len().min(1024) as u16;
    buf.extend_from_slice(&m_len.to_le_bytes());
    for ev in c.moan_events.iter().take(m_len as usize) {
        buf.extend_from_slice(&ev.time_sec.to_le_bytes());
        buf.push(ev.state.map(|s| s as u8).unwrap_or(0xFF));
        buf.push(match ev.set_squishes {
            None => 0xFF,
            Some(false) => 0,
            Some(true) => 1,
        });
    }
}

fn read_clip_v3(r: &mut Reader<'_>, allow_partner: bool) -> Result<VamaClip, String> {
    let name = r.string().ok_or_else(|| String::from("truncated clip name"))?;
    let segment = r.string().ok_or_else(|| String::from("truncated segment"))?;
    let actor_name = r.string().ok_or_else(|| String::from("truncated actor_name"))?;
    let duration_sec = r.f32().ok_or_else(|| String::from("truncated duration"))?;
    let fps = r.f32().ok_or_else(|| String::from("truncated fps"))?;
    let looped = r.u8().ok_or_else(|| String::from("truncated looped"))? != 0;
    let has_fingers = r.u8().ok_or_else(|| String::from("truncated has_fingers"))? != 0;
    let has_face = r.u8().ok_or_else(|| String::from("truncated has_face"))? != 0;
    let has_partner = r.u8().ok_or_else(|| String::from("truncated has_partner"))? != 0;
    let ctrl_mask = r.u32().ok_or_else(|| String::from("truncated ctrl_mask"))?;
    let ahx = r.f32().ok_or_else(|| String::from("truncated anchor"))?;
    let ahy = r.f32().ok_or_else(|| String::from("truncated anchor"))?;
    let ahz = r.f32().ok_or_else(|| String::from("truncated anchor"))?;
    let anchor_yaw_rad = r.f32().ok_or_else(|| String::from("truncated anchor_yaw"))?;
    let min_foot_z = r.f32().ok_or_else(|| String::from("truncated min_foot_z"))?;
    let frame_count = r.u32().ok_or_else(|| String::from("truncated frame_count"))? as usize;
    if frame_count > MAX_CLIP_FRAMES {
        return Err(format!("frame_count {frame_count} exceeds limit"));
    }
    let n_ctrls = (ctrl_mask & ((1u32 << NUM_VAM_CTRLS) - 1)).count_ones() as usize;
    let mut frames = Vec::with_capacity(frame_count);
    for _ in 0..frame_count {
        let mut ctrls = Vec::with_capacity(n_ctrls);
        for _ in 0..n_ctrls {
            let px = r.f32().ok_or_else(|| String::from("truncated pos"))?;
            let py = r.f32().ok_or_else(|| String::from("truncated pos"))?;
            let pz = r.f32().ok_or_else(|| String::from("truncated pos"))?;
            let qx = r.i16().ok_or_else(|| String::from("truncated rot"))?;
            let qy = r.i16().ok_or_else(|| String::from("truncated rot"))?;
            let qz = r.i16().ok_or_else(|| String::from("truncated rot"))?;
            let qw = r.i16().ok_or_else(|| String::from("truncated rot"))?;
            ctrls.push(PackedCtrlPose {
                pos: [px, py, pz],
                rot_q16: [qx, qy, qz, qw],
            });
        }
        let mut fingers = [0i8; NUM_FINGER_PARAMS];
        if has_fingers {
            for fg in &mut fingers {
                *fg = r.i8().ok_or_else(|| String::from("truncated fingers"))?;
            }
        }
        let mut face = [0i16; NUM_FACE_CHANNELS];
        if has_face {
            for fc in &mut face {
                *fc = r.i16().ok_or_else(|| String::from("truncated face"))?;
            }
        }
        frames.push(VamaFrame { ctrls, fingers, face });
    }

    let partner = if has_partner {
        if !allow_partner {
            return Err(String::from("nested partner clip unsupported"));
        }
        let p_actor = r.string().ok_or_else(|| String::from("truncated partner actor"))?;
        let rx = r.f32().ok_or_else(|| String::from("truncated partner rel_pos"))?;
        let ry = r.f32().ok_or_else(|| String::from("truncated partner rel_pos"))?;
        let rz = r.f32().ok_or_else(|| String::from("truncated partner rel_pos"))?;
        let ryaw = r.f32().ok_or_else(|| String::from("truncated partner rel_yaw"))?;
        let p_clip = read_clip_v3(r, false)?;
        Some(VamaPartnerClip {
            actor_name: p_actor,
            rel_pos_r: [rx, ry, rz],
            rel_yaw_rad: ryaw,
            clip: Box::new(p_clip),
        })
    } else {
        None
    };

    let a_len = r.u16().ok_or_else(|| String::from("truncated audio_events len"))? as usize;
    if a_len > 512 {
        return Err(format!("excessive audio_events {a_len}"));
    }
    let mut audio_events = Vec::with_capacity(a_len);
    for _ in 0..a_len {
        let start_sec = r.f32().ok_or_else(|| String::from("truncated audio start"))?;
        let end_sec = r.f32().ok_or_else(|| String::from("truncated audio end"))?;
        let kind = AudioTriggerKind::from_u8(r.u8().ok_or_else(|| String::from("truncated audio kind"))?);
        let receiver_atom = r.string().ok_or_else(|| String::from("truncated audio receiver"))?;
        let clip_name = r.string().ok_or_else(|| String::from("truncated audio clip"))?;
        audio_events.push(AudioTriggerEvent {
            start_sec,
            end_sec,
            kind,
            receiver_atom,
            clip_name,
        });
    }
    let m_len = r.u16().ok_or_else(|| String::from("truncated moan_events len"))? as usize;
    if m_len > 1024 {
        return Err(format!("excessive moan_events {m_len}"));
    }
    let mut moan_events = Vec::with_capacity(m_len);
    for _ in 0..m_len {
        let time_sec = r.f32().ok_or_else(|| String::from("truncated moan time"))?;
        let st_b = r.u8().ok_or_else(|| String::from("truncated moan state"))?;
        let sq_b = r.u8().ok_or_else(|| String::from("truncated moan squish"))?;
        moan_events.push(MoanTriggerEvent {
            time_sec,
            state: MoanState::from_u8(st_b),
            set_squishes: match sq_b {
                0 => Some(false),
                1 => Some(true),
                _ => None,
            },
        });
    }

    Ok(VamaClip {
        name,
        segment,
        actor_name,
        duration_sec,
        fps: if fps.is_finite() && fps > 0.1 { fps } else { BAKE_FPS },
        looped,
        ctrl_mask: ctrl_mask & ((1u32 << NUM_VAM_CTRLS) - 1),
        has_fingers,
        has_face,
        anchor_hip_r: [ahx, ahy, ahz],
        anchor_yaw_rad,
        min_foot_z,
        frames,
        partner,
        audio_events,
        moan_events,
    })
}

impl VamaArchive {
    /// Serializes this archive into a compact binary `.vama` payload.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(64 * 1024);
        buf.extend_from_slice(&VAMA_MAGIC);
        buf.extend_from_slice(&VAMA_VERSION.to_le_bytes());
        buf.extend_from_slice(&self.source_size.to_le_bytes());
        buf.extend_from_slice(&self.source_mtime.to_le_bytes());
        push_str(&mut buf, &self.scene_title);
        buf.extend_from_slice(&(self.clips.len() as u32).to_le_bytes());

        for c in &self.clips {
            write_clip_v3(&mut buf, c, true);
        }

        // VAMA v7 trailer: scene URLAudioClipManager + full author-intended VAMMoan config
        let u_len = self.url_audio_clips.len().min(256) as u16;
        buf.extend_from_slice(&u_len.to_le_bytes());
        for uc in self.url_audio_clips.iter().take(u_len as usize) {
            push_str(&mut buf, &uc.display_name);
            push_str(&mut buf, &uc.url);
        }
        buf.push(if self.vammoan.present { 1 } else { 0 });
        buf.push(self.vammoan.version);
        push_str(&mut buf, &self.vammoan.voice);
        buf.extend_from_slice(&self.vammoan.pitch.to_le_bytes());
        buf.extend_from_slice(&self.vammoan.volume.to_le_bytes());
        buf.push(if self.vammoan.squishes_enabled { 1 } else { 0 });
        buf.push(if self.vammoan.slaps_enabled { 1 } else { 0 });
        buf.extend_from_slice(&self.vammoan.slap_volume.to_le_bytes());
        buf.push(if self.vammoan.blowjob_enabled { 1 } else { 0 });
        buf.push(if self.vammoan.breathing_enabled { 1 } else { 0 });
        buf.push(self.vammoan.max_intensity);
        buf
    }

    /// Parses a binary `.vama` file with strict bounds checking.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(data);
        let magic = r.take(4).ok_or_else(|| String::from("truncated VAMA header"))?;
        if magic != VAMA_MAGIC {
            return Err(String::from("bad VAMA magic"));
        }
        let ver = r.u32().ok_or_else(|| String::from("truncated VAMA version"))?;
        if ver != VAMA_VERSION {
            return Err(format!("unsupported VAMA version {ver}"));
        }
        let source_size = r.u64().ok_or_else(|| String::from("truncated source_size"))?;
        let source_mtime = r.u64().ok_or_else(|| String::from("truncated source_mtime"))?;
        let scene_title = r.string().ok_or_else(|| String::from("truncated scene_title"))?;
        let clip_count = r.u32().ok_or_else(|| String::from("truncated clip_count"))? as usize;
        if clip_count > 512 {
            return Err(format!("excessive clip count {clip_count}"));
        }
        let mut clips = Vec::with_capacity(clip_count);
        for _ in 0..clip_count {
            clips.push(read_clip_v3(&mut r, true)?);
        }

        let u_len = r.u16().ok_or_else(|| String::from("truncated url_audio len"))? as usize;
        if u_len > 256 {
            return Err(format!("excessive url_audio_clips {u_len}"));
        }
        let mut url_audio_clips = Vec::with_capacity(u_len);
        for _ in 0..u_len {
            let display_name = r.string().ok_or_else(|| String::from("truncated url displayName"))?;
            let url = r.string().ok_or_else(|| String::from("truncated url"))?;
            url_audio_clips.push(UrlAudioClip { display_name, url });
        }
        let vm_present = r.u8().ok_or_else(|| String::from("truncated vammoan present"))? != 0;
        let vm_version = r.u8().ok_or_else(|| String::from("truncated vammoan version"))?.min(2);
        let vm_voice = r.string().ok_or_else(|| String::from("truncated vammoan voice"))?;
        let vm_pitch = r.f32().ok_or_else(|| String::from("truncated vammoan pitch"))?;
        let vm_vol = r.f32().ok_or_else(|| String::from("truncated vammoan volume"))?;
        let vm_squishes = r.u8().ok_or_else(|| String::from("truncated vammoan squishes"))? != 0;
        let vm_slaps = r.u8().ok_or_else(|| String::from("truncated vammoan slaps"))? != 0;
        let vm_slap_vol = r.f32().ok_or_else(|| String::from("truncated vammoan slap_vol"))?;
        let vm_bj = r.u8().ok_or_else(|| String::from("truncated vammoan bj"))? != 0;
        let vm_br = r.u8().ok_or_else(|| String::from("truncated vammoan br"))? != 0;
        let vm_max_int = r.u8().ok_or_else(|| String::from("truncated vammoan max_int"))?.min(4);
        let vammoan = VamMoanConfig {
            present: vm_present,
            version: vm_version,
            voice: vm_voice,
            pitch: if vm_pitch.is_finite() && vm_pitch > 0.2 { vm_pitch } else { 1.0 },
            volume: if vm_vol.is_finite() { vm_vol.clamp(0.0, 1.5) } else { 1.0 },
            squishes_enabled: vm_squishes,
            slaps_enabled: vm_slaps,
            slap_volume: if vm_slap_vol.is_finite() { vm_slap_vol.clamp(0.0, 1.0) } else { 0.60 },
            blowjob_enabled: vm_bj,
            breathing_enabled: vm_br,
            max_intensity: vm_max_int,
        };
        Ok(Self {
            scene_title,
            source_size,
            source_mtime,
            clips,
            url_audio_clips,
            vammoan,
        })
    }

    /// Reads only the lightweight header + clip metadata of a `.vama` file without decoding frames.
    pub fn matches_source_stamp(data: &[u8], expected_size: u64, expected_mtime: u64) -> bool {
        if data.len() < 24 || data[0..4] != VAMA_MAGIC {
            return false;
        }
        let ver = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        if ver != VAMA_VERSION {
            return false;
        }
        let sz = u64::from_le_bytes([
            data[8], data[9], data[10], data[11], data[12], data[13], data[14], data[15],
        ]);
        let mt = u64::from_le_bytes([
            data[16], data[17], data[18], data[19], data[20], data[21], data[22], data[23],
        ]);
        sz == expected_size && (expected_mtime == 0 || mt == expected_mtime)
    }
}

// =================================================================================================
// 2. AcidBubbles.Timeline Curve Representation & Monotonic Hermite Evaluation
// =================================================================================================

#[derive(Clone, Copy, Debug)]
pub struct CurveKey {
    pub t: f32,
    pub v: f32,
    /// `AcidBubbles.Timeline` `CurveTypeValues`:
    /// `1/9` = Flat, `2/10` = Linear, `3/4/5/6/7/8` = Smooth cubic Hermite.
    pub c: u8,
}

#[derive(Clone, Debug, Default)]
pub struct Curve {
    pub keys: Vec<CurveKey>,
}

impl Curve {
    /// Evaluates this curve at `t` using a rolling cursor `hint` for O(1) sequential resampling.
    pub fn eval_cursor(&self, t: f32, hint: &mut usize) -> f32 {
        let n = self.keys.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 || t <= self.keys[0].t {
            return self.keys[0].v;
        }
        if t >= self.keys[n - 1].t {
            return self.keys[n - 1].v;
        }
        let mut i = (*hint).min(n - 2);
        if self.keys[i].t > t {
            i = 0;
        }
        while i + 1 < n - 1 && self.keys[i + 1].t <= t {
            i += 1;
        }
        if self.keys[i].t > t || self.keys[i + 1].t < t {
            // Fallback binary search if non-monotonic cursor.
            let mut lo = 0usize;
            let mut hi = n - 1;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if self.keys[mid].t <= t { lo = mid; } else { hi = mid; }
            }
            i = lo;
        }
        *hint = i;
        let k0 = self.keys[i];
        let k1 = self.keys[i + 1];
        let dt = k1.t - k0.t;
        if dt <= 1e-7 {
            return k0.v;
        }
        let u = ((t - k0.t) / dt).clamp(0.0, 1.0);
        // Linear curve types (`2 = Linear`, `10 = FlatLinear`) or very short mocap steps.
        if k0.c == 2 || k0.c == 10 {
            return k0.v + (k1.v - k0.v) * u;
        }
        // Flat curve types (`1 = Flat`, `9 = FlatLong`): zero end tangents.
        if k0.c == 1 || k0.c == 9 {
            let u2 = u * u;
            let u3 = u2 * u;
            let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
            let h01 = -2.0 * u3 + 3.0 * u2;
            return h00 * k0.v + h01 * k1.v;
        }
        // SmoothLocal / SmoothGlobal (`3, 4, 5, 6, 7`): monotonic Fritsch-Carlson cubic Hermite
        // (C1 smooth with zero overshoot between adaptive mocap samples).
        let sec = (k1.v - k0.v) / dt;
        let m0 = self.tangent_at(i, sec);
        let m1 = self.tangent_at(i + 1, sec);
        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        h00 * k0.v + h10 * dt * m0 + h01 * k1.v + h11 * dt * m1
    }

    #[inline]
    fn tangent_at(&self, idx: usize, sec_cur: f32) -> f32 {
        let n = self.keys.len();
        if idx == 0 || idx + 1 >= n {
            return 0.0;
        }
        let kp = self.keys[idx - 1];
        let kc = self.keys[idx];
        let kn = self.keys[idx + 1];
        let dt0 = kc.t - kp.t;
        let dt1 = kn.t - kc.t;
        if dt0 <= 1e-7 || dt1 <= 1e-7 {
            return 0.0;
        }
        let s0 = (kc.v - kp.v) / dt0;
        let s1 = (kn.v - kc.v) / dt1;
        if s0 * s1 <= 0.0 {
            return 0.0;
        }
        let m = 0.5 * (s0 + s1);
        // Fritsch-Carlson overshoot guard.
        let lim = 2.5 * abs_f32(sec_cur);
        if abs_f32(m) > lim {
            if m >= 0.0 { lim } else { -lim }
        } else {
            m
        }
    }
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn hex_u8(b: &[u8]) -> Option<u8> {
    if b.len() < 2 {
        return None;
    }
    Some((hex_nibble(b[0])? << 4) | hex_nibble(b[1])?)
}

#[inline]
fn hex_f32_le(b: &[u8]) -> Option<f32> {
    if b.len() < 8 {
        return None;
    }
    let b0 = hex_u8(&b[0..2])?;
    let b1 = hex_u8(&b[2..4])?;
    let b2 = hex_u8(&b[4..6])?;
    let b3 = hex_u8(&b[6..8])?;
    let v = f32::from_le_bytes([b0, b1, b2, b3]);
    v.is_finite().then_some(v)
}

/// Decodes one `AcidBubbles.Timeline` `SerializeMode=2` hex keyframe string.
pub fn decode_hex_keyframe(s: &[u8], last_v: f32, last_c: u8) -> Option<CurveKey> {
    if s.len() < 9 {
        return None;
    }
    let prefix = s[0];
    let t = hex_f32_le(&s[1..9])?;
    match prefix {
        b'A' => Some(CurveKey { t, v: last_v, c: last_c }),
        b'B' if s.len() >= 17 => {
            let v = hex_f32_le(&s[9..17])?;
            Some(CurveKey { t, v, c: last_c })
        }
        b'C' if s.len() >= 11 => {
            let c = hex_u8(&s[9..11])?;
            Some(CurveKey { t, v: last_v, c })
        }
        b'D' if s.len() >= 19 => {
            let v = hex_f32_le(&s[9..17])?;
            let c = hex_u8(&s[17..19])?;
            Some(CurveKey { t, v, c })
        }
        _ => None,
    }
}

// =================================================================================================
// 3. Finger & Face Parameter Mapping Tables
// =================================================================================================

/// Maps a VaM `LeftHandFingerControl` / `RightHandFingerControl` parameter name into
/// `0..NUM_FINGER_PARAMS`.
pub fn map_finger_param(storable: &str, name: &str) -> Option<usize> {
    let hand = if storable.eq_ignore_ascii_case("LeftHandFingerControl") {
        0usize
    } else if storable.eq_ignore_ascii_case("RightHandFingerControl") {
        1usize
    } else {
        return None;
    };
    let lower = name.to_ascii_lowercase();
    let (finger, rest) = if let Some(r) = lower.strip_prefix("thumb") {
        (0usize, r)
    } else if let Some(r) = lower.strip_prefix("index") {
        (1usize, r)
    } else if let Some(r) = lower.strip_prefix("middle") {
        (2usize, r)
    } else if let Some(r) = lower.strip_prefix("ring") {
        (3usize, r)
    } else if let Some(r) = lower.strip_prefix("pinky") {
        (4usize, r)
    } else {
        return None;
    };
    match rest {
        "proximalbend" => Some(hand * 15 + finger * 3 + 0),
        "middlebend" => Some(hand * 15 + finger * 3 + 1),
        "distalbend" => Some(hand * 15 + finger * 3 + 2),
        "proximalspread" => Some(30 + hand * 5 + finger),
        _ => None,
    }
}

/// Maps a VaM `geometry` facial morph name (CuddleMocap `CMC-*` OR standard DAZ G2F morphs)
/// to `(channel_index, scale_sign)` contributions.
pub fn map_face_morph(name: &str) -> Option<(usize, f32)> {
    let l = name.to_ascii_lowercase();
    // Exact CuddleMocap CMC-* morphs (verified in 012 Cyber Striptease & 049 Confident Part 3)
    match l.as_str() {
        "cmc-c-eyesclosedl" => return Some((FACE_LID_L, 1.0)),
        "cmc-c-eyesclosedr" => return Some((FACE_LID_R, 1.0)),
        "cmc-c-eyesclosedboth" => return Some((FACE_LID_L, 0.5)), // also mirrored in baker
        "cmc-c-mopenwide" => return Some((FACE_JAW_OPEN, 1.0)),
        "cmc-c-mopen" => return Some((FACE_JAW_OPEN, -0.8)), // negative range [-0.45..0] opens mouth
        "cmc-c-mouthsideleft" => return Some((FACE_JAW_SIDE, 0.6)),
        "cmc-c-mouthsideright" => return Some((FACE_JAW_SIDE, -0.6)),
        "cmc-f-br-u2-l" | "cmc-f-br-u1-l" => return Some((FACE_BROW_L, 1.0)),
        "cmc-f-br-u2-r" | "cmc-f-br-u1-r" => return Some((FACE_BROW_R, 1.0)),
        "cmc-f-br-d1-l" | "cmc-f-br-d2-l" => return Some((FACE_BROW_L, -1.0)),
        "cmc-f-br-d1-r" | "cmc-f-br-d2-r" => return Some((FACE_BROW_R, -1.0)),
        "cmc-f-ch-sq1" => return Some((FACE_CHEEK_L, 1.0)),
        "cmc-f-e-sq2" | "cmc-f-e-sq1" => return Some((FACE_SQUINT_L, 1.0)),
        "cmc-c-lipb-in" => return Some((FACE_PUCKER, 0.8)),
        "cmc-c-lipbdl" | "cmc-c-lipbdr" => return Some((FACE_LIP_DOWN, -1.0)),
        "cmc-c-liptd" => return Some((FACE_LIP_UP, -1.0)),
        "cmc-c-mouthnarl" | "cmc-c-mouthnarr" => return Some((FACE_FUNNEL, 0.8)),
        _ => {}
    }
    // Generic DAZ Genesis 2 Female / VaM morph names
    if l.contains("eyes closed") || l.contains("eyesclosed") || l.contains("blink") {
        if l.contains("right") || l.ends_with(" r") || l.ends_with("_r") {
            return Some((FACE_LID_R, 1.0));
        }
        return Some((FACE_LID_L, 1.0));
    }
    if l.contains("mouth open") || l.contains("mouthopen") || l.contains("jaw open") {
        return Some((FACE_JAW_OPEN, 1.0));
    }
    if l.contains("smile") {
        if l.contains("right") { return Some((FACE_SMILE_R, 1.0)); }
        return Some((FACE_SMILE_L, 1.0));
    }
    if l.contains("squint") {
        if l.contains("right") { return Some((FACE_SQUINT_R, 1.0)); }
        return Some((FACE_SQUINT_L, 1.0));
    }
    if l.contains("brow") && (l.contains("up") || l.contains("raise")) {
        if l.contains("right") { return Some((FACE_BROW_R, 1.0)); }
        return Some((FACE_BROW_L, 1.0));
    }
    if l.contains("brow") && (l.contains("down") || l.contains("furrow")) {
        if l.contains("right") { return Some((FACE_BROW_R, -1.0)); }
        return Some((FACE_BROW_L, -1.0));
    }
    if l.contains("pucker") || l.contains("kiss") {
        return Some((FACE_PUCKER, 1.0));
    }
    if l.contains("funnel") || l.contains("mouth o") {
        return Some((FACE_FUNNEL, 1.0));
    }
    if l.contains("cheek") {
        if l.contains("right") { return Some((FACE_CHEEK_R, 1.0)); }
        return Some((FACE_CHEEK_L, 1.0));
    }
    None
}

// =================================================================================================
// 4. Zero-DOM Single-Pass Streaming JSON Scanner for VaM Scenes & Timeline Clips
// =================================================================================================

#[derive(Clone)]
struct RawCtrlCurves {
    ctrl: VamCtrl,
    x: Curve,
    y: Curve,
    z: Curve,
    rx: Curve,
    ry: Curve,
    rz: Curve,
    rw: Curve,
}

impl RawCtrlCurves {
    fn from_static(ctrl: VamCtrl, pos_u: [f32; 3], rot_u: Quat) -> Self {
        let one = |v: f32| Curve { keys: vec![CurveKey { t: 0.0, v, c: 2 }] };
        let q = rot_u.normalized();
        Self {
            ctrl,
            x: one(pos_u[0]),
            y: one(pos_u[1]),
            z: one(pos_u[2]),
            rx: one(q.x),
            ry: one(q.y),
            rz: one(q.z),
            rw: one(q.w),
        }
    }
}

struct RawFaceCurve {
    channel: usize,
    scale: f32,
    mirror_pair: Option<usize>,
    curve: Curve,
}

struct RawClip {
    owner_atom: String,
    name: String,
    segment: String,
    layer: String,
    duration_sec: f32,
    looped: bool,
    ctrls: Vec<RawCtrlCurves>,
    /// Cross-atom controller tracks inside this Timeline targeting ANOTHER `Person` atom
    /// (e.g. `Girl`'s Timeline driving `TheDUDE`'s `lKneeControl` / `rKneeControl`!).
    cross_ctrls: Vec<(String, RawCtrlCurves)>,
    fingers: Vec<(usize, Curve)>,
    faces: Vec<RawFaceCurve>,
    audio_events: Vec<AudioTriggerEvent>,
    moan_events: Vec<MoanTriggerEvent>,
}

/// Extracted `Person` atom metadata & static initial pose from a VaM scene JSON.
#[derive(Clone)]
struct RawPersonAtom {
    atom_id: String,
    /// Top-level Unity Atom Root transform (`atom["position"]`, `atom["rotation"]`).
    /// `VamTimeline`'s animated `Controller = "control"` track is stored in LOCAL space relative
    /// to this Atom Root transform, whereas `storable["control"]` / `containerPosition` is in
    /// WORLD space!
    atom_pos_u: [f32; 3],
    atom_rot_u: Quat,
    /// World-space static `control` transform (`storable["control"]` / `containerPosition`).
    control_pos_u: [f32; 3],
    control_rot_u: Quat,
    has_control: bool,
    static_ctrls: [Option<([f32; 3], Quat)>; NUM_VAM_CTRLS],
    static_ctrl_count: usize,
}

impl RawPersonAtom {
    fn new(atom_id: String) -> Self {
        Self {
            atom_id,
            atom_pos_u: [0.0; 3],
            atom_rot_u: Quat::IDENTITY,
            control_pos_u: [0.0; 3],
            control_rot_u: Quat::IDENTITY,
            has_control: false,
            static_ctrls: [None; NUM_VAM_CTRLS],
            static_ctrl_count: 0,
        }
    }
}

struct JsonScanner<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonScanner<'a> {
    fn new(mut bytes: &'a [u8]) -> Self {
        if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            bytes = &bytes[3..];
        }
        Self { b: bytes, i: 0 }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.i < self.b.len() {
            match self.b[self.i] {
                b' ' | b'\t' | b'\r' | b'\n' => self.i += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }

    #[inline]
    fn eat(&mut self, ch: u8) -> bool {
        self.skip_ws();
        if self.b.get(self.i) == Some(&ch) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    /// Reads a JSON string into a fast unescaped slice when possible (zero allocation for hex keys).
    fn read_str_raw(&mut self) -> Option<&'a [u8]> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return None;
        }
        self.i += 1;
        let start = self.i;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                let slice = &self.b[start..self.i];
                self.i += 1;
                return Some(slice);
            }
            if c == b'\\' {
                self.i += 2;
            } else {
                self.i += 1;
            }
        }
        None
    }

    fn read_string(&mut self) -> Option<String> {
        let raw = self.read_str_raw()?;
        if !raw.contains(&b'\\') {
            return Some(String::from_utf8_lossy(raw).into_owned());
        }
        let mut out = Vec::with_capacity(raw.len());
        let mut k = 0;
        while k < raw.len() {
            if raw[k] == b'\\' && k + 1 < raw.len() {
                match raw[k + 1] {
                    b'"' => { out.push(b'"'); k += 2; }
                    b'\\' => { out.push(b'\\'); k += 2; }
                    b'/' => { out.push(b'/'); k += 2; }
                    b'n' => { out.push(b'\n'); k += 2; }
                    b'r' => { out.push(b'\r'); k += 2; }
                    b't' => { out.push(b'\t'); k += 2; }
                    b'u' if k + 6 <= raw.len() => {
                        let mut cp = 0u32;
                        for j in 0..4 {
                            cp = (cp << 4) | (hex_nibble(raw[k + 2 + j]).unwrap_or(0) as u32);
                        }
                        if let Some(ch) = char::from_u32(cp) {
                            let mut tmp = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                        }
                        k += 6;
                    }
                    other => { out.push(other); k += 2; }
                }
            } else {
                out.push(raw[k]);
                k += 1;
            }
        }
        Some(String::from_utf8_lossy(&out).into_owned())
    }

    /// Reads either a JSON string or bare JSON number/bool into a String (VaM stores numbers as strings!).
    fn read_scalar_str(&mut self) -> Option<String> {
        match self.peek()? {
            b'"' => self.read_string(),
            _ => {
                let start = self.i;
                while self.i < self.b.len() {
                    match self.b[self.i] {
                        b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n' => break,
                        _ => self.i += 1,
                    }
                }
                Some(String::from_utf8_lossy(&self.b[start..self.i]).into_owned())
            }
        }
    }

    fn read_scalar_f32(&mut self) -> Option<f32> {
        let s = self.read_scalar_str()?;
        s.trim().parse::<f32>().ok().filter(|v| v.is_finite())
    }

    fn read_scalar_bool(&mut self) -> Option<bool> {
        let s = self.read_scalar_str()?;
        let t = s.trim();
        Some(t == "1" || t.eq_ignore_ascii_case("true"))
    }

    /// Skips any JSON value in O(bytes) with zero heap allocations.
    fn skip_value(&mut self) -> bool {
        self.skip_ws();
        let Some(&first) = self.b.get(self.i) else {
            return false;
        };
        match first {
            b'"' => self.read_str_raw().is_some(),
            b'{' | b'[' => {
                let mut depth = 0usize;
                let mut in_str = false;
                while self.i < self.b.len() {
                    let c = self.b[self.i];
                    self.i += 1;
                    if in_str {
                        if c == b'\\' {
                            if self.i < self.b.len() {
                                self.i += 1;
                            }
                        } else if c == b'"' {
                            in_str = false;
                        }
                    } else {
                        match c {
                            b'"' => in_str = true,
                            b'{' | b'[' => depth += 1,
                            b'}' | b']' => {
                                depth = depth.saturating_sub(1);
                                if depth == 0 {
                                    return true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                false
            }
            _ => {
                while self.i < self.b.len() {
                    match self.b[self.i] {
                        b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n' => break,
                        _ => self.i += 1,
                    }
                }
                true
            }
        }
    }

    /// Parses one `AcidBubbles.Timeline` curve array (`SerializeMode=2` hex OR `SerializeMode=0/1` dict).
    fn parse_curve(&mut self) -> Curve {
        let mut curve = Curve::default();
        if !self.eat(b'[') {
            let _ = self.skip_value();
            return curve;
        }
        let mut last_v = 0.0f32;
        let mut last_c = 3u8;
        loop {
            match self.peek() {
                Some(b']') => {
                    self.i += 1;
                    break;
                }
                Some(b'"') => {
                    if let Some(raw) = self.read_str_raw() {
                        if let Some(k) = decode_hex_keyframe(raw, last_v, last_c) {
                            last_v = k.v;
                            last_c = k.c;
                            curve.keys.push(k);
                        }
                    }
                }
                Some(b'{') => {
                    self.i += 1;
                    let mut kt = None;
                    let mut kv = None;
                    let mut kc = last_c;
                    loop {
                        match self.peek() {
                            Some(b'}') => { self.i += 1; break; }
                            Some(b'"') => {
                                let kname = self.read_str_raw().unwrap_or(&[]);
                                if !self.eat(b':') { break; }
                                match kname {
                                    b"t" => kt = self.read_scalar_f32(),
                                    b"v" => kv = self.read_scalar_f32(),
                                    b"c" => {
                                        if let Some(s) = self.read_scalar_str() {
                                            if let Ok(n) = s.trim().parse::<u8>() {
                                                kc = n;
                                            }
                                        }
                                    }
                                    _ => { let _ = self.skip_value(); }
                                }
                                let _ = self.eat(b',');
                            }
                            _ => break,
                        }
                    }
                    if let (Some(t), Some(v)) = (kt, kv) {
                        last_v = v;
                        last_c = kc;
                        curve.keys.push(CurveKey { t, v, c: kc });
                    }
                }
                None => break,
                _ => {
                    if !self.skip_value() {
                        break;
                    }
                }
            }
            let _ = self.eat(b',');
        }
        curve
    }

    /// Parses a VaM `{"x": "...", "y": "...", "z": "..."}` 3-vector object.
    fn read_vec3_obj(&mut self) -> Option<[f32; 3]> {
        if !self.eat(b'{') {
            let _ = self.skip_value();
            return None;
        }
        let mut x = 0.0f32;
        let mut y = 0.0f32;
        let mut z = 0.0f32;
        let mut any = false;
        loop {
            match self.peek() {
                Some(b'}') => { self.i += 1; break; }
                Some(b'"') => {
                    let key = self.read_str_raw().unwrap_or(&[]);
                    if !self.eat(b':') { break; }
                    match key {
                        b"x" | b"X" => if let Some(v) = self.read_scalar_f32() { x = v; any = true; },
                        b"y" | b"Y" => if let Some(v) = self.read_scalar_f32() { y = v; any = true; },
                        b"z" | b"Z" => if let Some(v) = self.read_scalar_f32() { z = v; any = true; },
                        _ => { let _ = self.skip_value(); }
                    }
                    let _ = self.eat(b',');
                }
                _ => break,
            }
        }
        (any && x.is_finite() && y.is_finite() && z.is_finite()).then_some([x, y, z])
    }

    fn parse_controller_obj(&mut self, person_id: &str) -> Option<(Option<String>, RawCtrlCurves)> {
        if !self.eat(b'{') {
            let _ = self.skip_value();
            return None;
        }
        let mut ctrl_name: Option<String> = None;
        let mut target_atom: Option<String> = None;
        let mut x = Curve::default();
        let mut y = Curve::default();
        let mut z = Curve::default();
        let mut rx = Curve::default();
        let mut ry = Curve::default();
        let mut rz = Curve::default();
        let mut rw = Curve::default();

        loop {
            match self.peek() {
                Some(b'}') => { self.i += 1; break; }
                Some(b'"') => {
                    let key = self.read_str_raw().unwrap_or(&[]);
                    if !self.eat(b':') { break; }
                    match key {
                        b"Controller" => ctrl_name = self.read_string(),
                        b"Atom" => target_atom = self.read_string(),
                        b"X" => x = self.parse_curve(),
                        b"Y" => y = self.parse_curve(),
                        b"Z" => z = self.parse_curve(),
                        b"RotX" => rx = self.parse_curve(),
                        b"RotY" => ry = self.parse_curve(),
                        b"RotZ" => rz = self.parse_curve(),
                        b"RotW" => rw = self.parse_curve(),
                        _ => { let _ = self.skip_value(); }
                    }
                    let _ = self.eat(b',');
                }
                _ => break,
            }
        }
        let ctrl = VamCtrl::from_name(ctrl_name.as_deref()?)?;
        if x.keys.is_empty() && rx.keys.is_empty() {
            return None;
        }
        let foreign = target_atom.and_then(|a| {
            if a.is_empty() || a.eq_ignore_ascii_case(person_id) {
                None
            } else {
                Some(a)
            }
        });
        Some((foreign, RawCtrlCurves { ctrl, x, y, z, rx, ry, rz, rw }))
    }

    fn parse_float_param_obj(
        &mut self,
        person_id: &str,
        fingers: &mut Vec<(usize, Curve)>,
        faces: &mut Vec<RawFaceCurve>,
    ) {
        if !self.eat(b'{') {
            let _ = self.skip_value();
            return;
        }
        let mut target_atom: Option<String> = None;
        let mut storable = String::new();
        let mut name = String::new();
        let mut val_curve: Option<Curve> = None;

        loop {
            match self.peek() {
                Some(b'}') => { self.i += 1; break; }
                Some(b'"') => {
                    let key = self.read_str_raw().unwrap_or(&[]);
                    if !self.eat(b':') { break; }
                    match key {
                        b"Atom" => target_atom = self.read_string(),
                        b"Storable" => storable = self.read_string().unwrap_or_default(),
                        b"Name" => name = self.read_string().unwrap_or_default(),
                        b"Value" => {
                            // Only decode Value if Storable is a finger or geometry morph (or unknown yet).
                            let want = storable.is_empty()
                                || storable.eq_ignore_ascii_case("LeftHandFingerControl")
                                || storable.eq_ignore_ascii_case("RightHandFingerControl")
                                || storable.eq_ignore_ascii_case("geometry");
                            if want {
                                val_curve = Some(self.parse_curve());
                            } else {
                                let _ = self.skip_value();
                            }
                        }
                        _ => { let _ = self.skip_value(); }
                    }
                    let _ = self.eat(b',');
                }
                _ => break,
            }
        }

        if let Some(atom) = target_atom.as_deref() {
            if !atom.is_empty() && !atom.eq_ignore_ascii_case(person_id) {
                return;
            }
        }
        let Some(curve) = val_curve else { return; };
        if curve.keys.is_empty() {
            return;
        }
        if let Some(fi) = map_finger_param(&storable, &name) {
            fingers.push((fi, curve));
        } else if storable.eq_ignore_ascii_case("geometry") {
            if let Some((ch, scale)) = map_face_morph(&name) {
                let l = name.to_ascii_lowercase();
                let mirror_pair = match ch {
                    FACE_LID_L if l.contains("both") || (!l.ends_with('l') && !l.contains("left")) => Some(FACE_LID_R),
                    FACE_CHEEK_L if !l.ends_with('l') && !l.contains("left") => Some(FACE_CHEEK_R),
                    FACE_SQUINT_L if !l.ends_with('l') && !l.contains("left") => Some(FACE_SQUINT_R),
                    FACE_SMILE_L if !l.ends_with('l') && !l.contains("left") => Some(FACE_SMILE_R),
                    _ => None,
                };
                faces.push(RawFaceCurve { channel: ch, scale, mirror_pair, curve });
            }
        }
    }

    fn parse_clip_obj(&mut self, person_id: &str) -> Option<RawClip> {
        if !self.eat(b'{') {
            let _ = self.skip_value();
            return None;
        }
        let mut clip = RawClip {
            owner_atom: person_id.to_string(),
            name: String::new(),
            segment: String::new(),
            layer: String::from("Main"),
            duration_sec: 0.0,
            looped: false,
            ctrls: Vec::new(),
            cross_ctrls: Vec::new(),
            fingers: Vec::new(),
            faces: Vec::new(),
            audio_events: Vec::new(),
            moan_events: Vec::new(),
        };

        loop {
            match self.peek() {
                Some(b'}') => { self.i += 1; break; }
                Some(b'"') => {
                    let key = self.read_str_raw().unwrap_or(&[]);
                    if !self.eat(b':') { break; }
                    match key {
                        b"AnimationName" => clip.name = self.read_string().unwrap_or_default(),
                        b"AnimationSegment" => clip.segment = self.read_string().unwrap_or_default(),
                        b"AnimationLayer" => clip.layer = self.read_string().unwrap_or_default(),
                        b"AnimationLength" => clip.duration_sec = self.read_scalar_f32().unwrap_or(0.0),
                        b"Loop" => clip.looped = self.read_scalar_bool().unwrap_or(false),
                        b"Controllers" => {
                            if self.eat(b'[') {
                                loop {
                                    match self.peek() {
                                        Some(b']') => { self.i += 1; break; }
                                        Some(b'{') => {
                                            if let Some((foreign, c)) = self.parse_controller_obj(person_id) {
                                                if let Some(target_atom) = foreign {
                                                    if !clip.cross_ctrls.iter().any(|(a, x)| a.eq_ignore_ascii_case(&target_atom) && x.ctrl == c.ctrl) {
                                                        clip.cross_ctrls.push((target_atom, c));
                                                    }
                                                } else if !clip.ctrls.iter().any(|x| x.ctrl == c.ctrl) {
                                                    clip.ctrls.push(c);
                                                }
                                            }
                                        }
                                        None => break,
                                        _ => { if !self.skip_value() { break; } }
                                    }
                                    let _ = self.eat(b',');
                                }
                            } else {
                                let _ = self.skip_value();
                            }
                        }
                        b"FloatParams" => {
                            if self.eat(b'[') {
                                loop {
                                    match self.peek() {
                                        Some(b']') => { self.i += 1; break; }
                                        Some(b'{') => {
                                            self.parse_float_param_obj(person_id, &mut clip.fingers, &mut clip.faces);
                                        }
                                        None => break,
                                        _ => { if !self.skip_value() { break; } }
                                    }
                                    let _ = self.eat(b',');
                                }
                            } else {
                                let _ = self.skip_value();
                            }
                        }
                        b"Triggers" => {
                            self.parse_timeline_triggers_array(&mut clip.audio_events, &mut clip.moan_events);
                        }
                        _ => { let _ = self.skip_value(); }
                    }
                    let _ = self.eat(b',');
                }
                _ => break,
            }
        }
        Some(clip)
    }

    fn parse_clips_array(&mut self, person_id: &str, out: &mut Vec<RawClip>) {
        if !self.eat(b'[') {
            let _ = self.skip_value();
            return;
        }
        loop {
            match self.peek() {
                Some(b']') => { self.i += 1; break; }
                Some(b'{') => {
                    if let Some(cl) = self.parse_clip_obj(person_id) {
                        out.push(cl);
                    }
                }
                None => break,
                _ => { if !self.skip_value() { break; } }
            }
            let _ = self.eat(b',');
        }
    }

    fn parse_animation_obj(&mut self, person_id: &str, out: &mut Vec<RawClip>) {
        if !self.eat(b'{') {
            let _ = self.skip_value();
            return;
        }
        loop {
            match self.peek() {
                Some(b'}') => { self.i += 1; break; }
                Some(b'"') => {
                    let key = self.read_str_raw().unwrap_or(&[]);
                    if !self.eat(b':') { break; }
                    match key {
                        b"Clips" => self.parse_clips_array(person_id, out),
                        _ => { let _ = self.skip_value(); }
                    }
                    let _ = self.eat(b',');
                }
                _ => break,
            }
        }
    }

    fn parse_trigger_action_obj(
        &mut self,
        start_t: f32,
        end_t: f32,
        audio_out: &mut Vec<AudioTriggerEvent>,
        moan_out: &mut Vec<MoanTriggerEvent>,
    ) {
        if !self.eat(b'{') {
            let _ = self.skip_value();
            return;
        }
        let mut receiver_atom = String::new();
        let mut receiver = String::new();
        let mut target_name = String::new();
        let mut audio_clip = String::new();
        let mut bool_val: Option<bool> = None;
        let mut float_val: Option<f32> = None;

        loop {
            match self.peek() {
                Some(b'}') => { self.i += 1; break; }
                Some(b'"') => {
                    let key = self.read_str_raw().unwrap_or(&[]);
                    if !self.eat(b':') { break; }
                    match key {
                        b"receiverAtom" => receiver_atom = self.read_string().unwrap_or_default(),
                        b"receiver" => receiver = self.read_string().unwrap_or_default(),
                        b"receiverTargetName" => target_name = self.read_string().unwrap_or_default(),
                        b"audioClip" => audio_clip = self.read_string().unwrap_or_default(),
                        b"boolValue" => bool_val = self.read_scalar_bool(),
                        b"floatValue" | b"endValue" => float_val = self.read_scalar_f32(),
                        _ => { let _ = self.skip_value(); }
                    }
                    let _ = self.eat(b',');
                }
                _ => break,
            }
        }

        let r_lo = receiver.to_ascii_lowercase();
        let t_lo = target_name.to_ascii_lowercase();

        // 1. AudioSource triggers (`PlayNow`, `PlayNowLoop`, `PlayIfClear`, `Stop`, `Clear`)
        if r_lo.contains("audiosource") && audio_out.len() < 512 {
            // Skip UI button click sounds (`AudioSourceUI`).
            if !receiver_atom.to_ascii_lowercase().contains("ui") {
                if !audio_clip.is_empty()
                    && (t_lo.contains("playnowloop")
                        || t_lo.contains("playnow")
                        || t_lo.contains("playifclear"))
                {
                    let kind = if t_lo.contains("loop") {
                        AudioTriggerKind::PlayNowLoop
                    } else {
                        AudioTriggerKind::PlayNow
                    };
                    audio_out.push(AudioTriggerEvent {
                        start_sec: start_t.max(0.0),
                        end_sec: end_t.max(start_t),
                        kind,
                        receiver_atom,
                        clip_name: audio_clip,
                    });
                } else if t_lo == "stop" || t_lo == "clear" {
                    audio_out.push(AudioTriggerEvent {
                        start_sec: start_t.max(0.0),
                        end_sec: start_t.max(0.0),
                        kind: AudioTriggerKind::Stop,
                        receiver_atom,
                        clip_name: String::new(),
                    });
                }
            }
        }

        // 2. VAMMoan v1 / v2 voice intensity, orgasm, one-liner & squish/slap triggers
        if (r_lo.contains("vammoan") || r_lo.contains("vamm2")) && moan_out.len() < 1024 {
            if t_lo.contains("squish") || t_lo.contains("slap") {
                if let Some(b) = bool_val {
                    moan_out.push(MoanTriggerEvent {
                        time_sec: start_t.max(0.0),
                        state: None,
                        set_squishes: Some(b),
                    });
                }
            } else if let Some(st) = MoanState::from_vammoan_target(&target_name) {
                moan_out.push(MoanTriggerEvent {
                    time_sec: start_t.max(0.0),
                    state: Some(st),
                    set_squishes: None,
                });
            } else if (t_lo.contains("intensity") || t_lo.contains("arousal")) && float_val.is_some() {
                let fv = float_val.unwrap();
                if fv.is_finite() {
                    let st = if fv <= 0.01 {
                        MoanState::Breathing
                    } else if fv <= 1.0 {
                        // Normalized 0..1 arousal/intensity float (VAMMoan 2)
                        if fv >= 0.92 {
                            MoanState::Orgasm
                        } else if fv >= 0.78 {
                            MoanState::Intensity4
                        } else if fv >= 0.58 {
                            MoanState::Intensity3
                        } else if fv >= 0.38 {
                            MoanState::Intensity2
                        } else if fv >= 0.18 {
                            MoanState::Intensity1
                        } else {
                            MoanState::Intensity0
                        }
                    } else {
                        match (fv + 0.5) as i32 {
                            0 => MoanState::Intensity0,
                            1 => MoanState::Intensity1,
                            2 => MoanState::Intensity2,
                            3 => MoanState::Intensity3,
                            _ => MoanState::Intensity4,
                        }
                    };
                    moan_out.push(MoanTriggerEvent {
                        time_sec: start_t.max(0.0),
                        state: Some(st),
                        set_squishes: None,
                    });
                }
            }
        }
    }

    fn parse_trigger_event_obj(
        &mut self,
        audio_out: &mut Vec<AudioTriggerEvent>,
        moan_out: &mut Vec<MoanTriggerEvent>,
    ) {
        if !self.eat(b'{') {
            let _ = self.skip_value();
            return;
        }
        // `startActions` often appears BEFORE `startTime`/`endTime` in VaM JSON, so record action
        // slices and patch timestamps after finishing the trigger object!
        let a_start = audio_out.len();
        let m_start = moan_out.len();
        let mut start_t = 0.0f32;
        let mut end_t = 0.0f32;

        loop {
            match self.peek() {
                Some(b'}') => { self.i += 1; break; }
                Some(b'"') => {
                    let key = self.read_str_raw().unwrap_or(&[]);
                    if !self.eat(b':') { break; }
                    match key {
                        b"startTime" | b"StartTime" => {
                            start_t = self.read_scalar_f32().unwrap_or(0.0);
                        }
                        b"endTime" | b"EndTime" => {
                            end_t = self.read_scalar_f32().unwrap_or(0.0);
                        }
                        b"startActions" | b"StartActions" => {
                            if self.eat(b'[') {
                                loop {
                                    match self.peek() {
                                        Some(b']') => { self.i += 1; break; }
                                        Some(b'{') => self.parse_trigger_action_obj(
                                            start_t, end_t, audio_out, moan_out,
                                        ),
                                        None => break,
                                        _ => { if !self.skip_value() { break; } }
                                    }
                                    let _ = self.eat(b',');
                                }
                            } else {
                                let _ = self.skip_value();
                            }
                        }
                        _ => { let _ = self.skip_value(); }
                    }
                    let _ = self.eat(b',');
                }
                _ => break,
            }
        }
        let st = if start_t.is_finite() { start_t.max(0.0) } else { 0.0 };
        let et = if end_t.is_finite() && end_t > st { end_t } else { st };
        for ev in &mut audio_out[a_start..] {
            ev.start_sec = st;
            ev.end_sec = et;
        }
        for ev in &mut moan_out[m_start..] {
            ev.time_sec = st;
        }
    }

    fn parse_timeline_triggers_array(
        &mut self,
        audio_out: &mut Vec<AudioTriggerEvent>,
        moan_out: &mut Vec<MoanTriggerEvent>,
    ) {
        if !self.eat(b'[') {
            let _ = self.skip_value();
            return;
        }
        loop {
            match self.peek() {
                Some(b']') => { self.i += 1; break; }
                Some(b'{') => {
                    // Each element is a Trigger Track `{ "Name": "Audio 1", "Triggers": [ ... ] }`.
                    self.i += 1;
                    loop {
                        match self.peek() {
                            Some(b'}') => { self.i += 1; break; }
                            Some(b'"') => {
                                let key = self.read_str_raw().unwrap_or(&[]);
                                if !self.eat(b':') { break; }
                                match key {
                                    b"Triggers" => {
                                        if self.eat(b'[') {
                                            loop {
                                                match self.peek() {
                                                    Some(b']') => { self.i += 1; break; }
                                                    Some(b'{') => self.parse_trigger_event_obj(
                                                        audio_out, moan_out,
                                                    ),
                                                    None => break,
                                                    _ => { if !self.skip_value() { break; } }
                                                }
                                                let _ = self.eat(b',');
                                            }
                                        } else {
                                            let _ = self.skip_value();
                                        }
                                    }
                                    _ => { let _ = self.skip_value(); }
                                }
                                let _ = self.eat(b',');
                            }
                            _ => break,
                        }
                    }
                }
                None => break,
                _ => { if !self.skip_value() { break; } }
            }
            let _ = self.eat(b',');
        }
    }

    fn parse_url_audio_clips_array(&mut self, url_clips: &mut Vec<UrlAudioClip>) {
        if !self.eat(b'[') {
            let _ = self.skip_value();
            return;
        }
        loop {
            match self.peek() {
                Some(b']') => { self.i += 1; break; }
                Some(b'{') => {
                    self.i += 1;
                    let mut url = String::new();
                    let mut display_name = String::new();
                    loop {
                        match self.peek() {
                            Some(b'}') => { self.i += 1; break; }
                            Some(b'"') => {
                                let key = self.read_str_raw().unwrap_or(&[]);
                                if !self.eat(b':') { break; }
                                match key {
                                    b"url" => url = self.read_string().unwrap_or_default(),
                                    b"displayName" => display_name = self.read_string().unwrap_or_default(),
                                    _ => { let _ = self.skip_value(); }
                                }
                                let _ = self.eat(b',');
                            }
                            _ => break,
                        }
                    }
                    if !url.is_empty() && url_clips.len() < 256 {
                        if display_name.is_empty() {
                            display_name = url
                                .rsplit(['/', '\\', ':'])
                                .next()
                                .unwrap_or(&url)
                                .to_string();
                        }
                        if !url_clips.iter().any(|x| x.display_name.eq_ignore_ascii_case(&display_name)) {
                            url_clips.push(UrlAudioClip { display_name, url });
                        }
                    }
                }
                None => break,
                _ => { if !self.skip_value() { break; } }
            }
            let _ = self.eat(b',');
        }
    }

    fn parse_storable_obj(
        &mut self,
        person_id: &str,
        is_person: bool,
        person: &mut RawPersonAtom,
        out: &mut Vec<RawClip>,
        url_clips: &mut Vec<UrlAudioClip>,
        vammoan: &mut VamMoanConfig,
    ) {
        if !self.eat(b'{') {
            let _ = self.skip_value();
            return;
        }
        let mut is_timeline = false;
        let mut is_url_audio_mgr = false;
        let mut is_vammoan = false;
        let mut static_ctrl: Option<VamCtrl> = None;
        let mut pos_world: Option<[f32; 3]> = None;
        let mut rot_world: Option<[f32; 3]> = None;
        let mut pos_local: Option<[f32; 3]> = None;
        let mut rot_local: Option<[f32; 3]> = None;

        loop {
            match self.peek() {
                Some(b'}') => { self.i += 1; break; }
                Some(b'"') => {
                    let key = self.read_str_raw().unwrap_or(&[]);
                    if !self.eat(b':') { break; }
                    match key {
                        b"id" => {
                            if let Some(id) = self.read_string() {
                                is_timeline = is_person && id.contains("VamTimeline");
                                is_url_audio_mgr = id == "URLAudioClipManager";
                                let id_lo = id.to_ascii_lowercase();
                                is_vammoan = id_lo.contains("vammoan") || id_lo.contains("vamm2");
                                if is_vammoan {
                                    vammoan.present = true;
                                    if id_lo.contains("vammoan2") || id_lo.contains("vamm2") {
                                        vammoan.version = 2;
                                    } else if vammoan.version == 0 {
                                        vammoan.version = 1;
                                    }
                                }
                                if is_person {
                                    static_ctrl = VamCtrl::from_name(&id);
                                }
                            }
                        }
                        b"Animation" if is_timeline => self.parse_animation_obj(person_id, out),
                        b"Clips" if is_timeline => self.parse_clips_array(person_id, out),
                        b"clips" if is_url_audio_mgr => self.parse_url_audio_clips_array(url_clips),
                        b"voice" | b"Voice" | b"voiceName" | b"VoiceName" if is_vammoan => {
                            if let Some(v) = self.read_string() {
                                if !v.is_empty() {
                                    vammoan.voice = v;
                                }
                            }
                        }
                        b"Voice pitch" | b"voicePitch" | b"pitch" | b"Pitch" if is_vammoan => {
                            if let Some(p) = self.read_scalar_f32() {
                                if p.is_finite() && p > 0.4 && p < 2.0 {
                                    vammoan.pitch = p;
                                }
                            }
                        }
                        b"Voice volume" | b"voiceVolume" | b"volume" | b"Volume" | b"MasterVolume" if is_vammoan => {
                            if let Some(v) = self.read_scalar_f32() {
                                if v.is_finite() && v >= 0.0 {
                                    vammoan.volume = v.clamp(0.0, 1.5);
                                }
                            }
                        }
                        b"Enable squishes sounds" | b"enableSquishes" | b"squishes" if is_vammoan => {
                            if let Some(b) = self.read_scalar_bool() {
                                vammoan.squishes_enabled = b;
                            }
                        }
                        b"Enable pelvic slap" | b"enableSlap" | b"pelvicSlap" if is_vammoan => {
                            if let Some(b) = self.read_scalar_bool() {
                                vammoan.slaps_enabled = b;
                            }
                        }
                        b"Slap sound volume" | b"slapVolume" if is_vammoan => {
                            if let Some(v) = self.read_scalar_f32() {
                                if v.is_finite() {
                                    vammoan.slap_volume = v.clamp(0.0, 1.0);
                                }
                            }
                        }
                        b"Enable blowjob sounds" | b"enableBlowjob" if is_vammoan => {
                            if let Some(b) = self.read_scalar_bool() {
                                vammoan.blowjob_enabled = b;
                            }
                        }
                        b"Enable breathing" | b"Enable breathing sounds" | b"enableBreathing" if is_vammoan => {
                            if let Some(b) = self.read_scalar_bool() {
                                vammoan.breathing_enabled = b;
                            }
                        }
                        b"Sound max intensity" | b"maxIntensity" if is_vammoan => {
                            if let Some(v) = self.read_scalar_f32() {
                                if v.is_finite() && v >= 0.0 {
                                    vammoan.max_intensity = if v <= 1.0 {
                                        ((v * 4.0) + 0.5) as u8
                                    } else {
                                        ((v + 0.5) as u8).min(4)
                                    };
                                }
                            }
                        }
                        b"position" if static_ctrl.is_some() => pos_world = self.read_vec3_obj(),
                        b"rotation" if static_ctrl.is_some() => rot_world = self.read_vec3_obj(),
                        b"localPosition" if static_ctrl.is_some() => pos_local = self.read_vec3_obj(),
                        b"localRotation" if static_ctrl.is_some() => rot_local = self.read_vec3_obj(),
                        _ => { let _ = self.skip_value(); }
                    }
                    let _ = self.eat(b',');
                }
                _ => break,
            }
        }

        if let Some(ctrl) = static_ctrl {
            if ctrl == VamCtrl::Control {
                if let Some(p) = pos_world.or(pos_local) {
                    person.control_pos_u = p;
                    person.has_control = true;
                }
                if let Some(r) = rot_world.or(rot_local) {
                    person.control_rot_u = unity_euler_deg_to_quat(r[0], r[1], r[2]);
                    person.has_control = true;
                }
            } else if let Some(p) = pos_local.or(pos_world) {
                let q = rot_local
                    .or(rot_world)
                    .map(|r| unity_euler_deg_to_quat(r[0], r[1], r[2]))
                    .unwrap_or(Quat::IDENTITY);
                let slot = ctrl as usize;
                if person.static_ctrls[slot].is_none() {
                    person.static_ctrl_count += 1;
                }
                person.static_ctrls[slot] = Some((p, q));
            }
        }
    }

    fn parse_atom_obj(
        &mut self,
        persons: &mut Vec<RawPersonAtom>,
        out: &mut Vec<RawClip>,
        url_clips: &mut Vec<UrlAudioClip>,
        vammoan: &mut VamMoanConfig,
    ) {
        if !self.eat(b'{') {
            let _ = self.skip_value();
            return;
        }
        let mut atom_id = String::new();
        let mut is_person = false;
        let mut is_core = false;
        let mut saw_type = false;
        let mut person_acc = RawPersonAtom::new(String::new());

        loop {
            match self.peek() {
                Some(b'}') => { self.i += 1; break; }
                Some(b'"') => {
                    let key = self.read_str_raw().unwrap_or(&[]);
                    if !self.eat(b':') { break; }
                    match key {
                        b"id" => {
                            atom_id = self.read_string().unwrap_or_default();
                            is_core = atom_id == "CoreControl";
                            person_acc.atom_id = atom_id.clone();
                        }
                        b"type" => {
                            saw_type = true;
                            if let Some(t) = self.read_string() {
                                is_person = t.eq_ignore_ascii_case("Person");
                                if t.eq_ignore_ascii_case("CoreControl") {
                                    is_core = true;
                                }
                            }
                        }
                        b"position" => {
                            if let Some(p) = self.read_vec3_obj() {
                                person_acc.atom_pos_u = p;
                            }
                        }
                        b"rotation" => {
                            if let Some(r) = self.read_vec3_obj() {
                                person_acc.atom_rot_u = unity_euler_deg_to_quat(r[0], r[1], r[2]);
                            }
                        }
                        b"containerPosition" => {
                            if let Some(p) = self.read_vec3_obj() {
                                if !person_acc.has_control {
                                    person_acc.control_pos_u = p;
                                }
                            }
                        }
                        b"containerRotation" => {
                            if let Some(r) = self.read_vec3_obj() {
                                if !person_acc.has_control {
                                    person_acc.control_rot_u = unity_euler_deg_to_quat(r[0], r[1], r[2]);
                                }
                            }
                        }
                        b"storables" => {
                            if (!saw_type || is_person || is_core) && self.eat(b'[') {
                                loop {
                                    match self.peek() {
                                        Some(b']') => { self.i += 1; break; }
                                        Some(b'{') => self.parse_storable_obj(
                                            &atom_id,
                                            !saw_type || is_person,
                                            &mut person_acc,
                                            out,
                                            url_clips,
                                            vammoan,
                                        ),
                                        None => break,
                                        _ => { if !self.skip_value() { break; } }
                                    }
                                    let _ = self.eat(b',');
                                }
                            } else {
                                let _ = self.skip_value();
                            }
                        }
                        _ => { let _ = self.skip_value(); }
                    }
                    let _ = self.eat(b',');
                }
                _ => break,
            }
        }
        if is_person && !atom_id.is_empty() && persons.len() < 8 {
            person_acc.atom_id = atom_id;
            persons.push(person_acc);
        }
    }

    fn scan_root(&mut self) -> (Vec<RawPersonAtom>, Vec<RawClip>, Vec<UrlAudioClip>, VamMoanConfig) {
        let mut persons = Vec::new();
        let mut raw_clips = Vec::new();
        let mut url_clips = Vec::new();
        let mut vammoan = VamMoanConfig::default();
        if !self.eat(b'{') {
            return (persons, raw_clips, url_clips, vammoan);
        }
        loop {
            match self.peek() {
                Some(b'}') => { self.i += 1; break; }
                Some(b'"') => {
                    let key = self.read_str_raw().unwrap_or(&[]);
                    if !self.eat(b':') { break; }
                    match key {
                        b"atoms" => {
                            if self.eat(b'[') {
                                loop {
                                    match self.peek() {
                                        Some(b']') => { self.i += 1; break; }
                                        Some(b'{') => self.parse_atom_obj(
                                            &mut persons,
                                            &mut raw_clips,
                                            &mut url_clips,
                                            &mut vammoan,
                                        ),
                                        None => break,
                                        _ => { if !self.skip_value() { break; } }
                                    }
                                    let _ = self.eat(b',');
                                }
                            } else {
                                let _ = self.skip_value();
                            }
                        }
                        // Also support standalone AcidBubbles.Timeline preset / clip JSONs.
                        b"Animation" => self.parse_animation_obj("Person", &mut raw_clips),
                        b"Clips" => self.parse_clips_array("Person", &mut raw_clips),
                        _ => { let _ = self.skip_value(); }
                    }
                    let _ = self.eat(b',');
                }
                _ => break,
            }
        }
        (persons, raw_clips, url_clips, vammoan)
    }
}

/// Computes the initial facing yaw in RAGE 9 Z-up (`0` = facing `+Y`) from frame-0 controller poses.
fn compute_anchor_yaw(hip_r: Quat, lfoot_r: Option<[f32; 3]>, rfoot_r: Option<[f32; 3]>) -> f32 {
    // Prefer hipControl's forward (+Y in RAGE) vector projected onto XY plane.
    let fwd = hip_r.rotate([0.0, 1.0, 0.0]);
    let horiz_sq = fwd[0] * fwd[0] + fwd[1] * fwd[1];
    if horiz_sq > 0.10 {
        // Angle of `fwd` relative to +Y: yaw = atan2(-fwd.x, fwd.y) so rot_z(-yaw) * fwd = (0, 1, 0).
        return atan2_f32(-fwd[0], fwd[1]);
    }
    // Fallback to foot left->right axis if pelvis is horizontal (lying down).
    if let (Some(lf), Some(rf)) = (lfoot_r, rfoot_r) {
        let rx = rf[0] - lf[0];
        let ry = rf[1] - lf[1];
        if rx * rx + ry * ry > 1e-4 {
            return atan2_f32(ry, rx);
        }
    }
    0.0
}

fn wrap_rad(mut a: f32) -> f32 {
    const PI: f32 = core::f32::consts::PI;
    const TAU: f32 = core::f32::consts::TAU;
    while a > PI { a -= TAU; }
    while a < -PI { a += TAU; }
    a
}

fn bake_single_actor_clip(
    actor_name: String,
    name: String,
    segment: String,
    dur: f32,
    fps: f32,
    looped: bool,
    mut ctrls: Vec<RawCtrlCurves>,
    fingers_in: &[(usize, Curve)],
    faces_in: &[RawFaceCurve],
    single_static_frame: bool,
    atom_root_pos_u: [f32; 3],
    atom_root_rot_u: Quat,
    atom_ctrl_pos_u: [f32; 3],
    atom_ctrl_rot_u: Quat,
) -> Option<VamaClip> {
    ctrls.sort_by_key(|c| c.ctrl as usize);
    let mut ctrl_mask = 0u32;
    for c in &ctrls {
        ctrl_mask |= c.ctrl.bit();
    }
    if (ctrl_mask & (VamCtrl::Hip.bit() | VamCtrl::Pelvis.bit())) == 0 {
        return None;
    }

    let fps = fps.clamp(10.0, 60.0);
    let frame_count = if single_static_frame {
        1usize
    } else {
        (((dur * fps) + 0.5) as usize + 1).clamp(2, MAX_CLIP_FRAMES)
    };
    let has_fingers = !fingers_in.is_empty();
    let has_face = !faces_in.is_empty();
    let has_ctrl_track = ctrls.first().is_some_and(|c| c.ctrl == VamCtrl::Control);

    let mut c_hints = vec![[0usize; 7]; ctrls.len()];
    let mut fg_hints = vec![0usize; fingers_in.len()];
    let mut fc_hints = vec![0usize; faces_in.len()];

    let mut frames = Vec::with_capacity(frame_count);
    let mut anchor_hip_r = [0.0f32, 0.0, 1.0];
    let mut anchor_yaw_rad = 0.0f32;
    let mut min_foot_z = f32::MAX;

    for fi in 0..frame_count {
        let t = ((fi as f32) / fps).min(dur);
        let mut packed_ctrls = Vec::with_capacity(ctrls.len());
        let mut f0_hip_q = None;
        let mut f0_lfoot_r = None;
        let mut f0_rfoot_r = None;

        // Evaluate this actor's dynamic scene-world `control` transform at timestamp `t`:
        // In Virt-A-Mate's 2-level Unity hierarchy (`Scene -> AtomRoot -> control -> bodyCtrl`):
        // - `VamTimeline`'s `Controller = "control"` track stores LOCAL space relative to
        //   `(atom_root_pos_u, atom_root_rot_u)`!
        // - `storable["control"]` `(atom_ctrl_pos_u, atom_ctrl_rot_u)` is already in WORLD space!
        let (cp_u, cq_u) = if has_ctrl_track {
            let c = &ctrls[0];
            let h = &mut c_hints[0];
            let inv_root_q = atom_root_rot_u.conj();
            let def_loc_p = inv_root_q.rotate([
                atom_ctrl_pos_u[0] - atom_root_pos_u[0],
                atom_ctrl_pos_u[1] - atom_root_pos_u[1],
                atom_ctrl_pos_u[2] - atom_root_pos_u[2],
            ]);
            let def_loc_q = inv_root_q.mul(atom_ctrl_rot_u).normalized();
            let lx = if c.x.keys.is_empty() { def_loc_p[0] } else { c.x.eval_cursor(t, &mut h[0]) };
            let ly = if c.y.keys.is_empty() { def_loc_p[1] } else { c.y.eval_cursor(t, &mut h[1]) };
            let lz = if c.z.keys.is_empty() { def_loc_p[2] } else { c.z.eval_cursor(t, &mut h[2]) };
            let lq = if c.rx.keys.is_empty()
                && c.ry.keys.is_empty()
                && c.rz.keys.is_empty()
                && c.rw.keys.is_empty()
            {
                def_loc_q
            } else {
                let qx = c.rx.eval_cursor(t, &mut h[3]);
                let qy = c.ry.eval_cursor(t, &mut h[4]);
                let qz = c.rz.eval_cursor(t, &mut h[5]);
                let qw = c.rw.eval_cursor(t, &mut h[6]);
                Quat::new(qx, qy, qz, qw).normalized()
            };
            let wp = v_add(atom_root_pos_u, atom_root_rot_u.rotate([lx, ly, lz]));
            let wq = atom_root_rot_u.mul(lq).normalized();
            (wp, wq)
        } else {
            (atom_ctrl_pos_u, atom_ctrl_rot_u)
        };

        for (ci, c) in ctrls.iter().enumerate() {
            let (pos_u, rot_u) = if c.ctrl == VamCtrl::Control {
                (cp_u, cq_u)
            } else {
                let h = &mut c_hints[ci];
                let px = c.x.eval_cursor(t, &mut h[0]);
                let py = c.y.eval_cursor(t, &mut h[1]);
                let pz = c.z.eval_cursor(t, &mut h[2]);
                let qx = c.rx.eval_cursor(t, &mut h[3]);
                let qy = c.ry.eval_cursor(t, &mut h[4]);
                let qz = c.rz.eval_cursor(t, &mut h[5]);
                let qw = c.rw.eval_cursor(t, &mut h[6]);
                let q_loc = Quat::new(qx, qy, qz, qw).normalized();
                // Compose `control`-local body controller into shared scene-world Unity space!
                let p_scene = v_add(cp_u, cq_u.rotate([px, py, pz]));
                let q_scene = cq_u.mul(q_loc).normalized();
                (p_scene, q_scene)
            };
            packed_ctrls.push(PackedCtrlPose {
                pos: pos_u,
                rot_q16: rot_u.pack_i16(),
            });

            let pos_r = unity_pos_to_rage(pos_u);
            if matches!(c.ctrl, VamCtrl::LFoot | VamCtrl::RFoot) && pos_r[2] < min_foot_z {
                min_foot_z = pos_r[2];
            }
            if fi == 0 {
                if c.ctrl == VamCtrl::Hip || (c.ctrl == VamCtrl::Pelvis && f0_hip_q.is_none()) {
                    anchor_hip_r = pos_r;
                    f0_hip_q = Some(unity_quat_to_rage(rot_u.to_array()));
                } else if c.ctrl == VamCtrl::LFoot {
                    f0_lfoot_r = Some(pos_r);
                } else if c.ctrl == VamCtrl::RFoot {
                    f0_rfoot_r = Some(pos_r);
                }
            }
        }

        if fi == 0 {
            if let Some(hq) = f0_hip_q {
                anchor_yaw_rad = compute_anchor_yaw(hq, f0_lfoot_r, f0_rfoot_r);
            }
        }

        let mut fingers = [0i8; NUM_FINGER_PARAMS];
        if has_fingers {
            for (k, (slot, curve)) in fingers_in.iter().enumerate() {
                let v = curve.eval_cursor(t, &mut fg_hints[k]).clamp(-127.0, 127.0);
                fingers[*slot] = if v >= 0.0 { (v + 0.5) as i8 } else { (v - 0.5) as i8 };
            }
        }

        let mut face_accum = [0.0f32; NUM_FACE_CHANNELS];
        if has_face {
            for (k, fc) in faces_in.iter().enumerate() {
                let v = fc.curve.eval_cursor(t, &mut fc_hints[k]) * fc.scale;
                face_accum[fc.channel] += v;
                if let Some(mch) = fc.mirror_pair {
                    face_accum[mch] += v;
                }
            }
        }
        let mut face = [0i16; NUM_FACE_CHANNELS];
        for ch in 0..NUM_FACE_CHANNELS {
            let clamped = face_accum[ch].clamp(-1.0, 1.0) * 10_000.0;
            face[ch] = if clamped >= 0.0 { (clamped + 0.5) as i16 } else { (clamped - 0.5) as i16 };
        }

        frames.push(VamaFrame { ctrls: packed_ctrls, fingers, face });
    }

    if !min_foot_z.is_finite() || min_foot_z > 10.0 {
        min_foot_z = 0.04;
    }

    Some(VamaClip {
        name,
        segment,
        actor_name,
        duration_sec: dur,
        fps,
        looped,
        ctrl_mask,
        has_fingers,
        has_face,
        anchor_hip_r,
        anchor_yaw_rad,
        min_foot_z,
        frames,
        partner: None,
        audio_events: Vec::new(),
        moan_events: Vec::new(),
    })
}

fn bake_raw_clips(
    persons: &[RawPersonAtom],
    mut raw_clips: Vec<RawClip>,
    bake_fps: f32,
) -> Vec<VamaClip> {
    // Separate face-only layers (tagged by owner_atom) and body clips.
    let mut face_layers: Vec<(String, String, String, Vec<RawFaceCurve>)> = Vec::new();
    let mut body_clips: Vec<RawClip> = Vec::new();

    for cl in raw_clips.drain(..) {
        if cl.ctrls.is_empty() && !cl.faces.is_empty() {
            face_layers.push((cl.owner_atom, cl.segment, cl.name, cl.faces));
        } else if cl.ctrls.len() >= 3 {
            body_clips.push(cl);
        }
    }
    if body_clips.is_empty() {
        return Vec::new();
    }

    // Choose primary actor (`Actor A`): the atom with the most controllers / clips.
    let primary_atom_id = body_clips
        .iter()
        .max_by_key(|c| c.ctrls.len())
        .map(|c| c.owner_atom.clone())
        .unwrap_or_else(|| String::from("Person"));

    let mut primary_clips: Vec<RawClip> = Vec::new();
    let mut partner_raw_clips: Vec<RawClip> = Vec::new();
    for cl in body_clips {
        if cl.owner_atom.eq_ignore_ascii_case(&primary_atom_id) {
            primary_clips.push(cl);
        } else {
            partner_raw_clips.push(cl);
        }
    }

    let atom_a = persons
        .iter()
        .find(|p| p.atom_id.eq_ignore_ascii_case(&primary_atom_id));
    let atom_b = persons
        .iter()
        .find(|p| !p.atom_id.eq_ignore_ascii_case(&primary_atom_id) && (p.has_control || p.static_ctrl_count >= 3));

    let mut out = Vec::with_capacity(primary_clips.len());
    for mut cl in primary_clips {
        // Attach matching Face layer curves for Actor A.
        for (fatom, fseg, fname, fcurves) in &face_layers {
            if fatom.eq_ignore_ascii_case(&cl.owner_atom)
                && fname.eq_ignore_ascii_case(&cl.name)
                && (fseg.is_empty() || cl.segment.is_empty() || fseg.eq_ignore_ascii_case(&cl.segment))
            {
                for fc in fcurves {
                    cl.faces.push(RawFaceCurve {
                        channel: fc.channel,
                        scale: fc.scale,
                        mirror_pair: fc.mirror_pair,
                        curve: fc.curve.clone(),
                    });
                }
            }
        }

        let mut dur = cl.duration_sec;
        if !(dur > 0.01) {
            for c in &cl.ctrls {
                if let Some(last) = c.x.keys.last() {
                    if last.t > dur { dur = last.t; }
                }
            }
        }
        if !(dur > 0.01) {
            continue;
        }

        let clip_name = if cl.name.trim().is_empty() {
            format!("Clip {}", out.len() + 1)
        } else {
            cl.name.clone()
        };

        let (arp_u, arq_u, ap_u, aq_u) = atom_a
            .map(|pa| (pa.atom_pos_u, pa.atom_rot_u, pa.control_pos_u, pa.control_rot_u))
            .unwrap_or(([0.0; 3], Quat::IDENTITY, [0.0; 3], Quat::IDENTITY));

        let mut audio_events = cl.audio_events;
        audio_events.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
        let mut moan_events = cl.moan_events;
        moan_events.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));

        let Some(mut clip_a) = bake_single_actor_clip(
            cl.owner_atom.clone(),
            clip_name.clone(),
            cl.segment.clone(),
            dur,
            bake_fps,
            cl.looped,
            cl.ctrls,
            &cl.fingers,
            &cl.faces,
            false,
            arp_u,
            arq_u,
            ap_u,
            aq_u,
        ) else {
            continue;
        };
        clip_a.audio_events = audio_events;
        clip_a.moan_events = moan_events;

        // Build synchronized Partner B clip if a second Person atom exists in the scene!
        if let Some(pb) = atom_b {
            // 1. Check for Partner B's own matching VamTimeline clip (same name/segment, or single clip)
            let own_b = partner_raw_clips
                .iter()
                .find(|pc| {
                    pc.owner_atom.eq_ignore_ascii_case(&pb.atom_id)
                        && pc.name.eq_ignore_ascii_case(&cl.name)
                        && (pc.segment.is_empty() || cl.segment.is_empty() || pc.segment.eq_ignore_ascii_case(&cl.segment))
                })
                .or_else(|| {
                    partner_raw_clips
                        .iter()
                        .find(|pc| pc.owner_atom.eq_ignore_ascii_case(&pb.atom_id))
                });

            let mut b_ctrls: Vec<RawCtrlCurves> = Vec::new();
            let mut b_has_anim = false;
            let mut b_fingers: Vec<(usize, Curve)> = Vec::new();
            let mut b_faces: Vec<RawFaceCurve> = Vec::new();

            if let Some(ob) = own_b {
                for c in &ob.ctrls {
                    b_ctrls.push(c.clone());
                }
                b_has_anim = true;
                for (slot, cv) in &ob.fingers {
                    b_fingers.push((*slot, cv.clone()));
                }
                for fc in &ob.faces {
                    b_faces.push(RawFaceCurve {
                        channel: fc.channel,
                        scale: fc.scale,
                        mirror_pair: fc.mirror_pair,
                        curve: fc.curve.clone(),
                    });
                }
                // Merge matching face layers belonging to Partner B
                for (fatom, fseg, fname, fcurves) in &face_layers {
                    if fatom.eq_ignore_ascii_case(&pb.atom_id)
                        && fname.eq_ignore_ascii_case(&ob.name)
                        && (fseg.is_empty() || ob.segment.is_empty() || fseg.eq_ignore_ascii_case(&ob.segment))
                    {
                        for fc in fcurves {
                            b_faces.push(RawFaceCurve {
                                channel: fc.channel,
                                scale: fc.scale,
                                mirror_pair: fc.mirror_pair,
                                curve: fc.curve.clone(),
                            });
                        }
                    }
                }
            }

            // 2. Overlay any cross-atom Timeline controllers from Actor A targeting Partner B!
            for (target_atom, cc) in &cl.cross_ctrls {
                if target_atom.eq_ignore_ascii_case(&pb.atom_id)
                    && !b_ctrls.iter().any(|x| x.ctrl == cc.ctrl)
                {
                    b_ctrls.push(cc.clone());
                    b_has_anim = true;
                }
            }

            // 3. Fill remaining body controllers from Partner B's static initial scene pose!
            for ci in 1..NUM_VAM_CTRLS {
                if let Some((pos_u, rot_u)) = pb.static_ctrls[ci] {
                    let ctrl_enum = match ci {
                        1 => VamCtrl::Hip,
                        2 => VamCtrl::Pelvis,
                        3 => VamCtrl::Chest,
                        4 => VamCtrl::Head,
                        5 => VamCtrl::LHand,
                        6 => VamCtrl::RHand,
                        7 => VamCtrl::LFoot,
                        8 => VamCtrl::RFoot,
                        9 => VamCtrl::LKnee,
                        10 => VamCtrl::RKnee,
                        11 => VamCtrl::LElbow,
                        12 => VamCtrl::RElbow,
                        13 => VamCtrl::LArm,
                        14 => VamCtrl::RArm,
                        15 => VamCtrl::LThigh,
                        16 => VamCtrl::RThigh,
                        _ => continue,
                    };
                    if !b_ctrls.iter().any(|x| x.ctrl == ctrl_enum) {
                        b_ctrls.push(RawCtrlCurves::from_static(ctrl_enum, pos_u, rot_u));
                    }
                }
            }

            if let Some(mut clip_b) = bake_single_actor_clip(
                pb.atom_id.clone(),
                clip_name,
                cl.segment.clone(),
                dur,
                bake_fps,
                cl.looped,
                b_ctrls,
                &b_fingers,
                &b_faces,
                !b_has_anim,
                pb.atom_pos_u,
                pb.atom_rot_u,
                pb.control_pos_u,
                pb.control_rot_u,
            ) {
                // Share ONE common VaM scene floor plane across both paired actors so neither
                // actor drifts vertically relative to their partner!
                let shared_floor_z = clip_a.min_foot_z.min(clip_b.min_foot_z);
                clip_a.min_foot_z = shared_floor_z;
                clip_b.min_foot_z = shared_floor_z;

                // Both `clip_a` and `clip_b` are already composed into shared scene-world space
                // via the exact 2-level Unity hierarchy (`AtomRoot * Control * Body`), so
                // `anchor_hip_r` & `anchor_yaw_rad` directly yield exact relative placement!
                let a_p_r = clip_a.anchor_hip_r;
                let b_p_r = clip_b.anchor_hip_r;
                let a_yaw = clip_a.anchor_yaw_rad;
                let b_yaw = clip_b.anchor_yaw_rad;

                let delta_xy = [b_p_r[0] - a_p_r[0], b_p_r[1] - a_p_r[1], 0.0];
                let rel_pos_r = Quat::from_rot_z(-a_yaw).rotate(delta_xy);
                let rel_yaw_rad = wrap_rad(b_yaw - a_yaw);

                clip_a.partner = Some(VamaPartnerClip {
                    actor_name: pb.atom_id.clone(),
                    rel_pos_r: [rel_pos_r[0], rel_pos_r[1], 0.0],
                    rel_yaw_rad,
                    clip: Box::new(clip_b),
                });
            }
        }

        out.push(clip_a);
    }
    out
}

/// Parses a VaM scene `.json` (or standalone `VamTimeline` `.json`) into a [`VamaArchive`].
pub fn parse_vam_scene_json(
    json_bytes: &[u8],
    fallback_title: &str,
    source_size: u64,
    source_mtime: u64,
) -> Result<VamaArchive, String> {
    let mut scanner = JsonScanner::new(json_bytes);
    let (persons, raw, url_audio_clips, vammoan) = scanner.scan_root();
    let clips = bake_raw_clips(&persons, raw, BAKE_FPS);
    if clips.is_empty() {
        return Err(String::from("no AcidBubbles.Timeline body clips found in JSON"));
    }
    Ok(VamaArchive {
        scene_title: fallback_title.to_string(),
        source_size,
        source_mtime,
        clips,
        url_audio_clips,
        vammoan,
    })
}

// =================================================================================================
// 5. Zero-Dependency `.var` (ZIP) Reader Using `miniz_oxide`
// =================================================================================================

struct ZipEntry<'a> {
    name: &'a str,
    method: u16,
    comp_size: usize,
    uncomp_size: usize,
    local_header_off: usize,
}

fn rd_u16_le(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*b.get(off)?, *b.get(off + 1)?]))
}

fn rd_u32_le(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes([
        *b.get(off)?,
        *b.get(off + 1)?,
        *b.get(off + 2)?,
        *b.get(off + 3)?,
    ]))
}

fn rd_u64_le(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes([
        *b.get(off)?,
        *b.get(off + 1)?,
        *b.get(off + 2)?,
        *b.get(off + 3)?,
        *b.get(off + 4)?,
        *b.get(off + 5)?,
        *b.get(off + 6)?,
        *b.get(off + 7)?,
    ]))
}

/// Parses ZIP64 Extra Field (`tag == 0x0001`, PKWARE APPNOTE 4.5.3) inside a Central Directory
/// entry's extra bytes, replacing `0xFFFF_FFFF` 32-bit sentinels in strict spec order:
/// `(uncomp_size, comp_size, local_header_off)`.
fn apply_zip64_extra(
    extra: &[u8],
    uncomp_size: &mut u64,
    comp_size: &mut u64,
    local_off: &mut u64,
) {
    let mut p = 0usize;
    while p + 4 <= extra.len() {
        let tag = u16::from_le_bytes([extra[p], extra[p + 1]]);
        let sz = u16::from_le_bytes([extra[p + 2], extra[p + 3]]) as usize;
        p += 4;
        if p + sz > extra.len() {
            break;
        }
        if tag == 0x0001 {
            let mut ep = p;
            let end = p + sz;
            if *uncomp_size == 0xFFFF_FFFF && ep + 8 <= end {
                *uncomp_size = rd_u64_le(extra, ep).unwrap_or(*uncomp_size);
                ep += 8;
            }
            if *comp_size == 0xFFFF_FFFF && ep + 8 <= end {
                *comp_size = rd_u64_le(extra, ep).unwrap_or(*comp_size);
                ep += 8;
            }
            if *local_off == 0xFFFF_FFFF && ep + 8 <= end {
                *local_off = rd_u64_le(extra, ep).unwrap_or(*local_off);
            }
            return;
        }
        p += sz;
    }
}

fn list_zip_entries(zip: &[u8]) -> Result<Vec<ZipEntry<'_>>, String> {
    if zip.len() < 22 {
        return Err(String::from("ZIP too small"));
    }
    // Locate EOCD (`PK\x05\x06`) scanning backwards up to 66 KiB.
    let search_start = zip.len().saturating_sub(65_557);
    let mut eocd = None;
    let mut pos = zip.len() - 22;
    loop {
        if rd_u32_le(zip, pos) == Some(0x0605_4B50) {
            // Verify comment length matches EOF so an embedded PK\x05\x06 inside compressed data
            // cannot fool EOCD detection.
            let cmt_len = rd_u16_le(zip, pos + 20).unwrap_or(u16::MAX) as usize;
            if pos + 22 + cmt_len == zip.len() {
                eocd = Some(pos);
                break;
            }
        }
        if pos <= search_start {
            break;
        }
        pos -= 1;
    }
    let eocd = eocd.ok_or_else(|| String::from("ZIP EOCD not found"))?;
    let mut total_entries = rd_u16_le(zip, eocd + 10).ok_or_else(|| String::from("bad EOCD"))? as u64;
    let mut cd_size = rd_u32_le(zip, eocd + 12).ok_or_else(|| String::from("bad EOCD"))? as u64;
    let mut cd_off = rd_u32_le(zip, eocd + 16).ok_or_else(|| String::from("bad EOCD"))? as u64;

    // Resolve ZIP64 EOCD Locator (`PK\x06\x07`) + ZIP64 EOCD (`PK\x06\x06`) if any sentinel is set.
    if (total_entries == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_off == 0xFFFF_FFFF) && eocd >= 20 {
        let loc = eocd - 20;
        if rd_u32_le(zip, loc) == Some(0x0706_4B50) {
            let z64_off = rd_u64_le(zip, loc + 8).unwrap_or(u64::MAX) as usize;
            if z64_off + 56 <= zip.len() && rd_u32_le(zip, z64_off) == Some(0x0606_4B50) {
                if total_entries == 0xFFFF {
                    total_entries = rd_u64_le(zip, z64_off + 32).unwrap_or(total_entries);
                }
                if cd_size == 0xFFFF_FFFF {
                    cd_size = rd_u64_le(zip, z64_off + 40).unwrap_or(cd_size);
                }
                if cd_off == 0xFFFF_FFFF {
                    cd_off = rd_u64_le(zip, z64_off + 48).unwrap_or(cd_off);
                }
            }
        }
    }

    let cd_off_usize = usize::try_from(cd_off).map_err(|_| String::from("CD offset overflow"))?;
    let cd_size_usize = usize::try_from(cd_size).map_err(|_| String::from("CD size overflow"))?;
    let cd_end = cd_off_usize
        .checked_add(cd_size_usize)
        .ok_or_else(|| String::from("CD overflow"))?;
    if cd_end > zip.len() {
        return Err(String::from("ZIP central directory out of bounds"));
    }

    let mut entries = Vec::with_capacity((total_entries as usize).min(2048));
    let mut p = cd_off_usize;
    for _ in 0..total_entries {
        if p + 46 > cd_end || rd_u32_le(zip, p) != Some(0x0201_4B50) {
            break;
        }
        let method = rd_u16_le(zip, p + 10).unwrap_or(0);
        let mut comp_size = rd_u32_le(zip, p + 20).unwrap_or(0) as u64;
        let mut uncomp_size = rd_u32_le(zip, p + 24).unwrap_or(0) as u64;
        let name_len = rd_u16_le(zip, p + 28).unwrap_or(0) as usize;
        let extra_len = rd_u16_le(zip, p + 30).unwrap_or(0) as usize;
        let comment_len = rd_u16_le(zip, p + 32).unwrap_or(0) as usize;
        let mut local_off = rd_u32_le(zip, p + 42).unwrap_or(0) as u64;

        let name_start = p + 46;
        let name_end = name_start + name_len;
        let extra_end = name_end + extra_len;
        if extra_end > cd_end {
            break;
        }

        // SharpZipLib (VaM's built-in .var creator) writes 0xFFFFFFFF in CD size fields with
        // real 64-bit sizes in the 0x0001 ZIP64 extra field!
        if uncomp_size == 0xFFFF_FFFF || comp_size == 0xFFFF_FFFF || local_off == 0xFFFF_FFFF {
            apply_zip64_extra(
                &zip[name_end..extra_end],
                &mut uncomp_size,
                &mut comp_size,
                &mut local_off,
            );
        }

        if let (Ok(name), Ok(csz), Ok(usz), Ok(loff)) = (
            core::str::from_utf8(&zip[name_start..name_end]),
            usize::try_from(comp_size),
            usize::try_from(uncomp_size),
            usize::try_from(local_off),
        ) {
            entries.push(ZipEntry {
                name,
                method,
                comp_size: csz,
                uncomp_size: usz,
                local_header_off: loff,
            });
        }
        p = extra_end + comment_len;
    }
    Ok(entries)
}

fn extract_zip_entry(zip: &[u8], e: &ZipEntry<'_>, max_bytes: usize) -> Result<Vec<u8>, String> {
    let lh = e.local_header_off;
    if lh + 30 > zip.len() || rd_u32_le(zip, lh) != Some(0x0403_4B50) {
        return Err(String::from("bad ZIP local file header"));
    }
    let name_len = rd_u16_le(zip, lh + 26).unwrap_or(0) as usize;
    let extra_len = rd_u16_le(zip, lh + 28).unwrap_or(0) as usize;
    let data_start = lh
        .checked_add(30)
        .and_then(|v| v.checked_add(name_len))
        .and_then(|v| v.checked_add(extra_len))
        .ok_or_else(|| String::from("ZIP header overflow"))?;
    let data_end = data_start
        .checked_add(e.comp_size)
        .ok_or_else(|| String::from("ZIP data overflow"))?;
    if data_end > zip.len() {
        return Err(format!(
            "ZIP entry '{}' truncated (off={lh:#x} start={data_start:#x} comp={} > zip_len={})",
            e.name,
            e.comp_size,
            zip.len()
        ));
    }
    if e.uncomp_size > max_bytes {
        return Err(format!(
            "ZIP entry {} exceeds {} MiB limit",
            e.name,
            max_bytes / (1024 * 1024)
        ));
    }
    let raw = &zip[data_start..data_end];
    match e.method {
        0 => Ok(raw.to_vec()),
        8 => miniz_oxide::inflate::decompress_to_vec_with_limit(raw, max_bytes)
            .map_err(|err| format!("DEFLATE error on {}: {err:?}", e.name)),
        m => Err(format!("unsupported ZIP method {m} on {}", e.name)),
    }
}

fn parse_meta_title(meta_bytes: &[u8]) -> Option<String> {
    let mut sc = JsonScanner::new(meta_bytes);
    if !sc.eat(b'{') {
        return None;
    }
    let mut creator = String::new();
    let mut pkg = String::new();
    loop {
        match sc.peek() {
            Some(b'}') => break,
            Some(b'"') => {
                let k = sc.read_str_raw().unwrap_or(&[]);
                if !sc.eat(b':') { break; }
                match k {
                    b"creatorName" => creator = sc.read_string().unwrap_or_default(),
                    b"packageName" => pkg = sc.read_string().unwrap_or_default(),
                    _ => { let _ = sc.skip_value(); }
                }
                let _ = sc.eat(b',');
            }
            _ => break,
        }
    }
    if !pkg.is_empty() && !creator.is_empty() {
        Some(format!("{creator} - {pkg}"))
    } else if !pkg.is_empty() {
        Some(pkg)
    } else {
        None
    }
}

/// Parses a VaM `.var` (ZIP) package directly into a [`VamaArchive`].
pub fn parse_vam_var_bytes(
    var_bytes: &[u8],
    fallback_title: &str,
    source_size: u64,
    source_mtime: u64,
) -> Result<VamaArchive, String> {
    let entries = list_zip_entries(var_bytes)?;
    let mut title = fallback_title.to_string();
    let mut meta_vammoan_ver: u8 = 0;
    for e in &entries {
        if e.name.eq_ignore_ascii_case("meta.json") {
            if let Ok(mb) = extract_zip_entry(var_bytes, e, 2 * 1024 * 1024) {
                if let Some(t) = parse_meta_title(&mb) {
                    title = t;
                }
                if let Ok(txt) = core::str::from_utf8(&mb) {
                    let lo = txt.to_ascii_lowercase();
                    if lo.contains("vammoan2") || lo.contains("vamm2") {
                        meta_vammoan_ver = 2;
                    } else if lo.contains("vammoan") {
                        meta_vammoan_ver = 1;
                    }
                }
            }
            break;
        }
    }

    // Collect scene JSONs (`Saves/scene/**/*.json` first, else any non-meta `.json`).
    let mut json_entries: Vec<&ZipEntry<'_>> = entries
        .iter()
        .filter(|e| {
            let l = e.name.to_ascii_lowercase();
            l.starts_with("saves/scene/") && l.ends_with(".json")
        })
        .collect();
    if json_entries.is_empty() {
        json_entries = entries
            .iter()
            .filter(|e| {
                let l = e.name.to_ascii_lowercase();
                l.ends_with(".json") && l != "meta.json"
            })
            .collect();
    }
    if json_entries.is_empty() {
        return Err(String::from("no scene .json found inside .var archive"));
    }

    let mut all_clips = Vec::new();
    let mut url_audio_clips = Vec::new();
    let mut vammoan = VamMoanConfig::default();
    for je in json_entries {
        let json_bytes = extract_zip_entry(var_bytes, je, MAX_JSON_INFLATE_BYTES)?;
        if let Ok(arch) = parse_vam_scene_json(&json_bytes, &title, source_size, source_mtime) {
            all_clips.extend(arch.clips);
            for uc in arch.url_audio_clips {
                if !url_audio_clips
                    .iter()
                    .any(|x: &UrlAudioClip| x.display_name.eq_ignore_ascii_case(&uc.display_name))
                {
                    url_audio_clips.push(uc);
                }
            }
            if arch.vammoan.present && !vammoan.present {
                vammoan = arch.vammoan;
            }
        }
    }
    if meta_vammoan_ver != 0 && vammoan.version == 0 {
        vammoan.version = meta_vammoan_ver;
    }
    if all_clips.is_empty() {
        return Err(String::from("no AcidBubbles.Timeline clips found inside .var"));
    }
    Ok(VamaArchive {
        scene_title: title,
        source_size,
        source_mtime,
        clips: all_clips,
        url_audio_clips,
        vammoan,
    })
}

/// Maximum size for a single audio file extracted from a `.var` ZIP archive (32 MiB).
pub const MAX_AUDIO_EXTRACT_BYTES: usize = 32 * 1024 * 1024;

/// Extracts a specific `.ogg` / `.mp3` / `.wav` audio entry from a `.var` archive by matching
/// `url_hint` (stripping `SELF:/` or `Package:/` prefix) or basename `clip_name` (case-insensitive).
pub fn extract_var_audio_entry(
    var_bytes: &[u8],
    clip_name: &str,
    url_hint: Option<&str>,
) -> Option<(String, Vec<u8>)> {
    let entries = list_zip_entries(var_bytes).ok()?;
    let norm_hint = url_hint.map(|u| {
        let tail = if let Some(idx) = u.find(":/") {
            &u[idx + 2..]
        } else {
            u
        };
        tail.trim_start_matches(['/', '\\']).replace('\\', "/").to_ascii_lowercase()
    });
    let norm_name = clip_name
        .rsplit(['/', '\\', ':'])
        .next()
        .unwrap_or(clip_name)
        .to_ascii_lowercase();

    // Pass 1: exact relative path match from `url_hint`
    if let Some(ref nh) = norm_hint {
        for e in &entries {
            let en = e.name.trim_start_matches(['/', '\\']).replace('\\', "/").to_ascii_lowercase();
            if en == *nh {
                if let Ok(bytes) = extract_zip_entry(var_bytes, e, MAX_AUDIO_EXTRACT_BYTES) {
                    return Some((e.name.to_string(), bytes));
                }
            }
        }
    }
    // Pass 2: basename match
    for e in &entries {
        let base = e.name.rsplit(['/', '\\']).next().unwrap_or(e.name).to_ascii_lowercase();
        if base == norm_name {
            if let Ok(bytes) = extract_zip_entry(var_bytes, e, MAX_AUDIO_EXTRACT_BYTES) {
                return Some((e.name.to_string(), bytes));
            }
        }
    }
    None
}

/// Extracts all `.ogg` / `.mp3` / `.wav` entries from a `.var` archive (up to `max_entries`).
#[allow(dead_code)]
pub fn extract_var_all_audio(var_bytes: &[u8], max_entries: usize) -> Vec<(String, Vec<u8>)> {
    extract_var_entries_by_ext(var_bytes, &[".ogg", ".mp3", ".wav"], max_entries, MAX_AUDIO_EXTRACT_BYTES)
}

/// Extracted voice/audio resources from a VAMMoan / voice `.var` ZIP archive (supporting both
/// VAMMoan v1 `.voicebundle` + `voice.jsondb` AND VAMMoan v2 `.audiobundle` / `.assetbundle` /
/// `.unity3d` / raw `UnityFS` / `FSB5` / loose `.ogg`/`.wav`/`.mp3`!).
pub struct VarVoiceAssets {
    /// Non-scene JSON / `.jsondb` / `.txt` metadata & voice category hint files.
    pub hint_files: Vec<(String, Vec<u8>)>,
    /// UnityFS AssetBundles or standalone `FSB5` banks, sorted with vocal bundles FIRST and
    /// `shared`/`sfx`/`slap` bundles LAST.
    pub bundles: Vec<(String, Vec<u8>)>,
    /// Direct `.ogg` / `.mp3` / `.wav` entries found in the `.var`.
    pub direct_audio: Vec<(String, Vec<u8>)>,
    /// Compact diagnostic summary of extensions & sample paths inside the `.var`.
    pub entry_summary: String,
}

fn is_shared_sfx_name(lower_path: &str) -> bool {
    lower_path.contains("shared")
        || lower_path.contains("sfx")
        || lower_path.contains("slap")
        || lower_path.contains("fap")
        || lower_path.contains("impact")
}

/// Scans a `.var` ZIP archive once and extracts all VAMMoan hint files, UnityFS / FSB5 audio
/// bundles (detected by extension OR magic bytes `UnityFS\0` / `FSB5`!), and direct audio clips.
pub fn extract_var_voice_assets(var_bytes: &[u8], max_bundle_bytes: usize) -> VarVoiceAssets {
    let mut out = VarVoiceAssets {
        hint_files: Vec::new(),
        bundles: Vec::new(),
        direct_audio: Vec::new(),
        entry_summary: String::new(),
    };
    let Ok(entries) = list_zip_entries(var_bytes) else {
        out.entry_summary = String::from("invalid-zip");
        return out;
    };

    let mut ext_counts: Vec<(String, usize)> = Vec::new();
    let mut sample_names: Vec<String> = Vec::new();

    for e in entries {
        let l = e.name.to_ascii_lowercase();
        if l.ends_with('/') {
            continue;
        }
        let base = l.rsplit(['/', '\\']).next().unwrap_or(&l);
        let ext = base
            .rsplit_once('.')
            .map(|(_, x)| format!(".{x}"))
            .unwrap_or_else(|| String::from("(none)"));
        if let Some((_, c)) = ext_counts.iter_mut().find(|(k, _)| *k == ext) {
            *c += 1;
        } else if ext_counts.len() < 16 {
            ext_counts.push((ext.clone(), 1));
        }
        if sample_names.len() < 5 && base != "meta.json" {
            sample_names.push(String::from(e.name));
        }

        // 1. Metadata / voice database hint files (`voice.jsondb`, `voices.json`, etc.)
        if (l.ends_with(".jsondb") || l.ends_with(".json") || l.ends_with(".txt"))
            && base != "meta.json"
            && !l.starts_with("saves/scene/")
            && out.hint_files.len() < 24
        {
            if let Ok(bytes) = extract_zip_entry(var_bytes, &e, 4 * 1024 * 1024) {
                out.hint_files.push((String::from(e.name), bytes));
            }
            continue;
        }

        // 2. Direct standard audio files (`.ogg`, `.mp3`, `.wav`)
        if (l.ends_with(".ogg") || l.ends_with(".mp3") || l.ends_with(".wav"))
            && out.direct_audio.len() < 256
        {
            if let Ok(bytes) = extract_zip_entry(var_bytes, &e, 16 * 1024 * 1024) {
                out.direct_audio.push((String::from(e.name), bytes));
            }
            continue;
        }

        // 3. Known UnityFS / FMOD bundle extensions (VAMMoan v1 `.voicebundle`, VAMMoan v2
        //    `.audiobundle` / `.assetbundle` / `.unity3d` / `.bundle` / `.vmaudio` / `.fsb` / `.bank`)
        let known_bundle_ext = l.ends_with(".voicebundle")
            || l.ends_with(".audiobundle")
            || l.ends_with(".assetbundle")
            || l.ends_with(".unity3d")
            || l.ends_with(".bundle")
            || l.ends_with(".vmaudio")
            || l.ends_with(".vmbundle")
            || l.ends_with(".fsb")
            || l.ends_with(".bank")
            || l.ends_with(".ress")
            || l.ends_with(".resource");

        let skip_non_audio = l.ends_with(".png")
            || l.ends_with(".jpg")
            || l.ends_with(".jpeg")
            || l.ends_with(".dds")
            || l.ends_with(".tif")
            || l.ends_with(".tga")
            || l.ends_with(".bmp")
            || l.ends_with(".gif")
            || l.ends_with(".vmi")
            || l.ends_with(".vmb")
            || l.ends_with(".vap")
            || l.ends_with(".vam")
            || l.ends_with(".meta")
            || l.ends_with(".cs")
            || l.ends_with(".cslist")
            || l.ends_with(".dll")
            || l.ends_with(".exe")
            || l.ends_with(".md")
            || l.ends_with(".pdf")
            || l.ends_with(".mp4")
            || l.ends_with(".webm");

        if (known_bundle_ext || (!skip_non_audio && e.uncomp_size >= 4096))
            && out.bundles.len() < 32
        {
            if let Ok(bytes) = extract_zip_entry(var_bytes, &e, max_bundle_bytes) {
                if bytes.len() >= 8
                    && (&bytes[..8] == b"UnityFS\0" || &bytes[..4] == b"FSB5")
                {
                    out.bundles.push((String::from(e.name), bytes));
                } else if bytes.len() >= 28
                    && (&bytes[..4] == b"OggS"
                        || (&bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE")
                        || &bytes[..3] == b"ID3")
                    && out.direct_audio.len() < 256
                {
                    out.direct_audio.push((String::from(e.name), bytes));
                } else if known_bundle_ext && bytes.len() >= 64 {
                    // Keep known bundle extensions even if header is wrapped/unusual so extractor can inspect.
                    out.bundles.push((String::from(e.name), bytes));
                }
            }
        }
    }

    // Sort bundles so vocal bundles (`voices.voicebundle`, etc.) are ALWAYS processed BEFORE
    // `voices-shared` / `sfx` / `slap` bundles!
    out.bundles.sort_by_key(|(name, _)| {
        let lo = name.to_ascii_lowercase();
        if is_shared_sfx_name(&lo) { 1u8 } else { 0u8 }
    });

    ext_counts.sort_by(|a, b| b.1.cmp(&a.1));
    let mut parts: Vec<String> = Vec::new();
    for (ext, cnt) in ext_counts.iter().take(6) {
        parts.push(format!("{ext}({cnt})"));
    }
    let samples = sample_names.join(", ");
    out.entry_summary = format!("exts=[{}] samples=[{}]", parts.join(","), samples);
    out
}

/// Extracts entries matching any case-insensitive suffix in `exts` from a `.var` ZIP archive
/// (used for `.voicebundle`, `.assetbundle`, `.jsondb`, and standalone `.ogg`/`.mp3`/`.wav`).
#[allow(dead_code)]
pub fn extract_var_entries_by_ext(
    var_bytes: &[u8],
    exts: &[&str],
    max_entries: usize,
    max_entry_bytes: usize,
) -> Vec<(String, Vec<u8>)> {
    let Ok(entries) = list_zip_entries(var_bytes) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for e in entries {
        if out.len() >= max_entries {
            break;
        }
        let l = e.name.to_ascii_lowercase();
        if exts.iter().any(|ext| l.ends_with(ext)) {
            if let Ok(bytes) = extract_zip_entry(var_bytes, &e, max_entry_bytes) {
                out.push((e.name.to_string(), bytes));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_hex_keyframes_all_prefixes() {
        let k0 = decode_hex_keyframe(b"D00000000B72C5A3D03", 0.0, 0).expect("D");
        assert!((k0.t - 0.0).abs() < 1e-6);
        assert!((k0.v - 0.0532653).abs() < 1e-4);
        assert_eq!(k0.c, 3);

        let k1 = decode_hex_keyframe(b"BA245B63DCB365A3D", k0.v, k0.c).expect("B");
        assert!(k1.t > 0.08 && k1.t < 0.10);
        assert!((k1.v - 0.0532749).abs() < 1e-4);
        assert_eq!(k1.c, 3);

        let k2 = decode_hex_keyframe(b"A6F12833C", k1.v, k1.c).expect("A");
        assert!((k2.v - k1.v).abs() < 1e-7);
        assert_eq!(k2.c, 3);

        let k3 = decode_hex_keyframe(b"C0000000002", k2.v, k2.c).expect("C");
        assert_eq!(k3.c, 2);
        assert!((k3.v - k2.v).abs() < 1e-7);
    }

    #[test]
    fn parse_dict_mode_and_vama_roundtrip() {
        let sample_json = br#"{
            "atoms": [{
                "id": "Girl",
                "type": "Person",
                "storables": [{
                    "id": "plugin#0_VamTimeline.AtomPlugin",
                    "Animation": {
                        "SerializeMode": "0",
                        "Clips": [{
                            "AnimationSegment": "Seg 1",
                            "AnimationLayer": "Main",
                            "AnimationName": "Test Dance",
                            "AnimationLength": "1.0",
                            "Loop": "1",
                            "Controllers": [
                                {"Controller":"hipControl","X":[{"t":"0","v":"0","c":"3"},{"t":"1","v":"0.2","c":"3"}],"Y":[{"t":"0","v":"1.05","c":"3"},{"t":"1","v":"1.0","c":"3"}],"Z":[{"t":"0","v":"0","c":"3"},{"t":"1","v":"0","c":"3"}],"RotX":[{"t":"0","v":"0","c":"3"}],"RotY":[{"t":"0","v":"0","c":"3"}],"RotZ":[{"t":"0","v":"0","c":"3"}],"RotW":[{"t":"0","v":"1","c":"3"}]},
                                {"Controller":"chestControl","X":[{"t":"0","v":"0","c":"3"}],"Y":[{"t":"0","v":"1.26","c":"3"}],"Z":[{"t":"0","v":"0","c":"3"}],"RotX":[{"t":"0","v":"0","c":"3"}],"RotY":[{"t":"0","v":"0","c":"3"}],"RotZ":[{"t":"0","v":"0","c":"3"}],"RotW":[{"t":"0","v":"1","c":"3"}]},
                                {"Controller":"lFootControl","X":[{"t":"0","v":"-0.1","c":"3"}],"Y":[{"t":"0","v":"0.04","c":"3"}],"Z":[{"t":"0","v":"0","c":"3"}],"RotX":[{"t":"0","v":"0","c":"3"}],"RotY":[{"t":"0","v":"0","c":"3"}],"RotZ":[{"t":"0","v":"0","c":"3"}],"RotW":[{"t":"0","v":"1","c":"3"}]}
                            ],
                            "FloatParams": [
                                {"Storable":"LeftHandFingerControl","Name":"indexProximalBend","Value":[{"t":"0","v":"10","c":"2"},{"t":"1","v":"60","c":"2"}]}
                            ]
                        }]
                    }
                }]
            }]
        }"#;
        let arch = parse_vam_scene_json(sample_json, "Test Scene", 1234, 5678).expect("parse");
        assert_eq!(arch.clips.len(), 1);
        assert!(arch.clips[0].looped);
        assert!(arch.clips[0].has_fingers);
        assert_eq!(arch.clips[0].controller_count(), 3);

        let bytes = arch.to_bytes();
        assert!(VamaArchive::matches_source_stamp(&bytes, 1234, 5678));
        assert!(!VamaArchive::matches_source_stamp(&bytes, 9999, 5678));
        let back = VamaArchive::from_bytes(&bytes).expect("roundtrip");
        assert_eq!(arch, back);
    }

    #[test]
    fn parse_minimal_var_zip() {
        // Build an uncompressed (method 0) valid ZIP containing meta.json + Saves/scene/t.json.
        let meta = br#"{"creatorName":"TestCreator","packageName":"DemoDance"}"#;
        let scene = br#"{"Animation":{"Clips":[{"AnimationName":"Spin","AnimationLength":"0.5","Loop":"1","Controllers":[{"Controller":"hipControl","X":["D000000000000000003"],"Y":["D000000006666863F03"],"Z":["D000000000000000003"],"RotX":["D000000000000000003"],"RotY":["D000000000000000003"],"RotZ":["D000000000000000003"],"RotW":["D000000000000803F03"]},{"Controller":"chestControl","X":["D000000000000000003"],"Y":["D000000000AD7A33F03"],"Z":["D000000000000000003"],"RotX":["D000000000000000003"],"RotY":["D000000000000000003"],"RotZ":["D000000000000000003"],"RotW":["D000000000000803F03"]},{"Controller":"headControl","X":["D000000000000000003"],"Y":["D000000006666CE3F03"],"Z":["D000000000000000003"],"RotX":["D000000000000000003"],"RotY":["D000000000000000003"],"RotZ":["D000000000000000003"],"RotW":["D000000000000803F03"]}]}]}}"#;
        let files: [(&[u8], &[u8]); 2] = [(b"meta.json", meta), (b"Saves/scene/t.json", scene)];
        let mut zip = Vec::new();
        let mut cd = Vec::new();
        for (name, data) in files {
            let off = zip.len() as u32;
            zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
            zip.extend_from_slice(&20u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes()); // stored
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
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&2u16.to_le_bytes());
        zip.extend_from_slice(&2u16.to_le_bytes());
        zip.extend_from_slice(&cd_len.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());

        let arch = parse_vam_var_bytes(&zip, "fallback", zip.len() as u64, 1).expect("parse var");
        assert_eq!(arch.scene_title, "TestCreator - DemoDance");
        assert_eq!(arch.clips.len(), 1);
        assert_eq!(arch.clips[0].name, "Spin");
    }

    #[test]
    fn parse_zip64_and_bit3_data_descriptor_var() {
        // Test BOTH SharpZipLib ZIP64 (`0xFFFF_FFFF` sentinels + 20-byte `0x0001` extra field,
        // matching real VaM `.var` archives) AND Bit-3 data descriptors (LFH comp/uncomp = 0,
        // authoritative sizes in Central Directory) with DEFLATE compression (method 8)!
        let meta = br#"{"creatorName":"CuddleMocap","packageName":"Zip64Dance"}"#;
        let scene = br#"{"Animation":{"Clips":[{"AnimationName":"SpinZ64","AnimationLength":"0.5","Loop":"1","Controllers":[{"Controller":"hipControl","X":["D000000000000000003"],"Y":["D000000006666863F03"],"Z":["D000000000000000003"],"RotX":["D000000000000000003"],"RotY":["D000000000000000003"],"RotZ":["D000000000000000003"],"RotW":["D000000000000803F03"]},{"Controller":"chestControl","X":["D000000000000000003"],"Y":["D000000000AD7A33F03"],"Z":["D000000000000000003"],"RotX":["D000000000000000003"],"RotY":["D000000000000000003"],"RotZ":["D000000000000000003"],"RotW":["D000000000000803F03"]},{"Controller":"headControl","X":["D000000000000000003"],"Y":["D000000006666CE3F03"],"Z":["D000000000000000003"],"RotX":["D000000000000000003"],"RotY":["D000000000000000003"],"RotZ":["D000000000000000003"],"RotW":["D000000000000803F03"]}]}]}}"#;

        let meta_comp = miniz_oxide::deflate::compress_to_vec(meta, 6);
        let scene_comp = miniz_oxide::deflate::compress_to_vec(scene, 6);

        let mut zip = Vec::new();
        let mut cd = Vec::new();

        // Entry 0: meta.json with Bit-3 data descriptor (LFH flags=0x0008, LFH sizes=0, real sizes in CD)
        let off0 = zip.len() as u32;
        let name0 = b"meta.json";
        zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0x0008u16.to_le_bytes()); // Bit 3 data descriptor
        zip.extend_from_slice(&8u16.to_le_bytes()); // DEFLATE
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes()); // LFH comp_size = 0!
        zip.extend_from_slice(&0u32.to_le_bytes()); // LFH uncomp_size = 0!
        zip.extend_from_slice(&(name0.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(name0);
        zip.extend_from_slice(&meta_comp);
        // 16-byte data descriptor after compressed payload
        zip.extend_from_slice(&0x0807_4B50u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&(meta_comp.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(meta.len() as u32).to_le_bytes());

        cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0x0008u16.to_le_bytes());
        cd.extend_from_slice(&8u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&(meta_comp.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(name0.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&off0.to_le_bytes());
        cd.extend_from_slice(name0);

        // Entry 1: Saves/scene/t.json with SharpZipLib ZIP64 (0xFFFFFFFF sentinels + 20B tag 0x0001 extra)
        let off1 = zip.len() as u32;
        let name1 = b"Saves/scene/t.json";
        let mut z64_extra = Vec::new();
        z64_extra.extend_from_slice(&0x0001u16.to_le_bytes());
        z64_extra.extend_from_slice(&16u16.to_le_bytes());
        z64_extra.extend_from_slice(&(scene.len() as u64).to_le_bytes());
        z64_extra.extend_from_slice(&(scene_comp.len() as u64).to_le_bytes());

        zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        zip.extend_from_slice(&45u16.to_le_bytes());
        zip.extend_from_slice(&0x0800u16.to_le_bytes());
        zip.extend_from_slice(&8u16.to_le_bytes()); // DEFLATE
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // ZIP64 sentinel
        zip.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // ZIP64 sentinel
        zip.extend_from_slice(&(name1.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(z64_extra.len() as u16).to_le_bytes());
        zip.extend_from_slice(name1);
        zip.extend_from_slice(&z64_extra);
        zip.extend_from_slice(&scene_comp);

        cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        cd.extend_from_slice(&45u16.to_le_bytes());
        cd.extend_from_slice(&45u16.to_le_bytes());
        cd.extend_from_slice(&0x0800u16.to_le_bytes());
        cd.extend_from_slice(&8u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // ZIP64 sentinel!
        cd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // ZIP64 sentinel!
        cd.extend_from_slice(&(name1.len() as u16).to_le_bytes());
        cd.extend_from_slice(&(z64_extra.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&off1.to_le_bytes());
        cd.extend_from_slice(name1);
        cd.extend_from_slice(&z64_extra);

        let cd_off = zip.len() as u32;
        let cd_len = cd.len() as u32;
        zip.extend_from_slice(&cd);
        zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&2u16.to_le_bytes());
        zip.extend_from_slice(&2u16.to_le_bytes());
        zip.extend_from_slice(&cd_len.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());

        let arch = parse_vam_var_bytes(&zip, "fallback", zip.len() as u64, 1)
            .expect("ZIP64 + Bit-3 .var must parse cleanly");
        assert_eq!(arch.scene_title, "CuddleMocap - Zip64Dance");
        assert_eq!(arch.clips.len(), 1);
        assert_eq!(arch.clips[0].name, "SpinZ64");
    }

    #[test]
    fn corrupt_or_truncated_vama_is_rejected_cleanly() {
        assert!(VamaArchive::from_bytes(b"").is_err());
        assert!(VamaArchive::from_bytes(b"NOPE01234567890123456789").is_err());
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(&VAMA_MAGIC);
        bad_ver.extend_from_slice(&99u32.to_le_bytes());
        assert!(VamaArchive::from_bytes(&bad_ver).is_err());
        assert!(!VamaArchive::matches_source_stamp(&bad_ver, 0, 0));
    }

    fn gunzip_fixture(rel: &str) -> Option<Vec<u8>> {
        let path = if let Ok(dir) = std::env::var("VAM_FIXTURE_DIR") {
            alloc::format!("{dir}/{rel}")
        } else {
            alloc::format!("../inbox/bobinson-vam-anims/{rel}")
        };
        let gz = std::fs::read(&path).ok()?;
        if gz.len() < 18 || gz[0] != 0x1F || gz[1] != 0x8B || gz[2] != 8 {
            return None;
        }
        let flg = gz[3];
        let mut p = 10usize;
        if (flg & 0x04) != 0 {
            let xlen = u16::from_le_bytes([gz[p], gz[p + 1]]) as usize;
            p += 2 + xlen;
        }
        if (flg & 0x08) != 0 {
            while p < gz.len() && gz[p] != 0 { p += 1; }
            p += 1;
        }
        if (flg & 0x10) != 0 {
            while p < gz.len() && gz[p] != 0 { p += 1; }
            p += 1;
        }
        if (flg & 0x02) != 0 {
            p += 2;
        }
        let deflate_end = gz.len().saturating_sub(8);
        miniz_oxide::inflate::decompress_to_vec_with_limit(&gz[p..deflate_end], 256 * 1024 * 1024).ok()
    }

    #[test]
    fn real_scenes_extract_paired_actors_and_vama_v3_roundtrip() {
        if let Some(bytes) = gunzip_fixture("cyber-striptease/Saves/scene/CuddleMocap/012 Cyber Striptease.json.gz") {
            let arch = parse_vam_scene_json(&bytes, "012 Cyber Striptease", bytes.len() as u64, 123)
                .expect("parse 012 Cyber Striptease");
            assert_eq!(arch.clips.len(), 3);
            let c0 = &arch.clips[0];
            assert_eq!(c0.actor_name, "Girl");
            let partner = c0.partner.as_ref().expect("012 must extract Partner B (TheDUDE)");
            assert_eq!(partner.actor_name, "TheDUDE");
            let dist = crate::math3d::sqrt_f32(
                partner.rel_pos_r[0] * partner.rel_pos_r[0]
                    + partner.rel_pos_r[1] * partner.rel_pos_r[1],
            );
            assert!(
                dist > 1.2 && dist < 2.3,
                "expected ~1.74m separation between Girl and TheDUDE at t=0, got {dist:.3}m (rel={:?}, yaw={:.1}deg)",
                partner.rel_pos_r,
                partner.rel_yaw_rad.to_degrees()
            );
            // Cross-atom animated lKneeControl/rKneeControl merged onto TheDUDE's static seated pose!
            assert!(
                partner.clip.frames.len() > 1,
                "expected animated partner frames from cross-atom knee tracks, got {}",
                partner.clip.frames.len()
            );
            assert!(
                (partner.clip.ctrl_mask & VamCtrl::Hip.bit()) != 0
                    && (partner.clip.ctrl_mask & VamCtrl::LKnee.bit()) != 0
                    && (partner.clip.ctrl_mask & VamCtrl::RKnee.bit()) != 0,
                "partner ctrl_mask missing hip/knees: {:#x}",
                partner.clip.ctrl_mask
            );

            // Verify Partner B solves cleanly through full IK with zero NaNs & unit quaternions!
            let rig_b = crate::ik_solver::PedBindRig::default_humanoid();
            let sample_b = partner.clip.sample(10.0, Some(true));
            let solved_b = crate::ik_solver::solve_vam_frame(
                &partner.clip,
                &sample_b,
                &rig_b,
                crate::ik_solver::RootMotionMode::Full,
                false,
            );
            assert!(solved_b.root_delta.iter().all(|v| v.is_finite()));
            for b in 0..crate::ik_solver::NUM_CANON_BONES {
                if (solved_b.bone_mask & (1u64 << b)) != 0 {
                    let q = solved_b.local_rot[b];
                    let n = crate::math3d::sqrt_f32(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
                    assert!((n - 1.0).abs() < 1e-4, "012 partner bone {b} non-unit quat: {n}");
                }
            }
            println!(
                "[PAIRED PASS] 012-Cyber: {} + {} | rel=({:+.3},{:+.3})m dist={dist:.3}m yaw={:+.1}deg | B_ctrls={} B_frames={} | B_root_dz={:+.3}m",
                c0.actor_name,
                partner.actor_name,
                partner.rel_pos_r[0],
                partner.rel_pos_r[1],
                partner.rel_yaw_rad.to_degrees(),
                partner.clip.controller_count(),
                partner.clip.frames.len(),
                solved_b.root_delta[2],
            );

            // Verify ALL 3 segments of `012 Cyber Striptease` compose the exact 2-level Unity
            // hierarchy (`AtomRoot * TimelineControlLocal * BodyCtrl`), share ONE common floor
            // `min_foot_z`, match true scene-world geometry within < 1.5 cm on ALL axes, and
            // achieve < 1.5 cm vertical alignment between live Lucia & Jason rigs!
            let expected_segs: [([f32; 2], f32); 3] = [
                ([-0.180, -1.731], -7.0),   // Seg 1 (matches Pose.control (-0.164,-0.010,+0.029) & beta.2!)
                ([-0.027, 0.891], 155.6),   // Seg 2 (matches Pose.control (-0.150,+0.010,+0.840))
                ([0.345, 0.892], 137.6),    // Seg 3 (matches Pose.control (+0.004, 0.000,+1.030))
            ];

            // Construct exact live GTA VI Lucia (`pel=-0.03, ank=-0.92, span=0.89`) and
            // Jason (`pel=+0.06, ank=-0.90, span=0.96`) rigs!
            let mut rig_lucia = crate::ik_solver::PedBindRig::default_humanoid();
            let lucia_z_shift = -0.03 - rig_lucia.bind_pos[crate::ik_solver::B_PELVIS][2];
            for p in &mut rig_lucia.bind_pos { p[2] += lucia_z_shift; }
            rig_lucia.bind_pos[crate::ik_solver::B_L_FOOT][2] = -0.92;
            rig_lucia.bind_pos[crate::ik_solver::B_R_FOOT][2] = -0.92;
            rig_lucia.recompute_metrics();

            let mut rig_jason = crate::ik_solver::PedBindRig::default_humanoid();
            let jason_z_shift = 0.06 - rig_jason.bind_pos[crate::ik_solver::B_PELVIS][2];
            for p in &mut rig_jason.bind_pos { p[2] += jason_z_shift; }
            rig_jason.bind_pos[crate::ik_solver::B_L_FOOT][2] = -0.90;
            rig_jason.bind_pos[crate::ik_solver::B_R_FOOT][2] = -0.90;
            rig_jason.recompute_metrics();

            let paired_sz = crate::ik_solver::compute_paired_scale_z(&rig_lucia, &rig_jason);
            assert!(
                (paired_sz - 1.0).abs() < 0.02,
                "Lucia+Jason paired_scale_z should be ~1.00 (uncompressed 1:1 VaM meters), got {paired_sz:.3}"
            );
            // In GTA VI, Lucia (ankle=-0.92, 8cm sole) and Jason (ankle=-0.90, 10cm boots) already
            // stand on the same sole plane at equal entity Z, so base partner Z offset is 0.00m
            // (leaving only the 2cm sole-thickness difference in ankle_z).
            let ankle_dz = rig_lucia.ankle_z - rig_jason.ankle_z; // -0.02 m

            for (si, cl) in arch.clips.iter().enumerate() {
                let p = cl.partner.as_ref().expect("every 012 segment must pair with TheDUDE");
                // Shared floor plane must be bit-identical between Actor A & Partner B!
                assert!(
                    (cl.min_foot_z - p.clip.min_foot_z).abs() < 1e-6,
                    "Segment {} floor mismatch: A={} B={}",
                    si + 1,
                    cl.min_foot_z,
                    p.clip.min_foot_z
                );

                // Exact 2-level AtomRoot * Control * Body relative placement check!
                let (exp_rel, exp_yaw_deg) = expected_segs[si];
                let rel_err = crate::math3d::sqrt_f32(
                    (p.rel_pos_r[0] - exp_rel[0]).powi(2) + (p.rel_pos_r[1] - exp_rel[1]).powi(2),
                );
                let yaw_err = (p.rel_yaw_rad.to_degrees() - exp_yaw_deg).abs();
                assert!(
                    rel_err < 0.015 && yaw_err < 0.6,
                    "Segment {} alignment drift: got rel=({:+.3},{:+.3}) yaw={:+.1}deg, expected rel=({:+.3},{:+.3}) yaw={:+.1}deg",
                    si + 1,
                    p.rel_pos_r[0],
                    p.rel_pos_r[1],
                    p.rel_yaw_rad.to_degrees(),
                    exp_rel[0],
                    exp_rel[1],
                    exp_yaw_deg,
                );

                // Verify paired vertical alignment `< 1.5 cm` at key close-contact timestamp `t=185s`!
                let sa = cl.sample(185.0, Some(false));
                let sb = p.clip.sample(185.0, Some(false));
                let pa = crate::ik_solver::solve_vam_frame_full(
                    cl,
                    &sa,
                    &rig_lucia,
                    crate::ik_solver::RootMotionMode::Full,
                    false,
                    None,
                    185.0,
                    Some(paired_sz),
                );
                let pb = crate::ik_solver::solve_vam_frame_full(
                    &p.clip,
                    &sb,
                    &rig_jason,
                    crate::ik_solver::RootMotionMode::Full,
                    false,
                    None,
                    185.0,
                    Some(paired_sz),
                );
                // Verify Jason's seated feet stay FLAT (never pitched ~72 deg down into the floor!).
                let j_lfoot_fwd = pb.world_delta[crate::ik_solver::B_L_FOOT].rotate([0.0, 1.0, 0.0]);
                let j_rfoot_fwd = pb.world_delta[crate::ik_solver::B_R_FOOT].rotate([0.0, 1.0, 0.0]);
                assert!(
                    j_lfoot_fwd[2].abs() < 0.45 && j_rfoot_fwd[2].abs() < 0.45,
                    "Segment {} Jason seated feet must stay flat (not pitched 72deg into floor!): L={j_lfoot_fwd:?} R={j_rfoot_fwd:?}",
                    si + 1
                );

                let lucia_world_hip_z = rig_lucia.pelvis_z + pa.root_delta[2];
                let jason_world_hip_z = ankle_dz + rig_jason.pelvis_z + pb.root_delta[2];
                let gta_dz = lucia_world_hip_z - jason_world_hip_z;
                let heel_a = crate::ik_solver::compute_clip_heel_lift_m(cl);
                let heel_b = crate::ik_solver::compute_clip_heel_lift_m(&p.clip);
                let vam_dz_scaled = ((sa.ctrls[VamCtrl::Hip as usize].pos_u[1] - heel_a)
                    - (sb.ctrls[VamCtrl::Hip as usize].pos_u[1] - heel_b))
                    * paired_sz;
                let vert_err = (gta_dz - vam_dz_scaled).abs();
                assert!(
                    vert_err < 0.015,
                    "Segment {} vertical mismatch: gta_dz={gta_dz:+.3}m vs scaled_vam_dz={vam_dz_scaled:+.3}m (err={vert_err:.4}m)",
                    si + 1
                );

                // Verify Girl's closest hip approach to TheDUDE in shared world space!
                let mut min_dist = f32::MAX;
                let q_unyaw = Quat::from_rot_z(-cl.anchor_yaw_rad);
                for fi in (0..cl.frames.len()).step_by(5) {
                    let sf = cl.sample(fi as f32 / cl.fps, Some(false));
                    let hp = sf.ctrls[VamCtrl::Hip as usize];
                    if hp.present {
                        let hr = unity_pos_to_rage(hp.pos_u);
                        let rel_xy = q_unyaw.rotate([hr[0] - cl.anchor_hip_r[0], hr[1] - cl.anchor_hip_r[1], 0.0]);
                        let dx = rel_xy[0] - p.rel_pos_r[0];
                        let dy = rel_xy[1] - p.rel_pos_r[1];
                        let dd = crate::math3d::sqrt_f32(dx * dx + dy * dy);
                        if dd < min_dist { min_dist = dd; }
                    }
                }
                let t0_dist = crate::math3d::sqrt_f32(
                    p.rel_pos_r[0] * p.rel_pos_r[0] + p.rel_pos_r[1] * p.rel_pos_r[1],
                );
                println!(
                    "[PAIRED SEG {}] 012 {}/{}: rel=({:+.3},{:+.3})m dist0={t0_dist:.3}m yaw={:+.1}deg | min_hip_dist={min_dist:.3}m | vert_err={:.1}mm",
                    si + 1,
                    cl.segment,
                    cl.name,
                    p.rel_pos_r[0],
                    p.rel_pos_r[1],
                    p.rel_yaw_rad.to_degrees(),
                    vert_err * 1000.0,
                );
                assert!(
                    min_dist < 0.35,
                    "Segment {} ({}) failed to compose AtomRoot*Control — min_dist={min_dist:.3}m (expected < 0.35m)",
                    si + 1,
                    cl.name
                );
            }

            // Bit-exact VAMA v5 round-trip!
            let bin = arch.to_bytes();
            assert!(VamaArchive::matches_source_stamp(&bin, bytes.len() as u64, 123));
            let decoded = VamaArchive::from_bytes(&bin).expect("decode VAMA v3");
            assert_eq!(decoded.clips.len(), 3);
            let d_partner = decoded.clips[0].partner.as_ref().expect("decoded partner");
            assert_eq!(d_partner.actor_name, "TheDUDE");
            assert!((d_partner.rel_pos_r[0] - partner.rel_pos_r[0]).abs() < 1e-6);
            assert!((d_partner.rel_pos_r[1] - partner.rel_pos_r[1]).abs() < 1e-6);
            assert!((d_partner.rel_yaw_rad - partner.rel_yaw_rad).abs() < 1e-6);
            assert_eq!(d_partner.clip.frames.len(), partner.clip.frames.len());
        }

        if let Some(bytes) = gunzip_fixture("confident-part3/Saves/scene/CuddleMocap/049 Confident - Part 3.json.gz") {
            let arch = parse_vam_scene_json(&bytes, "049 Confident - Part 3", bytes.len() as u64, 456)
                .expect("parse 049 Confident - Part 3");
            assert_eq!(arch.clips.len(), 3);
            let c0 = &arch.clips[0];
            assert_eq!(c0.actor_name, "Girl");
            let partner = c0.partner.as_ref().expect("049 must extract Partner B (TheDUDE)");
            assert_eq!(partner.actor_name, "TheDUDE");
            // Pure static partner pose bakes to a compact 1-frame clip!
            assert_eq!(
                partner.clip.frames.len(),
                1,
                "static partner in 049 should bake to 1 compact frame"
            );
            let dist = crate::math3d::sqrt_f32(
                partner.rel_pos_r[0] * partner.rel_pos_r[0]
                    + partner.rel_pos_r[1] * partner.rel_pos_r[1],
            );
            assert!(
                dist > 0.8 && dist < 3.0,
                "expected seated watching distance in 049, got {dist:.3}m (rel={:?}, yaw={:.1}deg)",
                partner.rel_pos_r,
                partner.rel_yaw_rad.to_degrees()
            );

            let rig_b = crate::ik_solver::PedBindRig::default_humanoid();
            let sample_b = partner.clip.sample(0.0, Some(true));
            let solved_b = crate::ik_solver::solve_vam_frame(
                &partner.clip,
                &sample_b,
                &rig_b,
                crate::ik_solver::RootMotionMode::Full,
                false,
            );
            assert!(solved_b.root_delta.iter().all(|v| v.is_finite()));
            println!(
                "[PAIRED PASS] 049-Confident: {} + {} | rel=({:+.3},{:+.3})m dist={dist:.3}m yaw={:+.1}deg | B_ctrls={} B_frames={} | B_root_dz={:+.3}m",
                c0.actor_name,
                partner.actor_name,
                partner.rel_pos_r[0],
                partner.rel_pos_r[1],
                partner.rel_yaw_rad.to_degrees(),
                partner.clip.controller_count(),
                partner.clip.frames.len(),
                solved_b.root_delta[2],
            );

            let bin = arch.to_bytes();
            let decoded = VamaArchive::from_bytes(&bin).expect("decode 049 VAMA v3");
            assert_eq!(
                decoded.clips[0].partner.as_ref().unwrap().clip.frames.len(),
                1
            );
        }
    }
}
