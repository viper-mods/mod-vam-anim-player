//! VaM Animation Player (`viper_vam_anim_player`): plays Virt-A-Mate (VaM)
//! `AcidBubbles.Timeline` animations (`.var` / `.json`) directly on GTA VI peds
//! (both vanilla peds and VaM body packs, solo or 2-person paired scenes) via pre-expression
//! RAGE 9 `crFrame` injection (`crExpressions::ProcessAll` @ `0x0011_B580`), pre-FK `frame_data`
//! injection (`0x04DA_5740`), live ped-adaptive zero-snap orthonormal 2-bone limb IK, 30-bone
//! finger retargeting, native FaceEngine expressions, strand-hair sync, and `.vama` binary caching.

#![cfg_attr(not(test), no_std)]
#![cfg_attr(test, allow(dead_code))]

extern crate alloc;

mod fs_scan;
mod ik_solver;
mod math3d;
mod rage_anim;
mod unity_voice;
mod vam_audio;
mod vam_parser;

use alloc::format;
#[cfg(not(test))]
use alloc::rc::Rc;
use alloc::string::String;
#[cfg(not(test))]
use alloc::vec;
use alloc::vec::Vec;
#[cfg(not(test))]
use core::cell::RefCell;

#[cfg(not(test))]
use viper::controls;
#[cfg(not(test))]
use viper::menu::{Event, Menu, MenuHandler, Page, Row};
#[cfg(not(test))]
use viper::{Args as BusArgs, Flow, Game, Key, Mod, Ped, Result, ScriptHandle, TaskId, Vec3};
#[cfg(test)]
use viper::TaskId;
#[cfg(not(test))]
use viper_rt::command::{self, Args, Handle};
#[cfg(not(test))]
use viper_rt::engine::rd;
#[cfg(not(test))]
use viper_rt::link::game_addr;
#[cfg(not(test))]
use viper_rt::sys;

use crate::fs_scan::{cache_path_for, ScannedFile};
use crate::ik_solver::{PedBindRig, RootMotionMode};
#[cfg(not(test))]
use crate::math3d::abs_f32;
use crate::math3d::{smoothstep01, sqrt_f32, Quat};
#[cfg(not(test))]
use crate::rage_anim::HookState;
use crate::rage_anim::AnimHookDiagnostics;
use crate::vam_audio::{VamMoanEngineMode, VamMoanPackSettings};
use crate::vam_parser::{VamaArchive, VamaClip};

#[cfg(not(test))]
viper::register!(register);

const MOD_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Playback tick cadence (~60 Hz on script thread; worker threads read lock-free snapshots).
const TICK_MS: u64 = 16;
const MENU_REFRESH_MS: u64 = 250;
/// Grace window after pressing Play so holding controller `A` (`INPUT_JUMP`) or `Enter` never
/// immediately triggers `Cancel on Move` on tick 1!
const CANCEL_GRACE_MS: u64 = 600;
/// Debounce window (ms) after `am:wardrobe_changed` / `mr:body_pack_changed` before atomically
/// rebinding the ped's rebuilt `crSkeleton` mid-animation.
const WARDROBE_REBIND_DEBOUNCE_MS: u64 = 250;
#[cfg(not(test))]
const SILENT_REBIND_DEBOUNCE_MS: u64 = 100;
#[cfg(not(test))]
const REBIND_RETRY_MS: u64 = 50;
const MAX_SOURCE_READ_BYTES: usize = 320 * 1024 * 1024;
const DEFAULT_BLEND_MS: u32 = 250;

const SPEED_PRESETS: &[f32] = &[0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00];
const SPACING_PRESETS: &[f32] = &[-0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20];
const DEFAULT_SPACING_IDX: usize = 4; // 0.00 m
const HEIGHT_PRESETS: &[f32] = &[-0.16, -0.12, -0.08, -0.04, -0.02, 0.00, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16];
const DEFAULT_HEIGHT_IDX: usize = 5; // 0.00 m
const HAND_MARGIN_PRESETS_MM: &[i32] = &[0, 10, 15, 25, 35, 50];
const DEFAULT_HAND_MARGIN_IDX: usize = 2; // +1.5 cm
const VOLUME_PRESETS_PCT: &[u32] = &[0, 20, 40, 60, 70, 85, 100];
const DEFAULT_MUSIC_VOL_IDX: usize = 4; // 70%
#[cfg(not(test))]
const PITCH_PRESETS_PCT: &[u32] = &[75, 85, 90, 95, 100, 105, 110, 115, 125, 130];
#[cfg(not(test))]
const CADENCE_PRESETS_MS: &[u32] = &[600, 900, 1200, 1400, 1800, 2400, 3200];

// Persistent store keys
const K_PLAYBACK_MODE: &str = "vam_anim.playback_mode";
const K_TARGET: &str = "vam_anim.target";
const K_PARTNER_MODE: &str = "vam_anim.partner_mode";
const K_SWAP_ROLES: &str = "vam_anim.swap_roles";
const K_SPACING_IDX: &str = "vam_anim.spacing_idx";
const K_HEIGHT_IDX: &str = "vam_anim.height_idx";
const K_PARTNER_ERECTION: &str = "vam_anim.partner_erection";
const K_LOOP: &str = "vam_anim.loop";
const K_SPEED_IDX: &str = "vam_anim.speed_idx";
const K_ROOT_MOTION: &str = "vam_anim.root_motion";
const K_FACIAL: &str = "vam_anim.facial";
const K_HAND_CLEARANCE: &str = "vam_anim.hand_clearance";
const K_PARTNER_CLEARANCE: &str = "vam_anim.partner_clearance";
const K_HAND_MARGIN_IDX: &str = "vam_anim.hand_margin_idx";
const K_MUSIC_ENABLED: &str = "vam_anim.music_enabled";
const K_MUSIC_VOL_IDX: &str = "vam_anim.music_vol_idx";
const K_VM_ENGINE: &str = "vam_anim.vm_engine";
const K_SCENE_DRIVEN_VAMMOAN: &str = "vam_anim.scene_driven_vammoan";
const K_VISF_VAMMOAN: &str = "vam_anim.visf_vammoan";
const K_LIPSYNC: &str = "vam_anim.lipsync";
const K_AUDIO_HUD: &str = "vam_anim.audio_hud";
const K_CANCEL_MOVE: &str = "vam_anim.cancel_move";

// Menu page IDs
const PAGE_MAIN: u32 = 0;
const PAGE_FILES: u32 = 1;
const PAGE_CLIPS: u32 = 2;
const PAGE_VM1: u32 = 3;
const PAGE_VM2: u32 = 4;

// Main page row indices
const ROW_BROWSE: usize = 0;
const ROW_PLAY_STOP: usize = 1;
const ROW_PLAYBACK_MODE: usize = 2;
const ROW_TARGET: usize = 3;
const ROW_SWAP_ROLES: usize = 4;
const ROW_SPACING: usize = 5;
const ROW_HEIGHT: usize = 6;
const ROW_PARTNER_ERECTION: usize = 7;
const ROW_LOOP: usize = 8;
const ROW_SPEED: usize = 9;
const ROW_ROOT_MOTION: usize = 10;
const ROW_FACIAL: usize = 11;
const ROW_HAND_CLEARANCE: usize = 12;
const ROW_PARTNER_CLEARANCE: usize = 13;
const ROW_HAND_MARGIN: usize = 14;
const ROW_MUSIC_ENABLED: usize = 15;
const ROW_MUSIC_VOL: usize = 16;
const ROW_VM_ENGINE: usize = 17;
const ROW_SCENE_DRIVEN_VAMMOAN: usize = 18;
const ROW_VISF_VAMMOAN: usize = 19;
const ROW_LIPSYNC: usize = 20;
const ROW_AUDIO_HUD: usize = 21;
const ROW_VM1_SETTINGS: usize = 22;
const ROW_VM2_SETTINGS: usize = 23;
const ROW_CANCEL_MOVE: usize = 24;
const ROW_RESCAN: usize = 25;
const ROW_DIAGNOSTICS: usize = 26;

// VAMMoan 1 / VAMMoan 2 Settings submenu row indices
#[cfg(not(test))]
const VM_ROW_PERSONA: usize = 0;
#[cfg(not(test))]
const VM_ROW_VOLUME: usize = 1;
#[cfg(not(test))]
const VM_ROW_PITCH: usize = 2;
#[cfg(not(test))]
const VM_ROW_BREATHING: usize = 3;
#[cfg(not(test))]
const VM_ROW_BREATHING_VOL: usize = 4;
#[cfg(not(test))]
const VM_ROW_BLOWJOB: usize = 5;
#[cfg(not(test))]
const VM_ROW_INT_MIN: usize = 6;
#[cfg(not(test))]
const VM_ROW_INT_MAX: usize = 7;
#[cfg(not(test))]
const VM_ROW_CADENCE: usize = 8;
#[cfg(not(test))]
const VM_ROW_ORGASM: usize = 9;
#[cfg(not(test))]
const VM_ROW_SQUISH: usize = 10;
#[cfg(not(test))]
const VM_ROW_SQUISH_VOL: usize = 11;

/// Repeat / playlist progression mode for VaM `.var` archives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepeatMode {
    /// Repeat the active clip seamlessly.
    LoopClip,
    /// Auto-advance through every clip in the current `.var` archive (`0 -> 1 -> ... -> N-1`)
    /// preserving the exact paired partner & anchor across segments!
    Sequential,
    /// Play the active clip once and smoothly blend out.
    PlayOnce,
}

impl RepeatMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::LoopClip => "Loop Clip",
            Self::Sequential => "Sequential (.var)",
            Self::PlayOnce => "Play Once",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LoopClip => "loop",
            Self::Sequential => "sequential",
            Self::PlayOnce => "once",
        }
    }

    pub const fn is_loop_clip(self) -> bool {
        matches!(self, Self::LoopClip)
    }

    pub const fn cycled(self) -> Self {
        match self {
            Self::LoopClip => Self::Sequential,
            Self::Sequential => Self::PlayOnce,
            Self::PlayOnce => Self::LoopClip,
        }
    }

    pub fn parse(s: &str) -> Self {
        if s.eq_ignore_ascii_case("sequential")
            || s.eq_ignore_ascii_case("playlist")
            || s.eq_ignore_ascii_case("next")
        {
            Self::Sequential
        } else if s.eq_ignore_ascii_case("once")
            || s.eq_ignore_ascii_case("false")
            || s.eq_ignore_ascii_case("off")
        {
            Self::PlayOnce
        } else {
            Self::LoopClip
        }
    }
}

/// Returns the next clip index when `mode == RepeatMode::Sequential` and more clips remain in the
/// active `.var` archive.
#[inline]
pub const fn next_sequential_clip(
    mode: RepeatMode,
    cur_clip_idx: usize,
    total_clips: usize,
) -> Option<usize> {
    if matches!(mode, RepeatMode::Sequential) && cur_clip_idx + 1 < total_clips {
        Some(cur_clip_idx + 1)
    } else {
        None
    }
}

/// Watches GTA VI's `GET_GAME_TIMER` (which freezes whenever the Pause Menu, Map, or loading
/// screen is open) against monotonic wall-clock `now_us` so audio & timeline pause and resume in
/// bit-exact sync!
#[derive(Clone, Copy, Debug, Default)]
pub struct GamePauseWatch {
    last_game_ms: Option<u32>,
    still_since_us: u64,
}

/// Pause threshold (120 ms of frozen `GET_GAME_TIMER` -> instant pause, zero false positives >= 10 FPS).
pub const PAUSE_FREEZE_THRESHOLD_US: u64 = 120_000;

impl GamePauseWatch {
    pub const fn new() -> Self {
        Self {
            last_game_ms: None,
            still_since_us: 0,
        }
    }

    /// Feeds `(game_timer_ms, wall_now_us)` and returns `true` while GTA VI is paused.
    pub fn update(&mut self, game_ms: u32, now_us: u64) -> bool {
        if self.last_game_ms != Some(game_ms) {
            self.last_game_ms = Some(game_ms);
            self.still_since_us = now_us;
            return false;
        }
        now_us.saturating_sub(self.still_since_us) >= PAUSE_FREEZE_THRESHOLD_US
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaybackMode {
    Solo,
    Paired,
}

impl PlaybackMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Solo => "Solo",
            Self::Paired => "Paired (2-Person)",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Solo => "solo",
            Self::Paired => "paired",
        }
    }

    pub fn parse(s: &str) -> Self {
        if s.eq_ignore_ascii_case("paired") || s.eq_ignore_ascii_case("2p") || s.eq_ignore_ascii_case("true") {
            Self::Paired
        } else {
            Self::Solo
        }
    }

    pub const fn toggled(self) -> Self {
        match self {
            Self::Solo => Self::Paired,
            Self::Paired => Self::Solo,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetMode {
    Player,
    NearestNpc,
}

impl TargetMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Player => "Player",
            Self::NearestNpc => "Nearest NPC",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Player => "player",
            Self::NearestNpc => "nearest_npc",
        }
    }

    pub fn parse(s: &str) -> Self {
        if s.eq_ignore_ascii_case("nearest_npc") || s.eq_ignore_ascii_case("npc") {
            Self::NearestNpc
        } else {
            Self::Player
        }
    }

    pub const fn toggled(self) -> Self {
        match self {
            Self::Player => Self::NearestNpc,
            Self::NearestNpc => Self::Player,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartnerMode {
    Auto,
    NearestNpc,
}

impl PartnerMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Companion/Nearest)",
            Self::NearestNpc => "Nearest NPC",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::NearestNpc => "nearest_npc",
        }
    }

    pub fn parse(s: &str) -> Self {
        if s.eq_ignore_ascii_case("nearest_npc") || s.eq_ignore_ascii_case("npc") {
            Self::NearestNpc
        } else {
            Self::Auto
        }
    }

    pub const fn toggled(self) -> Self {
        match self {
            Self::Auto => Self::NearestNpc,
            Self::NearestNpc => Self::Auto,
        }
    }
}

/// Wraps an angle in radians into `(-PI, PI]`.
#[inline]
pub fn wrap_angle_rad(mut a: f32) -> f32 {
    const PI: f32 = core::f32::consts::PI;
    const TAU: f32 = core::f32::consts::TAU;
    if !a.is_finite() {
        return 0.0;
    }
    while a > PI {
        a -= TAU;
    }
    while a <= -PI {
        a += TAU;
    }
    a
}

/// Computes the exact `(p1 - p0)` vector in Actor 0's local frame (including spacing nudge and
/// signed `partner_z_offset`) for cross-slot paired body-surface collider transformation!
pub fn compute_effective_rel_a_to_b(
    rel_pos_r: [f32; 3],
    spacing_nudge_m: f32,
    partner_z_offset: f32,
    swap_roles: bool,
) -> [f32; 3] {
    let rx = if rel_pos_r[0].is_finite() { rel_pos_r[0] } else { 0.0 };
    let ry = if rel_pos_r[1].is_finite() { rel_pos_r[1] } else { 0.0 };
    let dist = sqrt_f32(rx * rx + ry * ry);
    let nudge = if spacing_nudge_m.is_finite() {
        spacing_nudge_m.clamp(-0.50, 0.50)
    } else {
        0.0
    };
    let (eff_rx, eff_ry) = if dist > 1e-3 {
        let new_dist = (dist + nudge).max(0.05_f32.min(dist));
        let s = new_dist / dist;
        (rx * s, ry * s)
    } else {
        (0.0, nudge)
    };
    let z = if partner_z_offset.is_finite() {
        if swap_roles { -partner_z_offset } else { partner_z_offset }
    } else {
        0.0
    };
    [eff_rx, eff_ry, z]
}

/// Computes synchronized world-space placement `(actor0_pos, actor0_hdg_rad, actor1_pos, actor1_hdg_rad)`
/// for a 2-person VaM scene anchored at the player's `(anchor_pos, anchor_heading_rad)`.
///
/// - GTA VI heading convention: `0 = +Y` (North), `+PI/2 = -X` (West), matching RAGE 9 Z-up
///   `Quat::from_rot_z(heading_rad)` (`+X` Right, `+Y` Forward).
/// - When `!swap_roles`: Player is Actor 0 (stays anchored at `anchor_pos`, `anchor_heading_rad`),
///   Partner is Actor 1 positioned at `anchor_pos + rot_z(hdg0) * eff_rel`.
/// - When `swap_roles`: Player stays anchored as Actor 1 (`anchor_pos`, `anchor_heading_rad`),
///   Partner is positioned as Actor 0 at the exact inverse transform so `(Actor 0 -> Actor 1)` in
///   Actor 0's local frame is **bit-exact invariant** under role swaps!
/// - `spacing_nudge_m` nudges separation along the horizontal unit vector from Actor 0 to Actor 1
///   (default `+Y` if coincident).
pub fn compute_paired_world_placement(
    anchor_pos: [f32; 3],
    anchor_heading_rad: f32,
    rel_pos_r: [f32; 3],
    rel_yaw_rad: f32,
    swap_roles: bool,
    spacing_nudge_m: f32,
) -> ([f32; 3], f32, [f32; 3], f32) {
    let rx = if rel_pos_r[0].is_finite() { rel_pos_r[0] } else { 0.0 };
    let ry = if rel_pos_r[1].is_finite() { rel_pos_r[1] } else { 0.0 };
    let dist = sqrt_f32(rx * rx + ry * ry);
    let nudge = if spacing_nudge_m.is_finite() {
        spacing_nudge_m.clamp(-0.50, 0.50)
    } else {
        0.0
    };
    let (eff_rx, eff_ry) = if dist > 1e-3 {
        let new_dist = (dist + nudge).max(0.05_f32.min(dist));
        let s = new_dist / dist;
        (rx * s, ry * s)
    } else {
        (0.0, nudge)
    };

    let h_anchor = wrap_angle_rad(anchor_heading_rad);
    if !swap_roles {
        let h0 = h_anchor;
        let h1 = wrap_angle_rad(h0 + rel_yaw_rad);
        let d_world = Quat::from_rot_z(h0).rotate([eff_rx, eff_ry, 0.0]);
        let p0 = anchor_pos;
        let p1 = [
            anchor_pos[0] + d_world[0],
            anchor_pos[1] + d_world[1],
            anchor_pos[2],
        ];
        (p0, h0, p1, h1)
    } else {
        let h1 = h_anchor;
        let h0 = wrap_angle_rad(h1 - rel_yaw_rad);
        let d_world = Quat::from_rot_z(h0).rotate([eff_rx, eff_ry, 0.0]);
        let p1 = anchor_pos;
        let p0 = [
            anchor_pos[0] - d_world[0],
            anchor_pos[1] - d_world[1],
            anchor_pos[2],
        ];
        (p0, h0, p1, h1)
    }
}

/// Maximum allowed world-space drift (meters) before Paired playback automatically re-pins a
/// displaced ped back onto its shared anchor (blocks phone scripts / physics bumps from breaking
/// paired alignment!).
pub const PAIRED_MAX_DRIFT_M: f32 = 0.05;

/// Phone-open controls suppressed via `controls::disable` (`disableRelatedActions = false`)
/// during active playback on the Player ped so pressing `Up` arrow (e.g. for `spicy_manager`'s
/// `align_up` nudge!) never opens GTA VI's phone while keeping `INPUT_PHONE_CANCEL` enabled so
/// an already-open phone can always close cleanly!
#[cfg(not(test))]
const CTRL_PHONE_UP: controls::Control = controls::Control::named("INPUT_PHONE_UP");
#[cfg(not(test))]
const CTRL_CELLPHONE_UP: controls::Control = controls::Control::named("INPUT_CELLPHONE_UP");

/// Pure helper returning `true` when `actual` has drifted farther than `max_drift_m` from
/// `expected` in 3D world space (ignores non-finite inputs safely).
#[inline]
pub fn paired_anchor_drift_exceeds(actual: [f32; 3], expected: [f32; 3], max_drift_m: f32) -> bool {
    if !actual[0].is_finite()
        || !actual[1].is_finite()
        || !actual[2].is_finite()
        || !expected[0].is_finite()
        || !expected[1].is_finite()
        || !expected[2].is_finite()
        || !max_drift_m.is_finite()
    {
        return false;
    }
    let dx = actual[0] - expected[0];
    let dy = actual[1] - expected[1];
    let dz = actual[2] - expected[2];
    let thresh = max_drift_m.max(0.0);
    dx * dx + dy * dy + dz * dz > thresh * thresh
}

/// Computes the vertical teleport Z offset applied to the non-player Partner NPC:
/// In GTA VI, Lucia (`ankle_z=-0.92`, 8 cm sole) and Jason (`ankle_z=-0.90`, 10 cm boots)
/// ALREADY share the same sole/ground plane at equal entity-origin Z (`0.00 m` base — never
/// pushing Jason -2 cm into the pavement!), plus any user-chosen `Partner Height` fine-tune.
pub fn compute_partner_z_offset(user_height_m: f32) -> f32 {
    if user_height_m.is_finite() {
        user_height_m.clamp(-0.30, 0.30)
    } else {
        0.0
    }
}

/// Schedules debounced mid-animation rebind(s) on `am:wardrobe_changed` / `mr:body_pack_changed`.
/// Returns `[pause_slot0, pause_slot1]` indicating which active slot(s) must pause immediately!
pub fn schedule_wardrobe_rebind(
    slot_rebind_after_ms: &mut [u64; 2],
    slot0_ped: usize,
    slot1_ped: usize,
    paired: bool,
    ped_addr: usize,
    now_ms: u64,
) -> [bool; 2] {
    let mut hit = [false; 2];
    if slot0_ped != 0 && (ped_addr == 0 || ped_addr == slot0_ped) {
        slot_rebind_after_ms[0] = now_ms.saturating_add(WARDROBE_REBIND_DEBOUNCE_MS);
        hit[0] = true;
    }
    if paired && slot1_ped != 0 && (ped_addr == 0 || ped_addr == slot1_ped) {
        slot_rebind_after_ms[1] = now_ms.saturating_add(WARDROBE_REBIND_DEBOUNCE_MS);
        hit[1] = true;
    }
    hit
}

/// Live GTA VI 64-bit archetype hashes for Jason (`LEAD_MAN`) & Lucia (`LEAD_WOMAN`).
const HASH_LEAD_MAN: u64 = 0x16B4_57A4_49D2_42C3;
const HASH_LEAD_WOMAN: u64 = 0x6B13_B6B4_3F95_9856;

/// Returns `true` for known male protagonist / companion model hashes.
pub const fn is_male_model_hash(hash: u64) -> bool {
    matches!(
        hash,
        HASH_LEAD_MAN
            | 0x072B_3FF4 // player_jason
            | 0x257E_5BAC // jason
            | 0x4E87_39CA // cs_jason
            | 0x6280_1F3A // ig_jason
    )
}

/// Returns `true` for known female protagonist / companion model hashes.
pub const fn is_female_model_hash(hash: u64) -> bool {
    matches!(
        hash,
        HASH_LEAD_WOMAN
            | 0xD058_819F // player_lucia
            | 0x2FE5_AF54 // lucia
            | 0x23C7_4B3D // cs_lucia
            | 0xC61D_E9D2 // ig_lucia
    )
}

/// Returns `true` for GTA VI Story Companion ped model hashes (Jason / Lucia variants).
pub const fn is_companion_model_hash(hash: u64) -> bool {
    is_male_model_hash(hash) || is_female_model_hash(hash)
}

/// Heuristic fallback for generic NPCs when classifying male actor role from VaM atom name.
pub fn is_male_actor_name(name: &str) -> bool {
    let lo = name.to_ascii_lowercase();
    lo.contains("dude")
        || lo.contains("male")
        || lo.contains("jason")
        || lo.contains("guy")
        || lo.contains("boy")
        || lo.contains("bbc")
        || contains_word(&lo, "man")
        || contains_word(&lo, "him")
}

/// Returns `true` if `haystack` (ASCII lowercase) contains `word` bounded by non-alphanumeric chars.
fn contains_word(haystack: &str, word: &str) -> bool {
    let hb = haystack.as_bytes();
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

/// Resolves `(actor0_ped, actor1_ped)` for the `"vam:scene_state"` VIper Bus event:
/// - Paired & one ped is male: `actor0_ped` is ALWAYS the male ped, `actor1_ped` the female/other!
/// - Solo: `(ped_a, 0)`.
/// - Same-sex / unknown: `(ped_a, ped_b)`.
pub const fn resolve_bus_actors(
    paired: bool,
    ped_a: usize,
    male_a: bool,
    ped_b: usize,
    male_b: bool,
) -> (usize, usize) {
    if !paired {
        return (ped_a, 0);
    }
    if male_b && !male_a {
        (ped_b, ped_a)
    } else {
        (ped_a, ped_b)
    }
}

/// Classifies a VaM scene/clip title into `(contact_mode, oral_role)` for `viper_spicy_manager`:
/// - `contact_mode`: `0=Auto`, `1=Foreplay`, `2=Oral`, `3=Vaginal`, `4=Anal`
/// - `oral_role`: `0=None`, `1=FemaleToMale`, `2=MaleToFemale`, `3=Mutual69`
pub fn classify_vam_scene_contact(scene_title: &str, clip_label: &str) -> (i64, i64) {
    let text = format!("{scene_title} {clip_label}").to_ascii_lowercase();

    // 4 = Anal (word-bounded so "final" / "canal" never false-triggers!)
    if contains_word(&text, "anal") || text.contains("buttsex") || text.contains("analsex") {
        return (4, 0);
    }

    // 2 = Oral (`oral_role`: 3=Mutual69, 2=MaleToFemale, 1=FemaleToMale)
    if contains_word(&text, "69")
        || text.contains("sixtynine")
        || text.contains("sixty-nine")
        || contains_word(&text, "oral")
        || text.contains("blowjob")
        || contains_word(&text, "bj")
        || text.contains("suck")
        || text.contains("deepthroat")
        || text.contains("cunnilingus")
        || text.contains("facefuck")
        || text.contains("throat")
    {
        let oral_role = if contains_word(&text, "69")
            || text.contains("sixtynine")
            || text.contains("sixty-nine")
        {
            3
        } else if contains_word(&text, "m2f") || text.contains("cunnilingus") {
            2
        } else {
            1
        };
        return (2, oral_role);
    }

    // 3 = Vaginal
    if text.contains("vaginal")
        || text.contains("cowgirl")
        || text.contains("missionary")
        || text.contains("doggy")
        || text.contains("penetration")
        || text.contains("creampie")
        || text.contains("fucking")
        || contains_word(&text, "fuck")
        || contains_word(&text, "sex")
        || contains_word(&text, "ride")
        || contains_word(&text, "riding")
    {
        return (3, 0);
    }

    // 1 = Foreplay (striptease, lap dance, dance, tease, handjob/titjob, cuddle)
    if text.contains("striptease")
        || text.contains("strip")
        || text.contains("dance")
        || contains_word(&text, "lap")
        || text.contains("tease")
        || text.contains("foreplay")
        || text.contains("handjob")
        || text.contains("titjob")
        || text.contains("boobjob")
        || text.contains("cuddle")
        || text.contains("confident")
        || text.contains("sensual")
    {
        return (1, 0);
    }

    (0, 0)
}

/// Dynamically classifies live `(contact_mode, oral_role)` for a Paired 2-Person VaM scene from
/// both actors' shared scene-world `hipControl` and `headControl` coordinates (RAGE 9 Z-up), with
/// hysteresis so multi-phase scenes like `012 Cyber Striptease` seamlessly transition:
/// - Foreplay (`mode=1`) while dancing at distance,
/// - **Vaginal (`mode=3, oral=0`)** during lap-dance / cowgirl contact (`d_hip < 0.38 m`),
/// - **Oral (`mode=2, oral=1 [FemaleToMale]`)** when the female's head moves right onto the
///   male's groin (`d_head < 0.42 m` and closer than hips by `> 0.05 m`), unlocking Spicy
///   Manager's `30 cm` wide-open `FaceEngine` oral wraparound + `35°` Penis Magnet!
pub fn classify_live_paired_contact(
    prev_mode: i64,
    static_mode: i64,
    static_oral: i64,
    female_hip_r: [f32; 3],
    female_head_r: Option<[f32; 3]>,
    male_hip_r: [f32; 3],
    male_fwd_r: [f32; 3],
) -> (i64, i64) {
    let dist3 = |a: [f32; 3], b: [f32; 3]| -> f32 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        sqrt_f32(dx * dx + dy * dy + dz * dz)
    };
    let male_groin = [
        male_hip_r[0] + male_fwd_r[0] * 0.18,
        male_hip_r[1] + male_fwd_r[1] * 0.18,
        male_hip_r[2] + male_fwd_r[2] * 0.18 + 0.04,
    ];
    let male_pel = [
        male_hip_r[0] + male_fwd_r[0] * 0.08,
        male_hip_r[1] + male_fwd_r[1] * 0.08,
        male_hip_r[2] + male_fwd_r[2] * 0.08,
    ];
    let d_head = female_head_r.map(|h| dist3(h, male_groin)).unwrap_or(f32::MAX);
    let d_hip = dist3(female_hip_r, male_pel);

    let oral_thresh = if prev_mode == 2 {
        0.62
    } else if prev_mode == 3 {
        0.36
    } else {
        0.45
    };
    let oral_margin = if prev_mode == 3 { 0.14 } else { 0.04 };
    let vag_thresh = if prev_mode == 3 { 0.58 } else { 0.43 };

    if d_head < oral_thresh && d_head + oral_margin < d_hip {
        return (2, 1);
    }
    if d_hip < vag_thresh {
        return (3, 0);
    }
    (static_mode, static_oral)
}

/// Verified RAGE 9 (`1.0.2.1`) entity freeze & collision natives (reused from `paired-anim-player`).
#[cfg(not(test))]
struct NativeSpec {
    hash: u64,
    fn_rva: u32,
    id_rva: u32,
}

#[cfg(not(test))]
impl NativeSpec {
    fn verify(&self) -> Option<usize> {
        let addr = game_addr(self.id_rva);
        let r = sys::query(addr)?;
        if !r.readable() || addr + 10 > r.base + r.size {
            return None;
        }
        let bytes: [u8; 10] = unsafe { rd(addr) };
        let mut expected = [0u8; 10];
        expected[0] = 0x48;
        expected[1] = 0xB9;
        expected[2..10].copy_from_slice(&self.hash.to_le_bytes());
        if bytes == expected {
            Some(game_addr(self.fn_rva))
        } else {
            None
        }
    }
}

#[cfg(not(test))]
const N_FREEZE_ENTITY_POSITION: NativeSpec = NativeSpec {
    hash: 0x294E_68AB_8261_0485,
    fn_rva: 0x03C0_8A00,
    id_rva: 0x03C0_8A4B,
};
#[cfg(not(test))]
const N_SET_ENTITY_COLLISION: NativeSpec = NativeSpec {
    hash: 0xF6BA_C473_0990_7DF6,
    fn_rva: 0x03C1_34D0,
    id_rva: 0x03C1_352B,
};

#[cfg(not(test))]
#[derive(Clone, Copy, Default)]
struct PairNatives {
    resolved: bool,
    freeze_pos: usize,
    set_collision: usize,
}

#[cfg(not(test))]
impl PairNatives {
    fn ensure_resolved(&mut self) {
        if self.resolved {
            return;
        }
        self.freeze_pos = N_FREEZE_ENTITY_POSITION.verify().unwrap_or(0);
        self.set_collision = N_SET_ENTITY_COLLISION.verify().unwrap_or(0);
        self.resolved = true;
        let ok = usize::from(self.freeze_pos != 0) + usize::from(self.set_collision != 0);
        viper::log!("vam-anim: resolved {ok}/2 paired entity natives (freeze/collision)");
    }

    fn freeze(&self, ent: Handle, on: bool) {
        if self.freeze_pos == 0 || ent.0[0] == 0 {
            return;
        }
        let mut a = Args::new();
        a.handle(ent);
        a.bool(on);
        unsafe { command::invoke(self.freeze_pos, &a, 0) };
    }

    fn set_collision(&self, ent: Handle, on: bool) {
        if self.set_collision == 0 || ent.0[0] == 0 {
            return;
        }
        let mut a = Args::new();
        a.handle(ent);
        a.bool(on);
        a.bool(true);
        a.bool(false);
        unsafe { command::invoke(self.set_collision, &a, 0) };
    }

    fn lock_ped(&self, ent: Handle) {
        self.set_collision(ent, false);
        self.freeze(ent, true);
    }

    fn unlock_ped(&self, ent: Handle) {
        self.freeze(ent, false);
        self.set_collision(ent, true);
    }
}

/// One logical archive entry discovered in `mods\vam_anims\`.
#[derive(Clone, Debug)]
struct LibrarySource {
    file: ScannedFile,
    /// `true` if this is a `.vama` directly OR a matching sibling `.vama` cache already exists.
    has_vama_cache: bool,
    cache_path: String,
    loaded: Option<VamaArchive>,
    last_error: Option<String>,
}

/// Groups scanned files into logical sources, folding sibling `.vama` caches onto their `.var`/`.json`.
fn build_library_sources(scanned: Vec<ScannedFile>) -> Vec<LibrarySource> {
    let mut vama_paths: Vec<String> = Vec::new();
    for f in &scanned {
        if f.ext == "vama" {
            vama_paths.push(f.path.to_ascii_lowercase());
        }
    }

    let mut claimed_vamas: Vec<String> = Vec::new();
    let mut sources: Vec<LibrarySource> = Vec::new();

    for f in &scanned {
        if f.ext == "var" || f.ext == "json" {
            let cp = cache_path_for(&f.path);
            let cp_lo = cp.to_ascii_lowercase();
            let has_cache = vama_paths.iter().any(|v| v == &cp_lo);
            if has_cache {
                claimed_vamas.push(cp_lo);
            }
            sources.push(LibrarySource {
                file: f.clone(),
                has_vama_cache: has_cache,
                cache_path: cp,
                loaded: None,
                last_error: None,
            });
        }
    }

    // Include standalone `.vama` files that have no sibling `.var` / `.json`.
    for f in scanned {
        if f.ext == "vama" {
            let lo = f.path.to_ascii_lowercase();
            if !claimed_vamas.iter().any(|c| c == &lo) {
                let cp = f.path.clone();
                sources.push(LibrarySource {
                    file: f,
                    has_vama_cache: true,
                    cache_path: cp,
                    loaded: None,
                    last_error: None,
                });
            }
        }
    }

    sources.sort_by(|a, b| {
        a.file
            .stem
            .to_ascii_lowercase()
            .cmp(&b.file.stem.to_ascii_lowercase())
    });
    sources
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlayPhase {
    #[allow(dead_code)]
    Idle,
    Active,
    BlendingOut,
}

struct ActivePlayback {
    source_idx: usize,
    clip_idx: usize,
    clip_label: String,
    stage_name: String,
    actors_label: String,
    paired_active: bool,
    swap_roles: bool,
    bus_actor0_ped: usize,
    bus_actor1_ped: usize,
    bus_static_contact_mode: i64,
    bus_static_oral_role: i64,
    bus_contact_mode: i64,
    bus_oral_role: i64,
    #[cfg(not(test))]
    actor_a_is_male: bool,
    #[cfg(not(test))]
    last_contact_eval_ms: u64,
    phase: PlayPhase,
    clip_time_sec: f32,
    elapsed_in_ms: u64,
    blend_out_start_ms: u64,
    blend_out_from_w: f32,
    last_tick_us: u64,
    target_mode: TargetMode,
    /// Slot 0 (Actor A) ped address & skeleton pointer.
    slot0_ped_addr: usize,
    slot0_skel_ptr: usize,
    slot0_rig: PedBindRig,
    /// Slot 1 (Partner B) ped address & skeleton pointer (`0` in Solo mode).
    slot1_ped_addr: usize,
    slot1_skel_ptr: usize,
    slot1_rig: PedBindRig,
    /// Anchor position & heading at playback start (used for live Partner Spacing nudge!).
    anchor_pos: [f32; 3],
    anchor_heading_rad: f32,
    partner_rel_pos_r: [f32; 3],
    partner_rel_yaw_rad: f32,
    /// Ankle-plane vertical Z offset applied to the non-player Partner NPC so both peds stand on
    /// the exact same world Z floor plane.
    partner_z_offset: f32,
    /// Per-slot debounced rebind deadline (`0` = live & bound, non-zero = paused awaiting rebuild).
    slot_rebind_after_ms: [u64; 2],
    /// Throttle timestamp for paired anchor re-pin diagnostics.
    #[cfg(not(test))]
    last_repin_log_ms: u64,
    /// Script handles locked (frozen + collision disabled) during Paired playback;
    /// unconditionally restored on stop/cancel/death/vehicle/unload!
    #[cfg(not(test))]
    locked_handles: [Option<ScriptHandle>; 2],
    #[cfg(not(test))]
    peds_unlocked: bool,
    /// Tracks GTA VI Pause Menu (`GET_GAME_TIMER` freeze) so audio & animation stay 100% synced!
    #[cfg(not(test))]
    pause_watch: GamePauseWatch,
    #[cfg(not(test))]
    game_paused: bool,
}

struct ModState {
    roots: Vec<String>,
    sources: Vec<LibrarySource>,
    browsing_source_idx: usize,
    last_selected_clip: Option<(usize, usize)>,
    playback: Option<ActivePlayback>,
    playback_mode: PlaybackMode,
    target_mode: TargetMode,
    partner_mode: PartnerMode,
    swap_roles: bool,
    spacing_idx: usize,
    height_idx: usize,
    partner_erection: bool,
    repeat_mode: RepeatMode,
    speed_idx: usize,
    root_motion: RootMotionMode,
    facial_enabled: bool,
    hand_clearance: bool,
    partner_clearance: bool,
    hand_margin_idx: usize,
    music_enabled: bool,
    music_vol_idx: usize,
    vm_engine: VamMoanEngineMode,
    scene_driven_vammoan: bool,
    visf_vammoan: bool,
    lipsync_enabled: bool,
    audio_hud_enabled: bool,
    #[cfg(not(test))]
    hud_visible_now: bool,
    #[cfg(not(test))]
    last_hud_ms: u64,
    vm_packs: [VamMoanPackSettings; 2],
    cancel_on_move: bool,
    blend_ms: u32,
    tick_task: Option<TaskId>,
    #[cfg(not(test))]
    spicy_audio_task: Option<TaskId>,
    last_menu_refresh_ms: u64,
    menu_open: bool,
    scanned_once: bool,
    #[cfg(not(test))]
    bus_state_active: bool,
    #[cfg(not(test))]
    pair_natives: PairNatives,
}

impl Default for ModState {
    fn default() -> Self {
        Self {
            roots: Vec::new(),
            sources: Vec::new(),
            browsing_source_idx: 0,
            last_selected_clip: None,
            playback: None,
            playback_mode: PlaybackMode::Solo,
            target_mode: TargetMode::Player,
            partner_mode: PartnerMode::Auto,
            swap_roles: false,
            spacing_idx: DEFAULT_SPACING_IDX,
            height_idx: DEFAULT_HEIGHT_IDX,
            partner_erection: true,
            repeat_mode: RepeatMode::LoopClip,
            speed_idx: 3, // 1.00x
            root_motion: RootMotionMode::InPlace,
            facial_enabled: true,
            hand_clearance: true,
            partner_clearance: true,
            hand_margin_idx: DEFAULT_HAND_MARGIN_IDX,
            music_enabled: true,
            music_vol_idx: DEFAULT_MUSIC_VOL_IDX,
            vm_engine: VamMoanEngineMode::AutoPreferV2,
            scene_driven_vammoan: true,
            visf_vammoan: true,
            lipsync_enabled: true,
            audio_hud_enabled: false,
            #[cfg(not(test))]
            hud_visible_now: false,
            #[cfg(not(test))]
            last_hud_ms: 0,
            vm_packs: [VamMoanPackSettings::default(), VamMoanPackSettings::default()],
            cancel_on_move: true,
            blend_ms: DEFAULT_BLEND_MS,
            tick_task: None,
            #[cfg(not(test))]
            spicy_audio_task: None,
            last_menu_refresh_ms: 0,
            menu_open: false,
            scanned_once: false,
            #[cfg(not(test))]
            bus_state_active: false,
            #[cfg(not(test))]
            pair_natives: PairNatives::default(),
        }
    }
}

impl ModState {
    #[inline]
    fn speed(&self) -> f32 {
        SPEED_PRESETS[self.speed_idx.min(SPEED_PRESETS.len() - 1)]
    }

    #[inline]
    fn spacing_m(&self) -> f32 {
        SPACING_PRESETS[self.spacing_idx.min(SPACING_PRESETS.len() - 1)]
    }

    #[inline]
    fn height_m(&self) -> f32 {
        HEIGHT_PRESETS[self.height_idx.min(HEIGHT_PRESETS.len() - 1)]
    }

    #[inline]
    fn hand_margin_mm(&self) -> i32 {
        HAND_MARGIN_PRESETS_MM[self.hand_margin_idx.min(HAND_MARGIN_PRESETS_MM.len() - 1)]
    }

    #[inline]
    fn music_vol_pct(&self) -> u32 {
        VOLUME_PRESETS_PCT[self.music_vol_idx.min(VOLUME_PRESETS_PCT.len() - 1)]
    }

    fn total_loaded_clips(&self) -> usize {
        self.sources
            .iter()
            .filter_map(|s| s.loaded.as_ref().map(|a| a.clips.len()))
            .sum()
    }

    fn rescan(&mut self) {
        let (roots, scanned) = fs_scan::scan_all_roots();
        self.roots = roots;
        self.sources = build_library_sources(scanned);
        self.scanned_once = true;
    }

    /// Loads (or returns cached) `VamaArchive` for `sources[idx]`, transparently reading or
    /// writing the sibling `.vama` binary cache.
    fn ensure_source_loaded(&mut self, idx: usize) -> core::result::Result<&VamaArchive, String> {
        if idx >= self.sources.len() {
            return Err(String::from("invalid archive index"));
        }
        if self.sources[idx].loaded.is_some() {
            return Ok(self.sources[idx].loaded.as_ref().unwrap());
        }
        let file = self.sources[idx].file.clone();
        let cache_path = self.sources[idx].cache_path.clone();

        // 1. Standalone `.vama`
        if file.ext == "vama" {
            let bytes = fs_scan::read_file_bytes(&file.path, MAX_SOURCE_READ_BYTES)
                .ok_or_else(|| format!("cannot read {}", file.file_name))?;
            let arch = VamaArchive::from_bytes(&bytes)?;
            self.sources[idx].loaded = Some(arch);
            self.sources[idx].last_error = None;
            return Ok(self.sources[idx].loaded.as_ref().unwrap());
        }

        // 2. Check sibling `.vama` cache validated by (size, mtime)
        if let Some(cache_bytes) = fs_scan::read_file_bytes(&cache_path, MAX_SOURCE_READ_BYTES) {
            if VamaArchive::matches_source_stamp(&cache_bytes, file.size, file.modified) {
                if let Ok(arch) = VamaArchive::from_bytes(&cache_bytes) {
                    #[cfg(not(test))]
                    viper::log!(
                        "vam-anim: loaded {} ({} clips) from .vama cache ({} KB)",
                        file.file_name,
                        arch.clips.len(),
                        cache_bytes.len() / 1024
                    );
                    self.sources[idx].has_vama_cache = true;
                    self.sources[idx].loaded = Some(arch);
                    self.sources[idx].last_error = None;
                    return Ok(self.sources[idx].loaded.as_ref().unwrap());
                }
            }
        }

        // 3. Stream-parse source `.var` or `.json` and write `.vama` cache atomically
        let src_bytes = fs_scan::read_file_bytes(&file.path, MAX_SOURCE_READ_BYTES)
            .ok_or_else(|| format!("cannot read {}", file.file_name))?;
        let parsed = if file.ext == "var" {
            vam_parser::parse_vam_var_bytes(&src_bytes, &file.stem, file.size, file.modified)
        } else {
            vam_parser::parse_vam_scene_json(&src_bytes, &file.stem, file.size, file.modified)
        };
        match parsed {
            Ok(arch) => {
                let vama_bytes = arch.to_bytes();
                let wrote = fs_scan::write_file_bytes(&cache_path, &vama_bytes);
                #[cfg(not(test))]
                viper::log!(
                    "vam-anim: parsed {} ({} clips) -> cached .vama ({} KB, saved={})",
                    file.file_name,
                    arch.clips.len(),
                    vama_bytes.len() / 1024,
                    wrote
                );
                self.sources[idx].has_vama_cache = wrote;
                self.sources[idx].loaded = Some(arch);
                self.sources[idx].last_error = None;
                Ok(self.sources[idx].loaded.as_ref().unwrap())
            }
            Err(e) => {
                self.sources[idx].last_error = Some(e.clone());
                Err(e)
            }
        }
    }

    fn active_clip(&self) -> Option<&VamaClip> {
        let pb = self.playback.as_ref()?;
        self.sources
            .get(pb.source_idx)?
            .loaded
            .as_ref()?
            .clips
            .get(pb.clip_idx)
    }
}

/// Formats seconds as `MM:SS`.
pub fn format_mmss(sec: f32) -> String {
    let s = if sec.is_finite() && sec > 0.0 { sec as u32 } else { 0 };
    format!("{:02}:{:02}", s / 60, s % 60)
}

/// Computes smooth blend weight for fade-in and fade-out transitions.
pub(crate) fn compute_blend_weight(
    phase: PlayPhase,
    elapsed_in_ms: u64,
    blend_out_elapsed_ms: u64,
    blend_out_from_w: f32,
    blend_ms: u32,
) -> f32 {
    let bms = (blend_ms.max(16)) as f32;
    match phase {
        PlayPhase::Idle => 0.0,
        PlayPhase::Active => smoothstep01((elapsed_in_ms as f32) / bms),
        PlayPhase::BlendingOut => {
            let u = 1.0 - smoothstep01((blend_out_elapsed_ms as f32) / bms);
            (blend_out_from_w * u).clamp(0.0, 1.0)
        }
    }
}

fn format_diag_detail(d: &AnimHookDiagnostics, pb: Option<&ActivePlayback>) -> String {
    let hs = rage_anim::hook_state().label();
    let hits = d.pose_hits + d.upd_hits;
    if let Some(p) = pb {
        let mode = if p.paired_active { "2P" } else { "1P" };
        format!("{hs} | {mode} {} | {hits} hits", format_mmss(p.clip_time_sec))
    } else {
        format!("{hs} | {hits} hits")
    }
}

fn format_diag_description(
    d: &AnimHookDiagnostics,
    pb: Option<&ActivePlayback>,
    dur_sec: Option<f32>,
) -> String {
    let clip_info = match (pb, dur_sec) {
        (Some(p), Some(dur)) => format!(
            "{} ({}/{}) Actors=[{}]",
            p.clip_label,
            format_mmss(p.clip_time_sec),
            format_mmss(dur),
            p.actors_label
        ),
        _ => String::from("None"),
    };
    let (aud_trks, aud_voices) = vam_audio::diagnostics_summary();
    let visf_tag = if vam_audio::is_visf_vammoan_active() { " [VISF]" } else { "" };
    format!(
        "Hook={} Slots={}/2 (pose={}/{} upd={} hair={}/{} face={}/{} descs={}) | Clip={} | FaceDOFs={}/21 written={} | Audio={aud_trks}trk{visf_tag} Voices={aud_voices}",
        rage_anim::hook_state().label(),
        d.active_slots,
        if d.pose_hooked { "ON" } else { "OFF" },
        d.pose_hits,
        d.upd_hits,
        if d.hair_hooked { "ON" } else { "OFF" },
        d.hair_hits,
        if d.face_hooked { "ON" } else { "OFF" },
        d.face_hits,
        d.cached_descs,
        clip_info,
        d.face_dofs_found,
        d.dofs_written,
    )
}

// =================================================================================================
// Live Runtime Logic (Windows x86_64 VIper Mod)
// =================================================================================================

#[cfg(not(test))]
fn load_persisted_settings(g: &Game<'_>, st: &mut ModState) {
    // 1. Read launcher TOML `[mod]` defaults first.
    let cfg = g.settings();
    if let Some(pm) = cfg.get("default_paired_mode") {
        st.playback_mode = PlaybackMode::parse(&pm);
    } else if let Some(b) = cfg.get_bool("default_paired_mode") {
        st.playback_mode = if b { PlaybackMode::Paired } else { PlaybackMode::Solo };
    }
    if let Some(t) = cfg.get("default_target") {
        st.target_mode = TargetMode::parse(&t);
    }
    if let Some(p) = cfg.get("default_partner_mode") {
        st.partner_mode = PartnerMode::parse(&p);
    }
    if let Some(b) = cfg.get_bool("default_swap_roles") {
        st.swap_roles = b;
    }
    if let Some(b) = cfg.get_bool("default_partner_erection") {
        st.partner_erection = b;
    }
    if let Some(sp_m) = cfg.get_f32("default_partner_spacing") {
        let mut best_i = DEFAULT_SPACING_IDX;
        let mut best_d = f32::MAX;
        for (i, &v) in SPACING_PRESETS.iter().enumerate() {
            let d = abs_f32(v - sp_m);
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        st.spacing_idx = best_i;
    }
    if let Some(h_m) = cfg.get_f32("default_partner_height") {
        let mut best_i = DEFAULT_HEIGHT_IDX;
        let mut best_d = f32::MAX;
        for (i, &v) in HEIGHT_PRESETS.iter().enumerate() {
            let d = abs_f32(v - h_m);
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        st.height_idx = best_i;
    }
    if let Some(sp) = cfg.get_f32("default_speed") {
        let mut best_i = 3usize;
        let mut best_d = f32::MAX;
        for (i, &v) in SPEED_PRESETS.iter().enumerate() {
            let d = abs_f32(v - sp);
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        st.speed_idx = best_i;
    }
    if let Some(rm) = cfg.get("default_root_motion") {
        st.root_motion = if rm.eq_ignore_ascii_case("full") {
            RootMotionMode::Full
        } else {
            RootMotionMode::InPlace
        };
    }
    if let Some(bms) = cfg.get_i64("blend_ms") {
        st.blend_ms = bms.clamp(50, 1500) as u32;
    }
    if let Some(rm) = cfg.get("default_repeat_mode") {
        st.repeat_mode = RepeatMode::parse(&rm);
    } else if let Some(b) = cfg.get_bool("default_loop") {
        st.repeat_mode = if b { RepeatMode::LoopClip } else { RepeatMode::PlayOnce };
    }
    if let Some(b) = cfg.get_bool("default_facial") {
        st.facial_enabled = b;
    }
    if let Some(b) = cfg.get_bool("default_hand_clearance") {
        st.hand_clearance = b;
    }
    if let Some(b) = cfg.get_bool("default_partner_clearance") {
        st.partner_clearance = b;
    }
    if let Some(hm_cm) = cfg.get_f32("default_hand_margin_cm") {
        let target_mm = (hm_cm * 10.0) as i32;
        let mut best_i = DEFAULT_HAND_MARGIN_IDX;
        let mut best_d = i32::MAX;
        for (i, &v) in HAND_MARGIN_PRESETS_MM.iter().enumerate() {
            let d = (v - target_mm).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        st.hand_margin_idx = best_i;
    }
    if let Some(b) = cfg.get_bool("default_music_enabled") {
        st.music_enabled = b;
    }
    if let Some(mv) = cfg.get_i64("default_music_volume") {
        let target = mv.clamp(0, 100) as i32;
        let mut best_i = DEFAULT_MUSIC_VOL_IDX;
        let mut best_d = i32::MAX;
        for (i, &v) in VOLUME_PRESETS_PCT.iter().enumerate() {
            let d = (v as i32 - target).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        st.music_vol_idx = best_i;
    }
    if let Some(eng) = cfg.get("default_vm_engine") {
        st.vm_engine = VamMoanEngineMode::parse(&eng);
    } else if cfg.get_bool("default_voice_enabled") == Some(false) {
        st.vm_engine = VamMoanEngineMode::Off;
    }
    if let Some(b) = cfg.get_bool("default_scene_driven_vammoan") {
        st.scene_driven_vammoan = b;
    }
    if let Some(b) = cfg.get_bool("default_visf_vammoan") {
        st.visf_vammoan = b;
    }
    if let Some(b) = cfg.get_bool("default_lipsync") {
        st.lipsync_enabled = b;
    }
    if let Some(b) = cfg.get_bool("default_audio_hud") {
        st.audio_hud_enabled = b;
    }
    // Legacy `default_voice_volume` seeds both packs before per-pack overrides apply.
    if let Some(vv) = cfg.get_i64("default_voice_volume") {
        let v = vv.clamp(0, 100) as u32;
        st.vm_packs[0].volume_pct = v;
        st.vm_packs[1].volume_pct = v;
    }
    for (pi, pref) in [(0usize, "vm1"), (1usize, "vm2")] {
        let p = &mut st.vm_packs[pi];
        if let Some(s) = cfg.get(&format!("{pref}_persona")) {
            let t = s.trim();
            if !t.is_empty() {
                p.persona = String::from(t);
            }
        }
        if let Some(v) = cfg.get_i64(&format!("{pref}_volume")) {
            p.volume_pct = v.clamp(0, 100) as u32;
        }
        if let Some(v) = cfg.get_i64(&format!("{pref}_pitch")) {
            p.pitch_pct = v.clamp(75, 130) as u32;
        }
        if let Some(b) = cfg.get_bool(&format!("{pref}_breathing")) {
            p.breathing_enabled = b;
        }
        if let Some(v) = cfg.get_i64(&format!("{pref}_breathing_vol")) {
            p.breathing_vol_pct = v.clamp(0, 100) as u32;
        }
        if let Some(b) = cfg.get_bool(&format!("{pref}_blowjob")) {
            p.blowjob_enabled = b;
        }
        if let Some(v) = cfg.get_i64(&format!("{pref}_int_min")) {
            p.intensity_min = v.clamp(0, 4) as u8;
        }
        if let Some(v) = cfg.get_i64(&format!("{pref}_int_max")) {
            p.intensity_max = v.clamp(0, 4) as u8;
        }
        if let Some(v) = cfg.get_i64(&format!("{pref}_cadence_ms")) {
            p.cadence_ms = v.clamp(500, 5000) as u32;
        }
        if let Some(b) = cfg.get_bool(&format!("{pref}_orgasm")) {
            p.orgasm_enabled = b;
        }
        if let Some(b) = cfg.get_bool(&format!("{pref}_squish")) {
            p.squish_enabled = b;
        }
        if let Some(v) = cfg.get_i64(&format!("{pref}_squish_vol")) {
            p.squish_vol_pct = v.clamp(0, 100) as u32;
        }
    }
    if let Some(b) = cfg.get_bool("default_cancel_on_move") {
        st.cancel_on_move = b;
    }

    // 2. Overlay in-game store overrides (so in-game menu toggles survive restarts).
    let store = g.store();
    if let Some(pm) = store.get(K_PLAYBACK_MODE) {
        st.playback_mode = PlaybackMode::parse(&pm);
    }
    if let Some(t) = store.get(K_TARGET) {
        st.target_mode = TargetMode::parse(&t);
    }
    if let Some(p) = store.get(K_PARTNER_MODE) {
        st.partner_mode = PartnerMode::parse(&p);
    }
    if let Some(b) = store.get_bool(K_SWAP_ROLES) {
        st.swap_roles = b;
    }
    if let Some(b) = store.get_bool(K_PARTNER_ERECTION) {
        st.partner_erection = b;
    }
    if let Some(idx) = store.get_i64(K_SPACING_IDX) {
        if idx >= 0 && (idx as usize) < SPACING_PRESETS.len() {
            st.spacing_idx = idx as usize;
        }
    }
    if let Some(idx) = store.get_i64(K_HEIGHT_IDX) {
        if idx >= 0 && (idx as usize) < HEIGHT_PRESETS.len() {
            st.height_idx = idx as usize;
        }
    }
    if let Some(s) = store.get(K_LOOP) {
        st.repeat_mode = RepeatMode::parse(&s);
    }
    if let Some(idx) = store.get_i64(K_SPEED_IDX) {
        if idx >= 0 && (idx as usize) < SPEED_PRESETS.len() {
            st.speed_idx = idx as usize;
        }
    }
    if let Some(rm) = store.get(K_ROOT_MOTION) {
        st.root_motion = if rm.eq_ignore_ascii_case("full") {
            RootMotionMode::Full
        } else {
            RootMotionMode::InPlace
        };
    }
    if let Some(b) = store.get_bool(K_FACIAL) {
        st.facial_enabled = b;
    }
    if let Some(b) = store.get_bool(K_HAND_CLEARANCE) {
        st.hand_clearance = b;
    }
    if let Some(b) = store.get_bool(K_PARTNER_CLEARANCE) {
        st.partner_clearance = b;
    }
    if let Some(idx) = store.get_i64(K_HAND_MARGIN_IDX) {
        if idx >= 0 && (idx as usize) < HAND_MARGIN_PRESETS_MM.len() {
            st.hand_margin_idx = idx as usize;
        }
    }
    if let Some(b) = store.get_bool(K_MUSIC_ENABLED) {
        st.music_enabled = b;
    }
    if let Some(idx) = store.get_i64(K_MUSIC_VOL_IDX) {
        if idx >= 0 && (idx as usize) < VOLUME_PRESETS_PCT.len() {
            st.music_vol_idx = idx as usize;
        }
    }
    if let Some(eng) = store.get(K_VM_ENGINE) {
        st.vm_engine = VamMoanEngineMode::parse(&eng);
    }
    if let Some(b) = store.get_bool(K_SCENE_DRIVEN_VAMMOAN) {
        st.scene_driven_vammoan = b;
    }
    if let Some(b) = store.get_bool(K_VISF_VAMMOAN) {
        st.visf_vammoan = b;
    }
    if let Some(b) = store.get_bool(K_LIPSYNC) {
        st.lipsync_enabled = b;
    }
    if let Some(b) = store.get_bool(K_AUDIO_HUD) {
        st.audio_hud_enabled = b;
    }
    for (pi, pref) in [(0usize, "vm1"), (1usize, "vm2")] {
        let p = &mut st.vm_packs[pi];
        if let Some(s) = store.get(&format!("vam_anim.{pref}_persona")) {
            let t = s.trim();
            if !t.is_empty() {
                p.persona = String::from(t);
            }
        }
        if let Some(v) = store.get_i64(&format!("vam_anim.{pref}_vol")) {
            p.volume_pct = v.clamp(0, 100) as u32;
        }
        if let Some(v) = store.get_i64(&format!("vam_anim.{pref}_pitch")) {
            p.pitch_pct = v.clamp(75, 130) as u32;
        }
        if let Some(b) = store.get_bool(&format!("vam_anim.{pref}_breathing")) {
            p.breathing_enabled = b;
        }
        if let Some(v) = store.get_i64(&format!("vam_anim.{pref}_breathing_vol")) {
            p.breathing_vol_pct = v.clamp(0, 100) as u32;
        }
        if let Some(b) = store.get_bool(&format!("vam_anim.{pref}_blowjob")) {
            p.blowjob_enabled = b;
        }
        if let Some(v) = store.get_i64(&format!("vam_anim.{pref}_int_min")) {
            p.intensity_min = v.clamp(0, 4) as u8;
        }
        if let Some(v) = store.get_i64(&format!("vam_anim.{pref}_int_max")) {
            p.intensity_max = v.clamp(0, 4) as u8;
        }
        if let Some(v) = store.get_i64(&format!("vam_anim.{pref}_cadence_ms")) {
            p.cadence_ms = v.clamp(500, 5000) as u32;
        }
        if let Some(b) = store.get_bool(&format!("vam_anim.{pref}_orgasm")) {
            p.orgasm_enabled = b;
        }
        if let Some(b) = store.get_bool(&format!("vam_anim.{pref}_squish")) {
            p.squish_enabled = b;
        }
        if let Some(v) = store.get_i64(&format!("vam_anim.{pref}_squish_vol")) {
            p.squish_vol_pct = v.clamp(0, 100) as u32;
        }
    }
    if let Some(b) = store.get_bool(K_CANCEL_MOVE) {
        st.cancel_on_move = b;
    }
    rage_anim::set_hand_clearance(st.hand_clearance);
    rage_anim::set_partner_clearance(st.partner_clearance);
    rage_anim::set_hand_margin_mm(st.hand_margin_mm());
    vam_audio::set_music_enabled(st.music_enabled);
    vam_audio::set_music_volume_pct(st.music_vol_pct());
    vam_audio::set_scene_driven_vammoan(st.scene_driven_vammoan);
    vam_audio::set_visf_vammoan_enabled(st.visf_vammoan);
    vam_audio::set_lipsync_enabled(st.lipsync_enabled);
    vam_audio::apply_vammoan_config(st.vm_engine, &st.vm_packs[0], &st.vm_packs[1], &st.roots);
}

/// Formats the compact 3-line Live Arousal & Audio HUD string from an [`AudioHudSnapshot`].
pub fn format_audio_hud(snap: &vam_audio::AudioHudSnapshot) -> String {
    let ch_v = if snap.vocal_busy { "VOC" } else { "voc" };
    let ch_s = if snap.squish_busy { "SLP" } else { "slp" };
    let ch_o = if snap.oral_busy { "ORL" } else { "orl" };
    let clx = if snap.climax { " CLIMAX!" } else { "" };
    let line1 = format!(
        "VAMMoan [{} {}] | {}",
        snap.engine, snap.persona, snap.driver
    );
    let line2 = if !snap.stage.is_empty() {
        format!(
            "{} ({}) | Arousal {}% T{} | Thr {}% Dep {}%{clx}",
            snap.activity,
            snap.stage,
            snap.arousal_pct,
            snap.intensity_tier,
            snap.thrust_pct,
            snap.depth_pct
        )
    } else if !snap.last_trigger.is_empty() {
        format!(
            "{} | Arousal {}% T{} | Trig: {}{clx}",
            snap.activity, snap.arousal_pct, snap.intensity_tier, snap.last_trigger
        )
    } else {
        format!(
            "{} | Arousal {}% T{}{clx}",
            snap.activity, snap.arousal_pct, snap.intensity_tier
        )
    };
    let voc_tag = if snap.last_vocal.is_empty() {
        "-"
    } else {
        snap.last_vocal.as_str()
    };
    let line3 = format!(
        "Mix: [{ch_v}:{voc_tag}] [{ch_s}] [{ch_o}] | LipSync {}%",
        snap.lipsync_pct
    );
    format!("{line1}\n{line2}\n{line3}")
}

#[cfg(not(test))]
fn update_live_audio_hud(g: &Game<'_>, st: &mut ModState, now_ms: u64) {
    if !st.audio_hud_enabled {
        if st.hud_visible_now {
            let _ = g.clear_help_text();
            st.hud_visible_now = false;
        }
        return;
    }
    let snap = vam_audio::live_hud_snapshot();
    if !snap.active {
        if st.hud_visible_now {
            let _ = g.clear_help_text();
            st.hud_visible_now = false;
        }
        return;
    }
    if !st.hud_visible_now || now_ms.saturating_sub(st.last_hud_ms) >= 240 {
        st.last_hud_ms = now_ms;
        let text = format_audio_hud(&snap);
        let _ = g.help_text(&text, 480);
        st.hud_visible_now = true;
    }
}

#[cfg(not(test))]
fn find_visf_lipsync_skel(g: &Game<'_>) -> usize {
    // Prefer female player ped (Lucia), otherwise nearest living female companion ped within 12m!
    if let Ok(me) = g.player() {
        if me.is_alive() {
            let is_f = me
                .model()
                .map(|m| is_female_model_hash(m.hash()))
                .unwrap_or(false);
            if is_f {
                if let Some(sk) = rage_anim::ped_skel_ptr(&me) {
                    return sk;
                }
            }
        }
    }
    if let Ok(peds) = g.nearby_peds(12.0) {
        for ped in &peds {
            if !ped.is_alive() {
                continue;
            }
            let is_f = ped
                .model()
                .map(|m| is_female_model_hash(m.hash()))
                .unwrap_or(false);
            if is_f {
                if let Some(sk) = rage_anim::ped_skel_ptr(ped) {
                    return sk;
                }
            }
        }
    }
    0
}

#[cfg(not(test))]
fn find_ped_by_addr<'g>(g: &'g Game<'g>, addr: usize) -> Option<Ped<'g>> {
    if addr == 0 {
        return None;
    }
    g.peds().into_iter().find(|p| p.address() == addr && p.is_alive())
}

#[cfg(not(test))]
fn find_target_ped<'g>(g: &'g Game<'g>, mode: TargetMode, locked_addr: usize) -> Option<Ped<'g>> {
    match mode {
        TargetMode::Player => {
            let p = g.player().ok()?;
            if !p.is_alive() {
                return None;
            }
            let addr = p.address();
            g.peds().into_iter().find(|ped| ped.address() == addr)
        }
        TargetMode::NearestNpc => {
            let player_addr = g.player().ok().map(|p| p.address()).unwrap_or(0);
            find_partner_ped(g, PartnerMode::NearestNpc, player_addr, locked_addr)
        }
    }
}

/// Locates a living on-foot partner ped within 20m (excluding `exclude_addr`).
/// In `PartnerMode::Auto`, prioritizes active Story Companions (Jason/Lucia) first, then falls
/// back to the closest alive on-foot NPC (naturally catching followers standing right beside you).
#[cfg(not(test))]
fn find_partner_ped<'g>(
    g: &'g Game<'g>,
    mode: PartnerMode,
    exclude_addr: usize,
    locked_addr: usize,
) -> Option<Ped<'g>> {
    let peds = g.nearby_peds(20.0).ok()?;
    if locked_addr != 0 {
        return peds
            .into_iter()
            .find(|p| p.address() == locked_addr && p.is_alive());
    }
    let me_pos = g.player().ok()?.position().ok()?;
    let mut best_comp_addr = 0usize;
    let mut best_comp_d2 = f32::MAX;
    let mut best_any_addr = 0usize;
    let mut best_any_d2 = f32::MAX;

    for ped in &peds {
        let addr = ped.address();
        if addr == exclude_addr || !ped.is_alive() {
            continue;
        }
        if ped.death_state().map(|d| d.is_dead()).unwrap_or(true) {
            continue;
        }
        if ped.vehicle().ok().flatten().is_some() {
            continue;
        }
        let Ok(pos) = ped.position() else { continue };
        let dx = pos.x - me_pos.x;
        let dy = pos.y - me_pos.y;
        let dz = pos.z - me_pos.z;
        let d2 = dx * dx + dy * dy + dz * dz;

        if mode == PartnerMode::Auto {
            let is_comp = ped
                .model()
                .map(|m| is_companion_model_hash(m.hash()))
                .unwrap_or(false);
            if is_comp && d2 < best_comp_d2 {
                best_comp_d2 = d2;
                best_comp_addr = addr;
            }
        }
        if d2 < best_any_d2 {
            best_any_d2 = d2;
            best_any_addr = addr;
        }
    }

    let chosen = if best_comp_addr != 0 {
        best_comp_addr
    } else {
        best_any_addr
    };
    if chosen == 0 {
        return None;
    }
    peds.into_iter().find(|p| p.address() == chosen)
}

#[cfg(not(test))]
fn unlock_playback_peds(st: &mut ModState) {
    let natives = st.pair_natives;
    if let Some(pb) = st.playback.as_mut() {
        if !pb.peds_unlocked {
            for h in pb.locked_handles.iter().flatten() {
                natives.unlock_ped(*h);
            }
            pb.peds_unlocked = true;
        }
    }
}

#[cfg(not(test))]
fn detect_ped_is_male(ped: &Ped<'_>, actor_name: &str) -> bool {
    if let Ok(m) = ped.model() {
        let h = m.hash();
        if is_male_model_hash(h) {
            return true;
        }
        if is_female_model_hash(h) {
            return false;
        }
    }
    is_male_actor_name(actor_name)
}

#[cfg(not(test))]
fn emit_vam_scene_state(
    g: &Game<'_>,
    st: &mut ModState,
    active: bool,
    actor0_ped: usize,
    actor1_ped: usize,
    contact_mode: i64,
    oral_role: i64,
    want_erection: bool,
    stage_name: &str,
) {
    // Clamp stage_name safely so encoded VIper Bus payload stays well under 448 bytes!
    let mut stage_trunc = stage_name;
    if stage_trunc.len() > 160 {
        let mut end = 160;
        while end > 0 && !stage_trunc.is_char_boundary(end) {
            end -= 1;
        }
        stage_trunc = &stage_trunc[..end];
    }
    let args = BusArgs::new()
        .with(active)
        .with(actor0_ped as i64)
        .with(actor1_ped as i64)
        .with(contact_mode)
        .with(oral_role)
        .with(want_erection)
        .with(stage_trunc);
    let _ = g.emit("vam:scene_state", args);
    st.bus_state_active = active;
    if active {
        viper::log!(
            "vam-anim: emitted vam:scene_state active=true actor0={actor0_ped:#x} actor1={actor1_ped:#x} mode={contact_mode} oral={oral_role} erect={want_erection} stage='{stage_trunc}'"
        );
    }
}

#[cfg(not(test))]
fn emit_vam_scene_inactive(g: &Game<'_>, st: &mut ModState, force: bool) {
    if force || st.bus_state_active {
        emit_vam_scene_state(g, st, false, 0, 0, 0, 0, false, "");
    }
}

#[cfg(not(test))]
fn stop_playback_now(g: &Game<'_>, st: &mut ModState) {
    unlock_playback_peds(st);
    vam_audio::set_paused(false);
    vam_audio::stop_all();
    rage_anim::set_paused(false, monotonic_now_us(g));
    rage_anim::set_oral_face_suppression(false);
    rage_anim::set_visf_lipsync_target(0, false);
    rage_anim::clear_pose();
    if st.hud_visible_now {
        let _ = g.clear_help_text();
        st.hud_visible_now = false;
    }
    st.playback = None;
    emit_vam_scene_inactive(g, st, false);
}

/// Reads a ped's live Appearance Menu height scale (`1.0` if AM isn't installed or yields scale
/// during intimacy) so Paired 2-person alignment stays 1:1 in world space even when Lucia is
/// scaled shorter (e.g. `eff = 0.942`).
#[cfg(not(test))]
fn query_ped_am_scale(g: &Game<'_>, ped: &Ped<'_>) -> f32 {
    let Ok(m) = ped.model() else { return 1.0 };
    let h = m.hash();
    let idx = if h == HASH_LEAD_MAN {
        2
    } else if h == HASH_LEAD_WOMAN {
        3
    } else {
        return 1.0;
    };
    let Ok(res) = g.call_export("viper_appearance_menu", "am_get_state", &BusArgs::new()) else {
        return 1.0;
    };
    if res.bool(1) == Some(true) {
        return 1.0;
    }
    res.float(idx)
        .map(|s| (s as f32).clamp(0.55, 1.80))
        .unwrap_or(1.0)
}

#[cfg(not(test))]
fn player_wants_cancel(g: &Game<'_>) -> bool {
    let lr = abs_f32(controls::raw_value(g, controls::MOVE_LR));
    let ud = abs_f32(controls::raw_value(g, controls::MOVE_UD));
    lr > 0.22
        || ud > 0.22
        || controls::pressed(g, controls::JUMP)
        || controls::pressed(g, controls::ATTACK)
        || controls::pressed(g, controls::AIM)
        || controls::pressed(g, controls::ENTER)
}

#[cfg(not(test))]
fn begin_blend_out(g: &Game<'_>, st: &mut ModState, now_ms: u64) {
    let bms = st.blend_ms;
    unlock_playback_peds(st);
    vam_audio::set_paused(false);
    vam_audio::stop_all();
    rage_anim::set_paused(false, monotonic_now_us(g));
    rage_anim::set_oral_face_suppression(false);
    emit_vam_scene_inactive(g, st, false);
    if let Some(pb) = st.playback.as_mut() {
        if pb.phase == PlayPhase::Active {
            let cur_w = compute_blend_weight(PlayPhase::Active, pb.elapsed_in_ms, 0, 1.0, bms);
            pb.phase = PlayPhase::BlendingOut;
            pb.blend_out_start_ms = now_ms;
            pb.blend_out_from_w = cur_w;
            rage_anim::begin_render_blend_out(monotonic_now_us(g));
        }
    }
}

#[cfg(not(test))]
fn sync_live_render_options(g: &Game<'_>, st: &ModState) {
    if let Some(pb) = st.playback.as_ref() {
        // Paired 2-person scenes always keep Full root motion so Actor A reaches Partner B!
        let eff_rm = if pb.paired_active {
            RootMotionMode::Full
        } else {
            st.root_motion
        };
        rage_anim::update_render_options(
            monotonic_now_us(g),
            st.repeat_mode.is_loop_clip(),
            st.speed(),
            eff_rm,
            st.facial_enabled,
        );
        vam_audio::set_playback_speed(st.speed());
    }
}

/// Applies live Partner Spacing & Partner Height nudges directly to the non-player partner ped
/// during Paired playback!
#[cfg(not(test))]
fn apply_live_partner_offset(g: &Game<'_>, st: &mut ModState) {
    let h_off = compute_partner_z_offset(st.height_m());
    let sp_m = st.spacing_m();
    let Some(pb) = st.playback.as_mut() else { return };
    if !pb.paired_active {
        return;
    }
    pb.partner_z_offset = h_off;
    let eff_rel =
        compute_effective_rel_a_to_b(pb.partner_rel_pos_r, sp_m, pb.partner_z_offset, pb.swap_roles);
    rage_anim::set_paired_partner_xform(eff_rel, pb.partner_rel_yaw_rad);
    let (p0, h0, p1, h1) = compute_paired_world_placement(
        pb.anchor_pos,
        pb.anchor_heading_rad,
        pb.partner_rel_pos_r,
        pb.partner_rel_yaw_rad,
        pb.swap_roles,
        sp_m,
    );
    let (npc_addr, target_p, target_h) = if pb.swap_roles {
        (pb.slot0_ped_addr, p0, h0)
    } else {
        (pb.slot1_ped_addr, p1, h1)
    };
    if let Some(npc) = find_ped_by_addr(g, npc_addr) {
        let _ = npc.teleport(Vec3::new(target_p[0], target_p[1], target_p[2] + pb.partner_z_offset));
        let _ = npc.set_heading(target_h);
    }
}

#[cfg(not(test))]
fn monotonic_now_us(g: &Game<'_>) -> u64 {
    let us = viper_rt::sys::now_us();
    if us > 0 { us } else { g.now_ms().saturating_mul(1000) }
}

#[cfg(not(test))]
fn start_clip_playback(
    g: &Game<'_>,
    state: &Rc<RefCell<ModState>>,
    source_idx: usize,
    clip_idx: usize,
) -> Result<()> {
    let hook_st = rage_anim::install_hooks();
    if matches!(hook_st, HookState::Failed | HookState::PrologueMismatch) {
        let _ = g.notify("VaM Anim Player: hook install failed (see viper.log).");
        return Ok(());
    }

    // Unlock any previous paired peds cleanly before starting a new clip.
    {
        let mut st = state.borrow_mut();
        unlock_playback_peds(&mut st);
    }

    let (
        playback_mode,
        target_mode,
        partner_mode,
        swap_roles,
        spacing_m,
        height_m,
        partner_erection,
        scene_title,
        clip_label,
        clip_clone,
        source_path,
        roots_clone,
        url_audio_clips,
        vammoan_cfg,
        audio_events,
        moan_events,
        loop_anim,
        speed,
        root_motion,
        facial,
        blend_ms,
    ) = {
        let mut st = state.borrow_mut();
        let source_path = st
            .sources
            .get(source_idx)
            .map(|s| s.file.path.clone())
            .unwrap_or_default();
        let roots_clone = st.roots.clone();
        let arch = match st.ensure_source_loaded(source_idx) {
            Ok(a) => a,
            Err(e) => {
                viper::log!("vam-anim: load failed: {e}");
                let _ = g.notify(&format!("Failed to load animation: {e}"));
                return Ok(());
            }
        };
        let scene_title = arch.scene_title.clone();
        let url_audio_clips = arch.url_audio_clips.clone();
        let vammoan_cfg = arch.vammoan.clone();
        let Some(cl) = arch.clips.get(clip_idx) else {
            return Ok(());
        };
        let lbl = if cl.segment.is_empty() {
            cl.name.clone()
        } else {
            format!("{} / {}", cl.segment, cl.name)
        };
        let clip_clone = cl.clone();
        let audio_events = cl.audio_events.clone();
        let moan_events = cl.moan_events.clone();
        (
            st.playback_mode,
            st.target_mode,
            st.partner_mode,
            st.swap_roles,
            st.spacing_m(),
            st.height_m(),
            st.partner_erection,
            scene_title,
            lbl,
            clip_clone,
            source_path,
            roots_clone,
            url_audio_clips,
            vammoan_cfg,
            audio_events,
            moan_events,
            st.repeat_mode.is_loop_clip(),
            st.speed(),
            st.root_motion,
            st.facial_enabled,
            st.blend_ms,
        )
    };
    let stage_name = format!("{scene_title} / {clip_label}");
    let (contact_mode, oral_role) = classify_vam_scene_contact(&scene_title, &clip_label);

    // Branch 1: Paired (2-Person) playback when Paired mode is enabled AND clip has Partner B!
    if playback_mode == PlaybackMode::Paired && clip_clone.partner.is_some() {
        let Some(player_ped) = find_target_ped(g, TargetMode::Player, 0) else {
            let _ = g.notify("Player ped unavailable.");
            return Ok(());
        };
        if player_ped.vehicle().ok().flatten().is_some() {
            let _ = g.notify("Exit the vehicle before playing a paired VaM animation.");
            return Ok(());
        }
        let player_addr = player_ped.address();
        let Some(partner_ped) = find_partner_ped(g, partner_mode, player_addr, 0) else {
            let _ = g.notify("No living on-foot partner NPC within 20m (switch to Solo or move closer).");
            return Ok(());
        };
        let Ok(anchor_v) = player_ped.position() else {
            let _ = g.notify("Cannot read player position.");
            return Ok(());
        };
        let anchor_pos = [anchor_v.x, anchor_v.y, anchor_v.z];
        let anchor_hdg = player_ped.heading().unwrap_or(0.0);

        let partner_data = clip_clone.partner.as_ref().unwrap();
        let rel_pos_r = partner_data.rel_pos_r;
        let rel_yaw_rad = partner_data.rel_yaw_rad;
        let partner_actor_name = partner_data.actor_name.clone();
        let clip_b = (*partner_data.clip).clone();
        let actors_label = if swap_roles {
            format!("{} (NPC) + {} (You)", clip_clone.actor_name, partner_actor_name)
        } else {
            format!("{} (You) + {} (NPC)", clip_clone.actor_name, partner_actor_name)
        };

        let (p0, h0, p1, h1) = compute_paired_world_placement(
            anchor_pos,
            anchor_hdg,
            rel_pos_r,
            rel_yaw_rad,
            swap_roles,
            spacing_m,
        );

        let (ped_a, ped_b) = if swap_roles {
            (partner_ped, player_ped)
        } else {
            (player_ped, partner_ped)
        };

        let Some(skel_a) = rage_anim::ped_skel_ptr(&ped_a) else {
            let _ = g.notify("Actor A skeleton not ready yet.");
            return Ok(());
        };
        let Some(skel_b) = rage_anim::ped_skel_ptr(&ped_b) else {
            let _ = g.notify("Partner B skeleton not ready yet.");
            return Ok(());
        };

        // Pure rig reads FIRST (zero mutation while hooks could be running!) so we know both peds'
        // live `ankle_z`, `hip_above_ankle`, and live VaM/CBBE body surface collider profiles!
        let Some((mut rig_a, cache_a, root_a)) = rage_anim::try_read_ped_bind_rig(0, skel_a) else {
            let _ = g.notify("Actor A bind skeleton not ready yet (try again).");
            return Ok(());
        };
        let Some((mut rig_b, cache_b, root_b)) = rage_anim::try_read_ped_bind_rig(1, skel_b) else {
            let _ = g.notify("Partner B bind skeleton not ready yet (try again).");
            return Ok(());
        };
        rage_anim::attach_live_body_surface(g, 0, ped_a.address(), &mut rig_a, root_a);
        rage_anim::attach_live_body_surface(g, 1, ped_b.address(), &mut rig_b, root_b);
        rig_a.am_scale = query_ped_am_scale(g, &ped_a);
        rig_b.am_scale = query_ped_am_scale(g, &ped_b);

        let partner_z_offset = compute_partner_z_offset(height_m);
        let paired_scale_z = ik_solver::compute_paired_scale_z(&rig_a, &rig_b);

        // Move & orient only the partner NPC (player stays cleanly anchored in place).
        let (npc_pos, npc_hdg) = if swap_roles { (p0, h0) } else { (p1, h1) };
        let npc_ped = if swap_roles { &ped_a } else { &ped_b };
        let _ = npc_ped.teleport(Vec3::new(npc_pos[0], npc_pos[1], npc_pos[2] + partner_z_offset));
        let _ = npc_ped.set_heading(npc_hdg);

        let h_a = ped_a.handle().ok();
        let h_b = ped_b.handle().ok();
        {
            let mut st = state.borrow_mut();
            st.pair_natives.ensure_resolved();
            if let Some(h) = h_a {
                st.pair_natives.lock_ped(h);
            }
            if let Some(h) = h_b {
                st.pair_natives.lock_ped(h);
            }
        }

        // Safely drain any previous clip before committing fresh SkelPoseCaches!
        rage_anim::clear_pose();
        rage_anim::commit_slot_bind_rig(0, cache_a, root_a);
        rage_anim::commit_slot_bind_rig(1, cache_b, root_b);
        let eff_rel = compute_effective_rel_a_to_b(rel_pos_r, spacing_m, partner_z_offset, swap_roles);
        rage_anim::set_paired_partner_xform(eff_rel, rel_yaw_rad);

        let now_us = monotonic_now_us(g);
        let addr_a = ped_a.address();
        let addr_b = ped_b.address();
        let male_a = detect_ped_is_male(&ped_a, &clip_clone.actor_name);
        let male_b = detect_ped_is_male(&ped_b, &partner_actor_name);
        let (bus_a0, bus_a1) = resolve_bus_actors(true, addr_a, male_a, addr_b, male_b);

        // Paired scenes always use Full root motion + shared 1:1 `paired_scale_z`!
        rage_anim::start_paired_render_playback(
            addr_a,
            skel_a,
            clip_clone,
            rig_a,
            addr_b,
            skel_b,
            clip_b,
            rig_b,
            now_us,
            loop_anim,
            speed,
            RootMotionMode::Full,
            facial,
            blend_ms,
            paired_scale_z,
        );

        {
            let mut st = state.borrow_mut();
            st.last_selected_clip = Some((source_idx, clip_idx));
            st.playback = Some(ActivePlayback {
                source_idx,
                clip_idx,
                clip_label: clip_label.clone(),
                stage_name: stage_name.clone(),
                actors_label: actors_label.clone(),
                paired_active: true,
                swap_roles,
                bus_actor0_ped: bus_a0,
                bus_actor1_ped: bus_a1,
                bus_static_contact_mode: contact_mode,
                bus_static_oral_role: oral_role,
                bus_contact_mode: contact_mode,
                bus_oral_role: oral_role,
                actor_a_is_male: male_a && !male_b,
                last_contact_eval_ms: 0,
                phase: PlayPhase::Active,
                clip_time_sec: 0.0,
                elapsed_in_ms: 0,
                blend_out_start_ms: 0,
                blend_out_from_w: 1.0,
                last_tick_us: now_us,
                target_mode: TargetMode::Player,
                slot0_ped_addr: addr_a,
                slot0_skel_ptr: skel_a,
                slot0_rig: rig_a,
                slot1_ped_addr: addr_b,
                slot1_skel_ptr: skel_b,
                slot1_rig: rig_b,
                anchor_pos,
                anchor_heading_rad: anchor_hdg,
                partner_rel_pos_r: rel_pos_r,
                partner_rel_yaw_rad: rel_yaw_rad,
                partner_z_offset,
                slot_rebind_after_ms: [0, 0],
                last_repin_log_ms: 0,
                locked_handles: [h_a, h_b],
                peds_unlocked: false,
                pause_watch: GamePauseWatch::new(),
                game_paused: false,
            });
            emit_vam_scene_state(
                g,
                &mut st,
                true,
                bus_a0,
                bus_a1,
                contact_mode,
                oral_role,
                partner_erection,
                &stage_name,
            );
        }
        vam_audio::set_paused(false);
        rage_anim::set_visf_lipsync_target(0, false);
        vam_audio::start_clip_audio(
            &source_path,
            &roots_clone,
            &url_audio_clips,
            &vammoan_cfg,
            &audio_events,
            &moan_events,
            speed,
        );

        ensure_tick_running(g, state);
        viper::log!(
            "vam-anim: playing PAIRED '{clip_label}' [{actors_label}] (A={addr_a:#x}/{skel_a:#x} B={addr_b:#x}/{skel_b:#x} rel=({:.2},{:.2}) yaw={:.1}deg spacing={:+.2}m sz={paired_scale_z:.3} am_s={:.3}/{:.3} ank_dz={partner_z_offset:+.3}m hook={})",
            rel_pos_r[0],
            rel_pos_r[1],
            rel_yaw_rad.to_degrees(),
            spacing_m,
            rig_a.am_scale,
            rig_b.am_scale,
            hook_st.label()
        );
        let _ = g.notify(&format!("Paired: {clip_label} ({actors_label})"));
        return Ok(());
    }

    // Branch 2: Solo playback (100% identical to v0.1.0!)
    let Some(ped) = find_target_ped(g, target_mode, 0) else {
        let _ = g.notify(if target_mode == TargetMode::NearestNpc {
            "No living on-foot NPC within 20m."
        } else {
            "Player ped unavailable."
        });
        return Ok(());
    };
    if ped.vehicle().ok().flatten().is_some() {
        let _ = g.notify("Exit the vehicle before playing a VaM animation.");
        return Ok(());
    }
    let Some(skel) = rage_anim::ped_skel_ptr(&ped) else {
        let _ = g.notify("Target ped skeleton not ready yet.");
        return Ok(());
    };
    let Some((mut rig, cache, root_obj)) = rage_anim::try_read_ped_bind_rig(0, skel) else {
        let _ = g.notify("Target ped bind skeleton not ready yet (try again).");
        return Ok(());
    };
    rage_anim::attach_live_body_surface(g, 0, ped.address(), &mut rig, root_obj);
    rage_anim::clear_pose();
    rage_anim::commit_slot_bind_rig(0, cache, root_obj);
    let now_us = monotonic_now_us(g);
    let ped_addr = ped.address();
    let actors_label = format!("{} ({})", clip_clone.actor_name, target_mode.label());

    rage_anim::start_render_playback(
        ped_addr,
        skel,
        clip_clone,
        rig,
        now_us,
        loop_anim,
        speed,
        root_motion,
        facial,
        blend_ms,
    );

    {
        let mut st = state.borrow_mut();
        st.last_selected_clip = Some((source_idx, clip_idx));
        st.playback = Some(ActivePlayback {
            source_idx,
            clip_idx,
            clip_label: clip_label.clone(),
            stage_name: stage_name.clone(),
            actors_label: actors_label.clone(),
            paired_active: false,
            swap_roles: false,
            bus_actor0_ped: ped_addr,
            bus_actor1_ped: 0,
            bus_static_contact_mode: contact_mode,
            bus_static_oral_role: oral_role,
            bus_contact_mode: contact_mode,
            bus_oral_role: oral_role,
            actor_a_is_male: false,
            last_contact_eval_ms: 0,
            phase: PlayPhase::Active,
            clip_time_sec: 0.0,
            elapsed_in_ms: 0,
            blend_out_start_ms: 0,
            blend_out_from_w: 1.0,
            last_tick_us: now_us,
            target_mode,
            slot0_ped_addr: ped_addr,
            slot0_skel_ptr: skel,
            slot0_rig: rig,
            slot1_ped_addr: 0,
            slot1_skel_ptr: 0,
            slot1_rig: PedBindRig::default_humanoid(),
            anchor_pos: [0.0; 3],
            anchor_heading_rad: 0.0,
            partner_rel_pos_r: [0.0; 3],
            partner_rel_yaw_rad: 0.0,
            partner_z_offset: 0.0,
            slot_rebind_after_ms: [0, 0],
            last_repin_log_ms: 0,
            locked_handles: [None, None],
            peds_unlocked: true,
            pause_watch: GamePauseWatch::new(),
            game_paused: false,
        });
        emit_vam_scene_state(
            g,
            &mut st,
            true,
            ped_addr,
            0,
            contact_mode,
            oral_role,
            false,
            &stage_name,
        );
    }
    vam_audio::set_paused(false);
    vam_audio::start_clip_audio(
        &source_path,
        &roots_clone,
        &url_audio_clips,
        &vammoan_cfg,
        &audio_events,
        &moan_events,
        speed,
    );

    ensure_tick_running(g, state);
    viper::log!(
        "vam-anim: playing '{clip_label}' on {} (ped={ped_addr:#x} skel={skel:#x} hook={})",
        target_mode.label(),
        hook_st.label()
    );
    let _ = g.notify(&format!("Playing {clip_label} ({})", target_mode.label()));
    Ok(())
}

#[cfg(not(test))]
fn ensure_tick_running(g: &Game<'_>, state: &Rc<RefCell<ModState>>) {
    if state.borrow().tick_task.is_some() {
        return;
    }
    let st_rc = Rc::clone(state);
    let id = g.every(TICK_MS, move |g| {
        rage_anim::validate_pending_desc();
        let now_ms = g.now_ms();
        let now_us = monotonic_now_us(g);
        let mut st = st_rc.borrow_mut();
        if st.playback.is_none() {
            rage_anim::clear_pose();
            st.tick_task = None;
            return Ok(Flow::Stop);
        }

        let (
            paired_active,
            target_mode,
            slot0_addr,
            slot1_addr,
            cancel_on_move,
            menu_open,
            speed,
            repeat_mode,
            blend_ms,
            elapsed_in_ms,
        ) = {
            let pb = st.playback.as_ref().unwrap();
            (
                pb.paired_active,
                pb.target_mode,
                pb.slot0_ped_addr,
                pb.slot1_ped_addr,
                st.cancel_on_move,
                st.menu_open,
                st.speed(),
                st.repeat_mode,
                st.blend_ms,
                pb.elapsed_in_ms,
            )
        };
        let loop_anim = repeat_mode.is_loop_clip();

        // Pause-Menu / Map / Loading Screen exact A/V sync freeze via GTA VI `GET_GAME_TIMER`!
        let game_ms = viper::commands::game_timer(g);
        let (now_paused, pause_changed) = {
            let pb = st.playback.as_mut().unwrap();
            let p = pb.pause_watch.update(game_ms, now_us);
            let ch = p != pb.game_paused;
            pb.game_paused = p;
            if p {
                pb.last_tick_us = now_us;
            }
            (p, ch)
        };
        if pause_changed {
            rage_anim::set_paused(now_paused, now_us);
            vam_audio::set_paused(now_paused);
            if now_paused {
                viper::log!("vam-anim: game paused — audio & timeline frozen in sync");
            } else {
                viper::log!("vam-anim: game resumed — audio & timeline synced");
            }
        }
        if now_paused {
            return Ok(Flow::Continue);
        }

        let ped0 = if paired_active {
            find_ped_by_addr(g, slot0_addr)
        } else {
            find_target_ped(g, target_mode, slot0_addr)
        };
        let Some(ped0) = ped0 else {
            viper::log!("vam-anim: stopped (slot 0 ped lost)");
            stop_playback_now(g, &mut st);
            st.tick_task = None;
            return Ok(Flow::Stop);
        };

        let dead0 = ped0.death_state().map(|d| d.is_dead()).unwrap_or(false);
        let in_veh0 = ped0.vehicle().ok().flatten().is_some();
        if dead0 || in_veh0 {
            viper::log!("vam-anim: stopped (slot0 dead={dead0} in_veh={in_veh0})");
            stop_playback_now(g, &mut st);
            st.tick_task = None;
            return Ok(Flow::Stop);
        }

        let ped1 = if paired_active {
            let Some(p1) = find_ped_by_addr(g, slot1_addr) else {
                viper::log!("vam-anim: stopped (partner ped lost)");
                stop_playback_now(g, &mut st);
                st.tick_task = None;
                return Ok(Flow::Stop);
            };
            let dead1 = p1.death_state().map(|d| d.is_dead()).unwrap_or(false);
            let in_veh1 = p1.vehicle().ok().flatten().is_some();
            if dead1 || in_veh1 {
                viper::log!("vam-anim: stopped (partner dead={dead1} in_veh={in_veh1})");
                stop_playback_now(g, &mut st);
                st.tick_task = None;
                return Ok(Flow::Stop);
            }
            Some(p1)
        } else {
            None
        };

        // Suppress GTA VI's in-game phone (`INPUT_PHONE` / `INPUT_PHONE_UP` / `INPUT_CELLPHONE_UP`)
        // with `disableRelatedActions = false` during active Player playback so pressing `Up` arrow
        // (e.g. `spicy_manager`'s `align_up` nudge) NEVER pulls out the phone and breaks alignment,
        // while keeping `INPUT_PHONE_CANCEL` enabled so an already-open phone can always close!
        if (paired_active || target_mode == TargetMode::Player)
            && st.playback.as_ref().is_some_and(|p| p.phase == PlayPhase::Active)
        {
            controls::disable(g, controls::PHONE);
            controls::disable(g, CTRL_PHONE_UP);
            controls::disable(g, CTRL_CELLPHONE_UP);
        }

        // Continuous Paired World Anchor Re-Pin: if a script task (e.g. phone), physics bump, or
        // ambient impulse shifts EITHER paired ped > 5 cm away from its shared anchor while
        // `PlayPhase::Active`, immediately re-pin (`teleport + set_heading`) and re-assert freeze!
        if paired_active {
            let spacing_m = st.spacing_m();
            let repin_info = st.playback.as_ref().and_then(|pb| {
                (pb.phase == PlayPhase::Active).then_some((
                    pb.anchor_pos,
                    pb.anchor_heading_rad,
                    pb.partner_rel_pos_r,
                    pb.partner_rel_yaw_rad,
                    pb.swap_roles,
                    pb.partner_z_offset,
                    pb.locked_handles,
                    pb.last_repin_log_ms,
                ))
            });
            if let Some((apos, ahdg, rel, ryaw, swap, z_off, handles, last_log)) = repin_info {
                let (mut exp0, h0, mut exp1, h1) =
                    compute_paired_world_placement(apos, ahdg, rel, ryaw, swap, spacing_m);
                if swap {
                    exp0[2] += z_off;
                } else {
                    exp1[2] += z_off;
                }
                let mut repinned_mask = 0u8;
                if let Ok(cur0) = ped0.position() {
                    if paired_anchor_drift_exceeds([cur0.x, cur0.y, cur0.z], exp0, PAIRED_MAX_DRIFT_M) {
                        let _ = ped0.teleport(Vec3::new(exp0[0], exp0[1], exp0[2]));
                        let _ = ped0.set_heading(h0);
                        if let Some(h) = handles[0] {
                            st.pair_natives.lock_ped(h);
                        }
                        repinned_mask |= 1;
                    }
                }
                if let Some(p1) = ped1.as_ref() {
                    if let Ok(cur1) = p1.position() {
                        if paired_anchor_drift_exceeds([cur1.x, cur1.y, cur1.z], exp1, PAIRED_MAX_DRIFT_M) {
                            let _ = p1.teleport(Vec3::new(exp1[0], exp1[1], exp1[2]));
                            let _ = p1.set_heading(h1);
                            if let Some(h) = handles[1] {
                                st.pair_natives.lock_ped(h);
                            }
                            repinned_mask |= 2;
                        }
                    }
                }
                if repinned_mask != 0 && now_ms.saturating_sub(last_log) >= 2000 {
                    if let Some(pb) = st.playback.as_mut() {
                        pb.last_repin_log_ms = now_ms;
                    }
                    viper::log!(
                        "vam-anim: re-pinned displaced paired ped(s) (mask={repinned_mask:#x}) back onto anchor"
                    );
                }
            }
        }

        // Smooth cancel on player movement / combat input ONLY after startup grace period and
        // while the VIper menu is closed (prevents Xbox controller `A`/stick menu navigation from
        // immediately self-cancelling Play on tick 1!).
        if (paired_active || target_mode == TargetMode::Player)
            && cancel_on_move
            && !menu_open
            && elapsed_in_ms >= CANCEL_GRACE_MS
            && player_wants_cancel(g)
        {
            if st.playback.as_ref().is_some_and(|p| p.phase == PlayPhase::Active) {
                viper::log!("vam-anim: blending out (player movement/combat input)");
            }
            begin_blend_out(g, &mut st, now_ms);
        }

        // Mid-animation wardrobe / outfit / body-pack safe live rebind:
        // Detects BOTH pointer swaps (`skel != cached`) AND in-place `crSkeleton` shrinks
        // (`812 -> 660` via `SkelFingerprint` or detour `rebind_needed`), pauses immediately,
        // waits for the debounce window to settle, and atomically rebinds with a 150 ms fade-in!
        let live_slots: [(usize, Option<&Ped<'_>>); 2] = [(0, Some(&ped0)), (1, ped1.as_ref())];
        for (s, maybe_ped) in live_slots {
            let Some(ped) = maybe_ped else { continue };
            let live_skel = rage_anim::ped_skel_ptr(ped).unwrap_or(0);
            let cached_fp = rage_anim::current_slot_fingerprint(s);
            let live_fp = if live_skel != 0 {
                rage_anim::read_live_skel_fingerprint(live_skel)
            } else {
                None
            };
            let detour_flagged = rage_anim::take_slot_rebind_needed(s);
            let layout_changed = live_skel == 0
                || !live_fp.is_some_and(|fp| cached_fp.matches_live(fp));

            if let Some(pb) = st.playback.as_mut() {
                if (detour_flagged || layout_changed) && pb.slot_rebind_after_ms[s] == 0 {
                    rage_anim::pause_slot_for_wardrobe(s);
                    pb.slot_rebind_after_ms[s] = now_ms.saturating_add(SILENT_REBIND_DEBOUNCE_MS);
                    viper::log!(
                        "vam-anim: paused slot={s} (skeleton layout changed: cached={:#x}/{} live={:#x}/{:?}); rebinding cleanly",
                        cached_fp.skel_ptr,
                        cached_fp.total_bones,
                        live_skel,
                        live_fp.map(|f| f.total_bones),
                    );
                }

                if pb.slot_rebind_after_ms[s] != 0 && now_ms >= pb.slot_rebind_after_ms[s] {
                    if live_skel != 0 {
                        if let Some((mut new_rig, new_cache, new_root)) =
                            rage_anim::try_read_ped_bind_rig(s, live_skel)
                        {
                            rage_anim::attach_live_body_surface(
                                g,
                                s,
                                ped.address(),
                                &mut new_rig,
                                new_root,
                            );
                            new_rig.am_scale = query_ped_am_scale(g, ped);
                            if s == 0 {
                                pb.slot0_skel_ptr = live_skel;
                                pb.slot0_rig = new_rig;
                            } else {
                                pb.slot1_skel_ptr = live_skel;
                                pb.slot1_rig = new_rig;
                            }
                            let paired_sz = if pb.paired_active {
                                Some(ik_solver::compute_paired_scale_z(&pb.slot0_rig, &pb.slot1_rig))
                            } else {
                                None
                            };
                            rage_anim::rebind_slot_atomic(
                                s,
                                ped.address(),
                                live_skel,
                                new_rig,
                                new_cache,
                                new_root,
                                paired_sz,
                                now_us,
                            );
                            pb.slot_rebind_after_ms[s] = 0;
                            viper::log!(
                                "vam-anim: live-rebound slot={s} mid-animation (skel={live_skel:#x} part0={} total={} active={})",
                                new_cache.fp.part0_bones,
                                new_cache.fp.total_bones,
                                new_cache.fp.active_bones,
                            );
                        } else {
                            // Still mid-rebuild: stay safely paused and retry next tick!
                            pb.slot_rebind_after_ms[s] = now_ms.saturating_add(REBIND_RETRY_MS);
                        }
                    } else {
                        pb.slot_rebind_after_ms[s] = now_ms.saturating_add(REBIND_RETRY_MS);
                    }
                }
            }
        }

        // Mirror render-thread clip time for UI & check blend-out / non-looping completion.
        let (phase, clip_time, weight, src_idx, clip_idx) = {
            let pb = st.playback.as_mut().unwrap();
            let dt_us = now_us.saturating_sub(pb.last_tick_us).min(250_000);
            pb.last_tick_us = now_us;
            pb.elapsed_in_ms = pb.elapsed_in_ms.saturating_add(dt_us / 1000);
            let live_t = rage_anim::live_clip_time_sec();
            if live_t > 0.0 && live_t.is_finite() {
                pb.clip_time_sec = live_t;
            } else {
                pb.clip_time_sec += (dt_us as f32 * 1e-6) * speed;
            }
            let w = compute_blend_weight(
                pb.phase,
                pb.elapsed_in_ms,
                now_ms.saturating_sub(pb.blend_out_start_ms),
                pb.blend_out_from_w,
                blend_ms,
            );
            (pb.phase, pb.clip_time_sec, w, pb.source_idx, pb.clip_idx)
        };

        if phase == PlayPhase::BlendingOut && (weight <= 1e-3 || rage_anim::is_blend_out_finished()) {
            stop_playback_now(g, &mut st);
            st.tick_task = None;
            return Ok(Flow::Stop);
        }

        let Some((clip_dur, total_clips)) = st
            .sources
            .get(src_idx)
            .and_then(|s| s.loaded.as_ref())
            .and_then(|a| a.clips.get(clip_idx).map(|c| (c.duration_sec, a.clips.len())))
        else {
            stop_playback_now(g, &mut st);
            st.tick_task = None;
            return Ok(Flow::Stop);
        };

        // Dynamic Live Paired Contact-Mode Detection (~4 Hz): inspects both actors' shared VaM
        // scene-world `hipControl` and `headControl` positions so multi-phase scenes (like
        // `012 Cyber Striptease`) dynamically switch `vam:scene_state` between Foreplay (`mode=1`),
        // Vaginal (`mode=3`), and Oral (`mode=2, oral=1`) — unlocking Spicy Manager's `30 cm`
        // wide-open FaceEngine oral wraparound + `35°` Penis Magnet automatically mid-clip!
        if paired_active && phase == PlayPhase::Active {
            let should_eval = st
                .playback
                .as_ref()
                .is_some_and(|pb| now_ms.saturating_sub(pb.last_contact_eval_ms) >= 250);
            if should_eval {
                let eval_out = {
                    let pb = st.playback.as_ref().unwrap();
                    st.sources
                        .get(src_idx)
                        .and_then(|s| s.loaded.as_ref())
                        .and_then(|a| a.clips.get(clip_idx))
                        .and_then(|cl_a| {
                            let cl_b = &cl_a.partner.as_ref()?.clip;
                            let sa = cl_a.sample(clip_time, Some(loop_anim));
                            let sb = cl_b.sample(clip_time, Some(loop_anim));
                            let (f_clip, f_sample, m_sample) = if pb.actor_a_is_male {
                                (cl_b.as_ref(), &sb, &sa)
                            } else {
                                (cl_a, &sa, &sb)
                            };
                            let f_hip_s = f_sample.ctrls[vam_parser::VamCtrl::Hip as usize];
                            let m_hip_s = m_sample.ctrls[vam_parser::VamCtrl::Hip as usize];
                            if !f_hip_s.present || !m_hip_s.present {
                                return None;
                            }
                            let f_heel_dz = ik_solver::compute_clip_heel_lift_m(f_clip);
                            let mut f_hip_r = math3d::unity_pos_to_rage(f_hip_s.pos_u);
                            f_hip_r[2] -= f_heel_dz;
                            let f_head_s = f_sample.ctrls[vam_parser::VamCtrl::Head as usize];
                            let f_head_r = f_head_s.present.then(|| {
                                let mut p = math3d::unity_pos_to_rage(f_head_s.pos_u);
                                p[2] -= f_heel_dz;
                                p
                            });
                            let m_hip_r = math3d::unity_pos_to_rage(m_hip_s.pos_u);
                            let m_hip_q = math3d::unity_quat_to_rage(m_hip_s.rot_u.to_array());
                            let m_fwd_r = m_hip_q.rotate([0.0, 1.0, 0.0]);
                            let (nm, no) = classify_live_paired_contact(
                                pb.bus_contact_mode,
                                pb.bus_static_contact_mode,
                                pb.bus_static_oral_role,
                                f_hip_r,
                                f_head_r,
                                m_hip_r,
                                m_fwd_r,
                            );
                            Some((
                                nm,
                                no,
                                pb.bus_contact_mode,
                                pb.bus_oral_role,
                                pb.bus_actor0_ped,
                                pb.bus_actor1_ped,
                                pb.stage_name.clone(),
                            ))
                        })
                };
                if let Some(pb) = st.playback.as_mut() {
                    pb.last_contact_eval_ms = now_ms;
                }
                if let Some((nm, no, old_m, old_o, a0, a1, sname)) = eval_out {
                    if nm != old_m || no != old_o {
                        if let Some(pb) = st.playback.as_mut() {
                            pb.bus_contact_mode = nm;
                            pb.bus_oral_role = no;
                        }
                        rage_anim::set_oral_face_suppression(nm == 2);
                        let erect = st.partner_erection;
                        emit_vam_scene_state(g, &mut st, true, a0, a1, nm, no, erect, &sname);
                    }
                }
            }
        }

        // Sync scene music/SFX & VAMMoan voice triggers to live clip time!
        if phase == PlayPhase::Active {
            let (cm, or) = st
                .playback
                .as_ref()
                .map(|p| (p.bus_contact_mode, p.bus_oral_role))
                .unwrap_or((0, 0));
            vam_audio::tick_sync(clip_time, now_ms, paired_active, cm, or);
            update_live_audio_hud(g, &mut st, now_ms);
        } else if st.hud_visible_now {
            let _ = g.clear_help_text();
            st.hud_visible_now = false;
        }

        // End-of-clip: either auto-advance seamlessly to the next clip in this `.var` archive
        // (`RepeatMode::Sequential`) or smoothly blend out (`RepeatMode::PlayOnce`)!
        if !loop_anim && phase == PlayPhase::Active && clip_time >= clip_dur {
            if let Some(next_ci) = next_sequential_clip(repeat_mode, clip_idx, total_clips) {
                viper::log!(
                    "vam-anim: sequential .var playlist advancing clip {}/{} -> {}/{}",
                    clip_idx + 1,
                    total_clips,
                    next_ci + 1,
                    total_clips
                );
                // Drop RefCell borrow before starting the next clip cleanly on the same anchor/peds.
                drop(st);
                let _ = start_clip_playback(g, &st_rc, src_idx, next_ci);
                return Ok(Flow::Continue);
            }
            viper::log!("vam-anim: blending out (clip finished)");
            begin_blend_out(g, &mut st, now_ms);
        }

        Ok(Flow::Continue)
    });
    state.borrow_mut().tick_task = Some(id);
}

// =================================================================================================
// VIper Standardized Mod Menu (`MenuHandler`)
// =================================================================================================

#[cfg(not(test))]
struct VamAnimMenu {
    state: Rc<RefCell<ModState>>,
}

#[cfg(not(test))]
impl VamAnimMenu {
    fn build_main_rows(&self) -> Vec<Row> {
        let st = self.state.borrow();
        let diag = rage_anim::diagnostics();
        let dur = st.active_clip().map(|c| c.duration_sec);
        let pb = st.playback.as_ref();

        let browse_detail = if st.sources.is_empty() {
            String::from("0 files")
        } else {
            let loaded = st.total_loaded_clips();
            if loaded > 0 {
                format!("{} files ({loaded} clips)", st.sources.len())
            } else {
                format!("{} files", st.sources.len())
            }
        };

        let (play_label, play_detail) = if let Some(p) = pb {
            (
                "Stop Animation",
                format!(
                    "{} / {}",
                    format_mmss(p.clip_time_sec),
                    format_mmss(dur.unwrap_or(0.0))
                ),
            )
        } else if st.last_selected_clip.is_some() {
            ("Play Last Clip", String::from("PLAY"))
        } else {
            ("Play / Stop", String::from("Pick clip first"))
        };

        let (target_label, target_detail, target_desc) = match st.playback_mode {
            PlaybackMode::Solo => (
                "Target Ped",
                st.target_mode.label(),
                "Solo target: play VaM animations on the Player ped or the nearest living on-foot NPC (within 20m).",
            ),
            PlaybackMode::Paired => (
                "Partner Finder",
                st.partner_mode.label(),
                "Paired partner: Auto prioritizes Story Companions (Jason/Lucia) then nearest follower/NPC within 20m.",
            ),
        };

        let root_str = match st.root_motion {
            RootMotionMode::InPlace => "In-Place",
            RootMotionMode::Full => "Full",
        };

        let spacing_str = format!("{:+.2} m", st.spacing_m());
        let height_str = format!("{:+.2} m", st.height_m());
        let hand_margin_str = format!("+{:.1} cm", st.hand_margin_mm() as f32 * 0.1);

        vec![
            Row::submenu("Browse Animations")
                .detail(browse_detail)
                .description(
                    "Browse VaM .var, .json, and .vama files in <game>\\mods\\vam_anims\\ or %LOCALAPPDATA%\\VIper\\vam_anims\\.",
                ),
            Row::action(play_label)
                .detail(play_detail)
                .description("Plays the last chosen VaM clip or smoothly blends out the currently active animation."),
            Row::action("Playback Mode")
                .detail(st.playback_mode.label())
                .description("Solo plays Actor A on one ped. Paired (2-Person) synchronizes BOTH VaM Person atoms on You + a nearby Partner NPC!"),
            Row::action(target_label)
                .detail(target_detail)
                .description(target_desc),
            Row::toggle("Swap Roles (A <-> B)", st.swap_roles)
                .description("Paired mode: OFF = You play Actor A (dancer) & Partner plays Actor B. ON = You play Actor B & Partner plays Actor A."),
            Row::action("Partner Spacing")
                .detail(spacing_str)
                .description("Fine-tune Paired partner distance (-0.20 m to +0.20 m) for height/body-pack differences. Updates live during playback!"),
            Row::action("Partner Height")
                .detail(height_str)
                .description("Fine-tune Paired partner vertical height (-0.16 m to +0.16 m) for heels/seats/terrain. Updates live during playback!"),
            Row::toggle("Partner Erection", st.partner_erection)
                .description("Paired mode: notifies Spicy Manager via VIper Bus (vam:scene_state) to enable male erection + Penis Magnet during paired scenes."),
            Row::action("Repeat / Playlist")
                .detail(st.repeat_mode.label())
                .description("Loop Clip repeats current clip; Sequential (.var) auto-advances through every clip in the archive; Play Once stops after one play."),
            Row::action("Playback Speed")
                .detail(format!("{:.2}x", st.speed()))
                .description("Cycle playback speed (0.25x to 2.00x)."),
            Row::action("Root Motion")
                .detail(root_str)
                .description("Solo: In-Place keeps the ped anchored; Full applies VaM stage travel. (Paired mode always uses Full relative alignment.)"),
            Row::toggle("Facial Expressions", st.facial_enabled)
                .description("Drive GTA VI native FaceEngine channels (eyelids, jaw, brows, lips) from VaM Face layers."),
            Row::toggle("Body Hand Clearance", st.hand_clearance)
                .description("Keeps wrists, palms, forearms & elbows clear of self breasts, belly, glutes/butt, hips, thighs & head — auto-fitted to live Model Replacement VaM/CBBE meshes!"),
            Row::toggle("Partner Body Clearance", st.partner_clearance)
                .description("Paired mode: keeps BOTH actors' hands/forearms outside each other's bodies and gently keeps riding knees/thighs outside partner's hips!"),
            Row::action("Hand Clearance Margin")
                .detail(hand_margin_str)
                .description("Extra body-surface clearance padding (+0.0 cm to +5.0 cm) for curvier VaM/CBBE presets. Updates live during playback!"),
            Row::toggle("Scene Audio (Music)", st.music_enabled)
                .description("Plays VaM scene music, drums & SFX triggers (.ogg/.mp3/.wav inside .var packages or Custom/Sounds/) synced to the animation timeline!"),
            Row::action("Music Volume")
                .detail(format!("{}%", st.music_vol_pct()))
                .description("Cycle scene music & SFX volume (0% to 100%). Updates live during playback!"),
            Row::action("VAMMoan Engine")
                .detail(st.vm_engine.label())
                .description("Choose active voice engine: Auto (Prefer V2), VAMMoan 1, VAMMoan 2, or Off. Keeps V1 and V2 voices completely separate!"),
            Row::toggle("Scene-Driven VAMMoan (.var)", st.scene_driven_vammoan)
                .description("ON = VaM scenes automatically use the author's exact V1/V2 engine, voice persona, pitch, volume & Timeline triggers from the .var! OFF = force your manual settings."),
            Row::toggle("VAMMoan for VISF / Intimacy", st.visf_vammoan)
                .description("Drives 3-channel unison VAMMoan (vocals + slaps/squishes + oral/cunnilingus SFX) from Spicy Manager's live VISF/Hot-CofVIe arousal, thrust & depth signals."),
            Row::toggle("VAMMoan Lip-Sync", st.lipsync_enabled)
                .description("Real-time PCM vocal lip-sync driving GTA VI's native FaceEngine jaw & lips on both VaM and VISF scenes (automatically yields during oral wraparound!)."),
            Row::toggle("Live Arousal & Audio HUD", st.audio_hud_enabled)
                .description("Shows live VAMMoan engine/persona, activity/stage, arousal %, tier, thrust/depth, active [VOC/SLP/ORL] channels, lip-sync % & last .var trigger. Also bindable as toggle_hud."),
            Row::submenu("VAMMoan 1 Settings")
                .detail(Self::format_pack_summary(0, &st.vm_packs[0]))
                .description("Configure VAMMoan 1 (hazmhox.vammoan.*.var & loose voices): isolated Voice Persona picker, Volume, Pitch, Breathing, Blowjob, Intensity Min/Max, Cadence, Orgasm & Squish SFX."),
            Row::submenu("VAMMoan 2 Settings")
                .detail(Self::format_pack_summary(1, &st.vm_packs[1]))
                .description("Configure VAMMoan 2 (hazmhox.vammoan2*.var): isolated Voice Persona picker, Volume, Pitch, Breathing, Blowjob, Intensity Min/Max, Cadence, Orgasm & Squish SFX."),
            Row::toggle("Cancel on Move", st.cancel_on_move)
                .description("Automatically blend out and unlock peds when pressing WASD, moving the stick, jumping, aiming, or entering a vehicle."),
            Row::action("Rescan mods\\vam_anims\\")
                .detail("SCAN")
                .description(
                    "Rescan <game>\\mods\\vam_anims\\ and %LOCALAPPDATA%\\VIper\\vam_anims\\ for newly dropped .var/.json/.vama files.",
                ),
            Row::action("Diagnostics")
                .detail(format_diag_detail(&diag, pb))
                .description(format_diag_description(&diag, pb, dur)),
        ]
    }

    fn build_files_page(&self) -> Page {
        let st = self.state.borrow();
        let rows = if st.sources.is_empty() {
            vec![Row::action("No .var / .json files found")
                .detail("EMPTY")
                .description("Drop VaM .var packages or scene .json files into <game>\\mods\\vam_anims\\ and select Rescan.")]
        } else {
            st.sources
                .iter()
                .map(|src| {
                    let mb = (src.file.size as f32) / (1024.0 * 1024.0);
                    let badge = if let Some(arch) = &src.loaded {
                        let any_2p = arch.clips.iter().any(|c| c.partner.is_some());
                        if any_2p {
                            format!("{} clips [2P]", arch.clips.len())
                        } else {
                            format!("{} clips", arch.clips.len())
                        }
                    } else if src.has_vama_cache {
                        format!("[VAMA] {mb:.1} MB")
                    } else {
                        format!(".{} {mb:.1} MB", src.file.ext)
                    };
                    let title = src
                        .loaded
                        .as_ref()
                        .map(|a| a.scene_title.clone())
                        .unwrap_or_else(|| src.file.stem.clone());
                    let desc = if let Some(err) = &src.last_error {
                        format!("Last error: {err}")
                    } else if src.has_vama_cache {
                        format!("{} (instant .vama cache ready)", src.file.file_name)
                    } else {
                        format!("{} (first open stream-parses and caches .vama)", src.file.file_name)
                    };
                    Row::submenu(title).detail(badge).description(desc)
                })
                .collect()
        };
        Page::new(PAGE_FILES, "VaM Animation Archives", rows).with_search()
    }

    fn build_clips_page(&self, source_idx: usize) -> Option<Page> {
        let st = self.state.borrow();
        let src = st.sources.get(source_idx)?;
        let arch = src.loaded.as_ref()?;
        let active_pair = st.playback.as_ref().map(|p| (p.source_idx, p.clip_idx));
        let rows: Vec<Row> = arch
            .clips
            .iter()
            .enumerate()
            .map(|(ci, cl)| {
                let label = if cl.segment.is_empty() {
                    cl.name.clone()
                } else {
                    format!("{} - {}", cl.segment, cl.name)
                };
                let (detail, actors_desc) = if let Some(ref partner) = cl.partner {
                    let dist = sqrt_f32(
                        partner.rel_pos_r[0] * partner.rel_pos_r[0]
                            + partner.rel_pos_r[1] * partner.rel_pos_r[1],
                    );
                    let b_frames = partner.clip.frames.len();
                    let b_kind = if b_frames > 1 { "anim" } else { "pose" };
                    (
                        format!("{} | 2P", format_mmss(cl.duration_sec)),
                        format!(
                            "2 Actors: {} + {} ({b_kind}, {dist:.2}m)",
                            cl.actor_name, partner.actor_name
                        ),
                    )
                } else {
                    (
                        format!("{} | {}c", format_mmss(cl.duration_sec), cl.controller_count()),
                        format!("1 Actor: {}", cl.actor_name),
                    )
                };
                let desc = format!(
                    "{actors_desc} | Duration {} ({} frames @ {:.0} Hz) | {} IK ctrls | Fingers={} | Face={} | Loop={}",
                    format_mmss(cl.duration_sec),
                    cl.frames.len(),
                    cl.fps,
                    cl.controller_count(),
                    if cl.has_fingers { "YES" } else { "NO" },
                    if cl.has_face { "YES" } else { "NO" },
                    if cl.looped { "YES" } else { "NO" },
                );
                let is_playing = active_pair == Some((source_idx, ci));
                Row::action(label)
                    .detail(detail)
                    .description(desc)
                    .marked(is_playing)
            })
            .collect();
        Some(Page::new(PAGE_CLIPS, arch.scene_title.clone(), rows).with_search())
    }

    fn format_pack_summary(pack_idx: usize, cfg: &VamMoanPackSettings) -> String {
        let info = vam_audio::pack_ui_info(pack_idx);
        if !info.active_persona.is_empty() {
            format!("{} | {}%", info.active_persona, cfg.volume_pct)
        } else if cfg.persona.eq_ignore_ascii_case("auto") {
            format!("Auto (F) | {}%", cfg.volume_pct)
        } else {
            format!("{} | {}%", cfg.persona, cfg.volume_pct)
        }
    }

    fn build_vammoan_pack_page(&self, pack_idx: usize) -> Page {
        let st = self.state.borrow();
        let cfg = &st.vm_packs[pack_idx];
        let info = vam_audio::pack_ui_info(pack_idx);
        let title = if pack_idx == 0 {
            "VAMMoan 1 Settings"
        } else {
            "VAMMoan 2 Settings"
        };
        let page_id = if pack_idx == 0 { PAGE_VM1 } else { PAGE_VM2 };

        let persona_detail = if cfg.persona.eq_ignore_ascii_case("auto") {
            if !info.active_persona.is_empty() {
                let tag = info.active_kind.map(|k| k.short_tag()).unwrap_or("F");
                format!("Auto -> {} ({tag})", info.active_persona)
            } else {
                String::from("Auto (Female)")
            }
        } else {
            let tag = info
                .personas
                .iter()
                .find(|(n, _)| n.eq_ignore_ascii_case(&cfg.persona))
                .map(|(_, k)| k.short_tag())
                .unwrap_or("?");
            format!("{} ({tag})", cfg.persona)
        };

        let persona_desc = if info.personas.is_empty() {
            format!(
                "No {} voice pack scanned yet. Drop hazmhox.vammoan*.var into mods\\vam_anims\\ and select Rescan.",
                if pack_idx == 0 { "VAMMoan 1" } else { "VAMMoan 2" }
            )
        } else {
            let preview: Vec<String> = info
                .personas
                .iter()
                .take(8)
                .map(|(n, k)| format!("{n}({})", k.short_tag()))
                .collect();
            format!(
                "Strictly isolates ONE voice persona (never mixing voices!). Auto always picks a natural Female voice. Discovered ({}): {} | Loaded: {} vocal, {} SFX",
                info.personas.len(),
                preview.join(", "),
                info.vocal_clips,
                info.sfx_clips,
            )
        };

        let rows = vec![
            Row::action("Voice Persona")
                .detail(persona_detail)
                .description(persona_desc),
            Row::action("Master Volume")
                .detail(format!("{}%", cfg.volume_pct))
                .description("Master voice volume for this VAMMoan engine (0% to 100%). Updates live!"),
            Row::action("Pitch Shift")
                .detail(format!("{:.2}x", cfg.pitch_pct as f32 * 0.01))
                .description("Fine-tune voice pitch (0.75x deeper to 1.30x higher)."),
            Row::toggle("Breathing", cfg.breathing_enabled)
                .description("Enable mouth & nose breathing/panting sounds during idle/foreplay."),
            Row::action("Breathing Volume")
                .detail(format!("{}%", cfg.breathing_vol_pct))
                .description("Relative volume of breathing sounds (0% to 100%)."),
            Row::toggle("Blowjob Vocals", cfg.blowjob_enabled)
                .description("Enable oral/blowjob vocal clips during oral animations and VISF oral stages."),
            Row::action("Min Intensity")
                .detail(format!("Tier {}", cfg.intensity_min))
                .description("Minimum moan intensity tier (0=Subtle .. 4=Heavy). Clamps softer moans upward."),
            Row::action("Max Intensity")
                .detail(format!("Tier {}", cfg.intensity_max))
                .description("Maximum moan intensity tier (0=Subtle .. 4=Heavy). Caps loud moans smoothly."),
            Row::action("Moan Cadence")
                .detail(format!("{:.1} s", cfg.cadence_ms as f32 * 0.001))
                .description("Base cooldown between vocal clips (0.6s fast .. 3.2s relaxed; 1.4s default)."),
            Row::toggle("Orgasm Vocals", cfg.orgasm_enabled)
                .description("Enable climax/orgasm vocal loops when triggered by VaM or VISF climax."),
            Row::toggle("Squish / Slap SFX", cfg.squish_enabled)
                .description("Enable wet squish & skin slap SFX during active oral/penetration thrusts."),
            Row::action("Squish / Slap Volume")
                .detail(format!("{}%", cfg.squish_vol_pct))
                .description("Relative volume of squish & slap SFX (0% to 100%)."),
        ];
        Page::new(page_id, title, rows)
    }

    fn persist_pack_settings(g: &Game<'_>, pack_idx: usize, cfg: &VamMoanPackSettings) {
        let pref = if pack_idx == 0 { "vm1" } else { "vm2" };
        let s = g.store();
        let _ = s.set(&format!("vam_anim.{pref}_persona"), cfg.persona.as_str());
        let _ = s.set(&format!("vam_anim.{pref}_vol"), cfg.volume_pct as i64);
        let _ = s.set(&format!("vam_anim.{pref}_pitch"), cfg.pitch_pct as i64);
        let _ = s.set(
            &format!("vam_anim.{pref}_breathing"),
            if cfg.breathing_enabled { "true" } else { "false" },
        );
        let _ = s.set(&format!("vam_anim.{pref}_breathing_vol"), cfg.breathing_vol_pct as i64);
        let _ = s.set(
            &format!("vam_anim.{pref}_blowjob"),
            if cfg.blowjob_enabled { "true" } else { "false" },
        );
        let _ = s.set(&format!("vam_anim.{pref}_int_min"), cfg.intensity_min as i64);
        let _ = s.set(&format!("vam_anim.{pref}_int_max"), cfg.intensity_max as i64);
        let _ = s.set(&format!("vam_anim.{pref}_cadence_ms"), cfg.cadence_ms as i64);
        let _ = s.set(
            &format!("vam_anim.{pref}_orgasm"),
            if cfg.orgasm_enabled { "true" } else { "false" },
        );
        let _ = s.set(
            &format!("vam_anim.{pref}_squish"),
            if cfg.squish_enabled { "true" } else { "false" },
        );
        let _ = s.set(&format!("vam_anim.{pref}_squish_vol"), cfg.squish_vol_pct as i64);
    }

    fn handle_pack_toggle(&self, g: &Game<'_>, menu: &mut Menu, pack_idx: usize, row: usize, on: bool) {
        let (eng, vm0, vm1, roots) = {
            let mut st = self.state.borrow_mut();
            let p = &mut st.vm_packs[pack_idx];
            match row {
                VM_ROW_BREATHING => p.breathing_enabled = on,
                VM_ROW_BLOWJOB => p.blowjob_enabled = on,
                VM_ROW_ORGASM => p.orgasm_enabled = on,
                VM_ROW_SQUISH => p.squish_enabled = on,
                _ => return,
            }
            Self::persist_pack_settings(g, pack_idx, p);
            (st.vm_engine, st.vm_packs[0].clone(), st.vm_packs[1].clone(), st.roots.clone())
        };
        vam_audio::apply_vammoan_config(eng, &vm0, &vm1, &roots);
        if let Some(p) = menu.page_mut() {
            *p = self.build_vammoan_pack_page(pack_idx);
        }
    }

    fn handle_pack_select(&self, g: &Game<'_>, menu: &mut Menu, pack_idx: usize, row: usize) {
        let cycle_u32 = |cur: u32, presets: &[u32]| -> u32 {
            let pos = presets.iter().position(|&v| v == cur).unwrap_or(0);
            presets[(pos + 1) % presets.len()]
        };
        let (eng, vm0, vm1, roots, note) = {
            let mut st = self.state.borrow_mut();
            let p = &mut st.vm_packs[pack_idx];
            let note = match row {
                VM_ROW_PERSONA => {
                    let info = vam_audio::pack_ui_info(pack_idx);
                    if info.personas.is_empty() {
                        p.persona = String::from("auto");
                        String::from("No voice personas discovered in this pack.")
                    } else if p.persona.eq_ignore_ascii_case("auto") {
                        p.persona = info.personas[0].0.clone();
                        format!("Voice Persona: {}", p.persona)
                    } else if let Some(idx) = info
                        .personas
                        .iter()
                        .position(|(n, _)| n.eq_ignore_ascii_case(&p.persona))
                    {
                        if idx + 1 < info.personas.len() {
                            p.persona = info.personas[idx + 1].0.clone();
                            format!("Voice Persona: {}", p.persona)
                        } else {
                            p.persona = String::from("auto");
                            String::from("Voice Persona: Auto (Female)")
                        }
                    } else {
                        p.persona = String::from("auto");
                        String::from("Voice Persona: Auto (Female)")
                    }
                }
                VM_ROW_VOLUME => {
                    p.volume_pct = cycle_u32(p.volume_pct, VOLUME_PRESETS_PCT);
                    format!("Volume: {}%", p.volume_pct)
                }
                VM_ROW_PITCH => {
                    p.pitch_pct = cycle_u32(p.pitch_pct, PITCH_PRESETS_PCT);
                    format!("Pitch Shift: {:.2}x", p.pitch_pct as f32 * 0.01)
                }
                VM_ROW_BREATHING_VOL => {
                    p.breathing_vol_pct = cycle_u32(p.breathing_vol_pct, VOLUME_PRESETS_PCT);
                    format!("Breathing Volume: {}%", p.breathing_vol_pct)
                }
                VM_ROW_INT_MIN => {
                    p.intensity_min = (p.intensity_min + 1) % 5;
                    if p.intensity_min > p.intensity_max {
                        p.intensity_max = p.intensity_min;
                    }
                    format!("Min Intensity: Tier {}", p.intensity_min)
                }
                VM_ROW_INT_MAX => {
                    p.intensity_max = (p.intensity_max + 1) % 5;
                    if p.intensity_max < p.intensity_min {
                        p.intensity_min = p.intensity_max;
                    }
                    format!("Max Intensity: Tier {}", p.intensity_max)
                }
                VM_ROW_CADENCE => {
                    p.cadence_ms = cycle_u32(p.cadence_ms, CADENCE_PRESETS_MS);
                    format!("Moan Cadence: {:.1} s", p.cadence_ms as f32 * 0.001)
                }
                VM_ROW_SQUISH_VOL => {
                    p.squish_vol_pct = cycle_u32(p.squish_vol_pct, VOLUME_PRESETS_PCT);
                    format!("Squish / Slap Volume: {}%", p.squish_vol_pct)
                }
                _ => return,
            };
            Self::persist_pack_settings(g, pack_idx, p);
            (
                st.vm_engine,
                st.vm_packs[0].clone(),
                st.vm_packs[1].clone(),
                st.roots.clone(),
                note,
            )
        };
        vam_audio::apply_vammoan_config(eng, &vm0, &vm1, &roots);
        let _ = g.notify(&note);
        if let Some(p) = menu.page_mut() {
            *p = self.build_vammoan_pack_page(pack_idx);
        }
    }
}

#[cfg(not(test))]
impl MenuHandler for VamAnimMenu {
    fn open(&mut self, g: &Game<'_>) -> Result<Page> {
        {
            let mut st = self.state.borrow_mut();
            st.menu_open = true;
            if !st.scanned_once {
                st.rescan();
            }
            st.last_menu_refresh_ms = g.now_ms();
        }
        Ok(Page::new(
            PAGE_MAIN,
            format!("VaM Animation Player v{MOD_VERSION}"),
            self.build_main_rows(),
        ))
    }

    fn event(&mut self, g: &Game<'_>, menu: &mut Menu, event: Event) -> Result<()> {
        match event {
            Event::Closed => {
                self.state.borrow_mut().menu_open = false;
            }
            Event::Left { .. } => {
                if let Some(p) = menu.page_mut() {
                    if p.id == PAGE_MAIN {
                        p.set_rows(self.build_main_rows());
                    }
                }
            }
            Event::Toggled { page: PAGE_MAIN, row, on } => {
                let mut swapped_while_playing = false;
                {
                    let mut st = self.state.borrow_mut();
                    match row {
                        ROW_SWAP_ROLES => {
                            st.swap_roles = on;
                            let _ = g.store().set(K_SWAP_ROLES, if on { "true" } else { "false" });
                            if st.playback.as_ref().is_some_and(|p| p.paired_active) {
                                swapped_while_playing = true;
                            }
                        }
                        ROW_PARTNER_ERECTION => {
                            st.partner_erection = on;
                            let _ = g
                                .store()
                                .set(K_PARTNER_ERECTION, if on { "true" } else { "false" });
                            if let Some(p) = st.playback.as_ref().filter(|p| p.paired_active) {
                                let (a0, a1, cm, or, sn) = (
                                    p.bus_actor0_ped,
                                    p.bus_actor1_ped,
                                    p.bus_contact_mode,
                                    p.bus_oral_role,
                                    p.stage_name.clone(),
                                );
                                emit_vam_scene_state(g, &mut st, true, a0, a1, cm, or, on, &sn);
                            }
                        }
                        ROW_FACIAL => {
                            st.facial_enabled = on;
                            let _ = g.store().set(K_FACIAL, if on { "true" } else { "false" });
                            sync_live_render_options(g, &st);
                        }
                        ROW_HAND_CLEARANCE => {
                            st.hand_clearance = on;
                            let _ = g
                                .store()
                                .set(K_HAND_CLEARANCE, if on { "true" } else { "false" });
                            rage_anim::set_hand_clearance(on);
                        }
                        ROW_PARTNER_CLEARANCE => {
                            st.partner_clearance = on;
                            let _ = g
                                .store()
                                .set(K_PARTNER_CLEARANCE, if on { "true" } else { "false" });
                            rage_anim::set_partner_clearance(on);
                        }
                        ROW_MUSIC_ENABLED => {
                            st.music_enabled = on;
                            let _ = g
                                .store()
                                .set(K_MUSIC_ENABLED, if on { "true" } else { "false" });
                            vam_audio::set_music_enabled(on);
                        }
                        ROW_SCENE_DRIVEN_VAMMOAN => {
                            st.scene_driven_vammoan = on;
                            let _ = g.store().set(
                                K_SCENE_DRIVEN_VAMMOAN,
                                if on { "true" } else { "false" },
                            );
                            vam_audio::set_scene_driven_vammoan(on);
                        }
                        ROW_VISF_VAMMOAN => {
                            st.visf_vammoan = on;
                            let _ = g
                                .store()
                                .set(K_VISF_VAMMOAN, if on { "true" } else { "false" });
                            vam_audio::set_visf_vammoan_enabled(on);
                        }
                        ROW_LIPSYNC => {
                            st.lipsync_enabled = on;
                            let _ = g
                                .store()
                                .set(K_LIPSYNC, if on { "true" } else { "false" });
                            vam_audio::set_lipsync_enabled(on);
                            if !on {
                                rage_anim::set_visf_lipsync_target(0, false);
                            }
                        }
                        ROW_AUDIO_HUD => {
                            st.audio_hud_enabled = on;
                            let _ = g
                                .store()
                                .set(K_AUDIO_HUD, if on { "true" } else { "false" });
                            if !on && st.hud_visible_now {
                                let _ = g.clear_help_text();
                                st.hud_visible_now = false;
                            }
                        }
                        ROW_CANCEL_MOVE => {
                            st.cancel_on_move = on;
                            let _ = g.store().set(K_CANCEL_MOVE, if on { "true" } else { "false" });
                        }
                        _ => {}
                    }
                }
                if swapped_while_playing {
                    let active = self.state.borrow().playback.as_ref().map(|p| (p.source_idx, p.clip_idx));
                    if let Some((si, ci)) = active {
                        start_clip_playback(g, &self.state, si, ci)?;
                    }
                }
                if let Some(p) = menu.page_mut() {
                    p.set_rows(self.build_main_rows());
                }
            }
            Event::Toggled { page: PAGE_VM1, row, on } => {
                self.handle_pack_toggle(g, menu, 0, row, on);
            }
            Event::Toggled { page: PAGE_VM2, row, on } => {
                self.handle_pack_toggle(g, menu, 1, row, on);
            }
            Event::Selected { page: PAGE_MAIN, row } => match row {
                ROW_BROWSE => {
                    if !self.state.borrow().scanned_once {
                        self.state.borrow_mut().rescan();
                    }
                    menu.push(self.build_files_page());
                }
                ROW_PLAY_STOP => {
                    let action = {
                        let st = self.state.borrow();
                        if st.playback.is_some() {
                            None
                        } else {
                            st.last_selected_clip
                        }
                    };
                    if let Some((si, ci)) = action {
                        start_clip_playback(g, &self.state, si, ci)?;
                    } else if self.state.borrow().playback.is_some() {
                        begin_blend_out(g, &mut self.state.borrow_mut(), g.now_ms());
                        let _ = g.notify("Stopping VaM animation...");
                    } else {
                        menu.push(self.build_files_page());
                    }
                    if let Some(p) = menu.page_mut() {
                        if p.id == PAGE_MAIN {
                            p.set_rows(self.build_main_rows());
                        }
                    }
                }
                ROW_PLAYBACK_MODE => {
                    let next = {
                        let mut st = self.state.borrow_mut();
                        st.playback_mode = st.playback_mode.toggled();
                        st.playback_mode
                    };
                    let _ = g.store().set(K_PLAYBACK_MODE, next.as_str());
                    let _ = g.notify(&format!("Playback Mode: {}", next.label()));
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(self.build_main_rows());
                    }
                }
                ROW_TARGET => {
                    let mode = self.state.borrow().playback_mode;
                    match mode {
                        PlaybackMode::Solo => {
                            let next = {
                                let mut st = self.state.borrow_mut();
                                st.target_mode = st.target_mode.toggled();
                                st.target_mode
                            };
                            let _ = g.store().set(K_TARGET, next.as_str());
                        }
                        PlaybackMode::Paired => {
                            let next = {
                                let mut st = self.state.borrow_mut();
                                st.partner_mode = st.partner_mode.toggled();
                                st.partner_mode
                            };
                            let _ = g.store().set(K_PARTNER_MODE, next.as_str());
                        }
                    }
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(self.build_main_rows());
                    }
                }
                ROW_SPACING => {
                    let (idx, sp) = {
                        let mut st = self.state.borrow_mut();
                        st.spacing_idx = (st.spacing_idx + 1) % SPACING_PRESETS.len();
                        apply_live_partner_offset(g, &mut st);
                        (st.spacing_idx, st.spacing_m())
                    };
                    let _ = g.store().set(K_SPACING_IDX, idx);
                    let _ = g.notify(&format!("Partner Spacing: {sp:+.2} m"));
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(self.build_main_rows());
                    }
                }
                ROW_HEIGHT => {
                    let (idx, hm) = {
                        let mut st = self.state.borrow_mut();
                        st.height_idx = (st.height_idx + 1) % HEIGHT_PRESETS.len();
                        apply_live_partner_offset(g, &mut st);
                        (st.height_idx, st.height_m())
                    };
                    let _ = g.store().set(K_HEIGHT_IDX, idx);
                    let _ = g.notify(&format!("Partner Height: {hm:+.2} m"));
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(self.build_main_rows());
                    }
                }
                ROW_LOOP => {
                    let next = {
                        let mut st = self.state.borrow_mut();
                        st.repeat_mode = st.repeat_mode.cycled();
                        sync_live_render_options(g, &st);
                        st.repeat_mode
                    };
                    let _ = g.store().set(K_LOOP, next.as_str());
                    let _ = g.notify(&format!("Repeat / Playlist: {}", next.label()));
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(self.build_main_rows());
                    }
                }
                ROW_SPEED => {
                    let (idx, sp) = {
                        let mut st = self.state.borrow_mut();
                        st.speed_idx = (st.speed_idx + 1) % SPEED_PRESETS.len();
                        sync_live_render_options(g, &st);
                        (st.speed_idx, st.speed())
                    };
                    let _ = g.store().set(K_SPEED_IDX, idx);
                    let _ = g.notify(&format!("Playback Speed: {sp:.2}x"));
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(self.build_main_rows());
                    }
                }
                ROW_ROOT_MOTION => {
                    let next = {
                        let mut st = self.state.borrow_mut();
                        st.root_motion = match st.root_motion {
                            RootMotionMode::InPlace => RootMotionMode::Full,
                            RootMotionMode::Full => RootMotionMode::InPlace,
                        };
                        sync_live_render_options(g, &st);
                        st.root_motion
                    };
                    let _ = g.store().set(
                        K_ROOT_MOTION,
                        if next == RootMotionMode::Full { "full" } else { "in_place" },
                    );
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(self.build_main_rows());
                    }
                }
                ROW_HAND_MARGIN => {
                    let (idx, mm) = {
                        let mut st = self.state.borrow_mut();
                        st.hand_margin_idx = (st.hand_margin_idx + 1) % HAND_MARGIN_PRESETS_MM.len();
                        let mm = st.hand_margin_mm();
                        rage_anim::set_hand_margin_mm(mm);
                        (st.hand_margin_idx, mm)
                    };
                    let _ = g.store().set(K_HAND_MARGIN_IDX, idx);
                    let _ = g.notify(&format!("Hand Clearance Margin: +{:.1} cm", mm as f32 * 0.1));
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(self.build_main_rows());
                    }
                }
                ROW_MUSIC_VOL => {
                    let (idx, pct) = {
                        let mut st = self.state.borrow_mut();
                        st.music_vol_idx = (st.music_vol_idx + 1) % VOLUME_PRESETS_PCT.len();
                        let pct = st.music_vol_pct();
                        vam_audio::set_music_volume_pct(pct);
                        (st.music_vol_idx, pct)
                    };
                    let _ = g.store().set(K_MUSIC_VOL_IDX, idx);
                    let _ = g.notify(&format!("Music Volume: {pct}%"));
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(self.build_main_rows());
                    }
                }
                ROW_VM_ENGINE => {
                    let (eng, vm0, vm1, roots) = {
                        let mut st = self.state.borrow_mut();
                        st.vm_engine = st.vm_engine.cycled();
                        (
                            st.vm_engine,
                            st.vm_packs[0].clone(),
                            st.vm_packs[1].clone(),
                            st.roots.clone(),
                        )
                    };
                    let _ = g.store().set(K_VM_ENGINE, eng.as_str());
                    vam_audio::apply_vammoan_config(eng, &vm0, &vm1, &roots);
                    let _ = g.notify(&format!("VAMMoan Engine: {}", eng.label()));
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(self.build_main_rows());
                    }
                }
                ROW_VM1_SETTINGS => {
                    let roots = self.state.borrow().roots.clone();
                    vam_audio::ensure_voices_scanned(&roots);
                    menu.push(self.build_vammoan_pack_page(0));
                }
                ROW_VM2_SETTINGS => {
                    let roots = self.state.borrow().roots.clone();
                    vam_audio::ensure_voices_scanned(&roots);
                    menu.push(self.build_vammoan_pack_page(1));
                }
                ROW_RESCAN => {
                    let (count, roots) = {
                        let mut st = self.state.borrow_mut();
                        st.rescan();
                        (st.sources.len(), st.roots.clone())
                    };
                    vam_audio::rescan_voices(&roots);
                    let _ = g.notify(&format!("Found {count} VaM animation file(s)."));
                    if let Some(p) = menu.page_mut() {
                        p.set_rows(self.build_main_rows());
                    }
                }
                ROW_DIAGNOSTICS => {
                    let diag = rage_anim::diagnostics();
                    let st = self.state.borrow();
                    let desc = format_diag_description(
                        &diag,
                        st.playback.as_ref(),
                        st.active_clip().map(|c| c.duration_sec),
                    );
                    viper::log!("vam-anim: diagnostics | {desc}");
                    let _ = g.notify(&format_diag_detail(&diag, st.playback.as_ref()));
                }
                _ => {}
            },
            Event::Selected { page: PAGE_VM1, row } => {
                self.handle_pack_select(g, menu, 0, row);
            }
            Event::Selected { page: PAGE_VM2, row } => {
                self.handle_pack_select(g, menu, 1, row);
            }
            Event::Selected { page: PAGE_FILES, row } => {
                let len = self.state.borrow().sources.len();
                if row < len {
                    let res = {
                        let mut st = self.state.borrow_mut();
                        st.browsing_source_idx = row;
                        st.ensure_source_loaded(row).map(|a| a.clips.len())
                    };
                    match res {
                        Ok(n) if n > 0 => {
                            if let Some(cp) = self.build_clips_page(row) {
                                menu.push(cp);
                            }
                        }
                        Ok(_) => {
                            let _ = g.notify("No Timeline body clips found in that file.");
                        }
                        Err(e) => {
                            viper::log!("vam-anim: failed to parse archive: {e}");
                            let _ = g.notify(&format!("Load error: {e}"));
                            if let Some(p) = menu.page_mut() {
                                *p = self.build_files_page();
                            }
                        }
                    }
                }
            }
            Event::Selected { page: PAGE_CLIPS, row } => {
                let src_idx = self.state.borrow().browsing_source_idx;
                start_clip_playback(g, &self.state, src_idx, row)?;
                if let Some(cp) = self.build_clips_page(src_idx) {
                    if let Some(p) = menu.page_mut() {
                        *p = cp;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn tick(&mut self, g: &Game<'_>, menu: &mut Menu) {
        let now = g.now_ms();
        let is_open = menu.is_open();
        let on_main = menu.page().is_some_and(|p| p.id == PAGE_MAIN);
        let refresh = {
            let mut st = self.state.borrow_mut();
            st.menu_open = is_open;
            // Only refresh menu rows on tick while actively playing (zero idle UI churn!).
            if on_main
                && st.playback.is_some()
                && now.saturating_sub(st.last_menu_refresh_ms) >= MENU_REFRESH_MS
            {
                st.last_menu_refresh_ms = now;
                true
            } else {
                false
            }
        };
        if refresh {
            if let Some(p) = menu.page_mut() {
                if p.id == PAGE_MAIN {
                    p.set_rows(self.build_main_rows());
                }
            }
        }
    }
}

#[cfg(not(test))]
fn register(m: &mut Mod) {
    let state = Rc::new(RefCell::new(ModState::default()));

    // Standardized VIper Mod Menu (auto-assigned F5-F12 in Key Bindings; never hardcode F#).
    m.mod_menu(VamAnimMenu {
        state: Rc::clone(&state),
    });

    // Optional unbound Play/Stop toggle action for direct rebinding in Key Bindings.
    {
        let st = Rc::clone(&state);
        m.action("play_stop", Key::None, move |g| {
            let (playing, last) = {
                let s = st.borrow();
                (s.playback.is_some(), s.last_selected_clip)
            };
            if playing {
                begin_blend_out(g, &mut st.borrow_mut(), g.now_ms());
                let _ = g.notify("Stopping VaM animation...");
            } else if let Some((si, ci)) = last {
                start_clip_playback(g, &st, si, ci)?;
            } else {
                let _ = g.notify("Open VaM Animation Player menu to pick a clip first.");
            }
            Ok(())
        });
    }

    // Optional unbound hotkey action to toggle the Live Arousal & Audio HUD overlay on the fly!
    {
        let st = Rc::clone(&state);
        m.action("toggle_hud", Key::None, move |g| {
            let new_on = {
                let mut s = st.borrow_mut();
                s.audio_hud_enabled = !s.audio_hud_enabled;
                let on = s.audio_hud_enabled;
                let _ = g.store().set(K_AUDIO_HUD, if on { "true" } else { "false" });
                if !on && s.hud_visible_now {
                    let _ = g.clear_help_text();
                    s.hud_visible_now = false;
                }
                on
            };
            let _ = g.notify(if new_on {
                "Live Arousal & Audio HUD: ON"
            } else {
                "Live Arousal & Audio HUD: OFF"
            });
            Ok(())
        });
    }

    // Initialize defaults and scan `mods\vam_anims\` (zero game hooks installed until first Play!).
    {
        let st = Rc::clone(&state);
        m.on_start(move |g| {
            {
                let mut s = st.borrow_mut();
                load_persisted_settings(g, &mut s);
                s.rescan();
                let redacted: Vec<String> = s.roots.iter().map(|r| fs_scan::redact_user_path(r)).collect();
                viper::log!(
                    "vam-anim: v{MOD_VERSION} ready ({} files in {:?}; hooks install lazily on Play)",
                    s.sources.len(),
                    redacted
                );
            }
            Ok(())
        });
    }

    // Subscribe to Appearance Menu & Model Replacement rebuild events so stripping/changing
    // clothes or VaM body packs mid-animation immediately pauses that slot (0 hook writes during
    // drawable/skeleton/crFrameData reconstruction) and atomically rebinds after 250 ms debounce!
    for ev_name in ["am:wardrobe_changed", "mr:body_pack_changed"] {
        let st = Rc::clone(&state);
        m.on(ev_name, move |g, ev| {
            let ped_addr = ev.args.int(0).unwrap_or(0).max(0) as usize;
            let now_ms = g.now_ms();
            if let Ok(mut s) = st.try_borrow_mut() {
                if let Some(pb) = s.playback.as_mut() {
                    let hits = schedule_wardrobe_rebind(
                        &mut pb.slot_rebind_after_ms,
                        pb.slot0_ped_addr,
                        pb.slot1_ped_addr,
                        pb.paired_active,
                        ped_addr,
                        now_ms,
                    );
                    for slot_idx in 0..2 {
                        if hits[slot_idx] {
                            rage_anim::pause_slot_for_wardrobe(slot_idx);
                            viper::log!(
                                "vam-anim: paused slot={slot_idx} on {ev_name} (ped={ped_addr:#x}); rebinding in {WARDROBE_REBIND_DEBOUNCE_MS}ms"
                            );
                        }
                    }
                }
            }
            Ok(())
        });
    }

    // Subscribe to Spicy Manager's live VISF / BBC / Hot-CofVIe audio telemetry (`spicy:audio_state`)
    // to drive 3-channel unison VAMMoan + optional facial-only Lip-Sync & Live Arousal HUD when
    // no VaM animation is active (with 2.5 s stale auto-stop!).
    {
        let st = Rc::clone(&state);
        m.on("spicy:audio_state", move |g, ev| {
            let Some(payload) = ev.args.str(0) else {
                return Ok(());
            };
            let Some(parsed) = vam_audio::SpicyAudioState::parse(payload) else {
                return Ok(());
            };
            let now_ms = g.now_ms();
            let suppress_oral = parsed.oral_role == 1
                || parsed.oral_role == 3
                || (parsed.oral && parsed.oral_role != 2);
            let (need_task, want_lipsync) = if let Ok(s) = st.try_borrow() {
                let active = vam_audio::on_spicy_audio_state(
                    parsed,
                    &s.roots,
                    now_ms,
                    s.playback.is_some(),
                );
                (active, active && s.lipsync_enabled && s.playback.is_none())
            } else {
                (false, false)
            };
            if want_lipsync {
                let sk = find_visf_lipsync_skel(g);
                if sk != 0 && rage_anim::ensure_expr_hook_installed() {
                    rage_anim::set_visf_lipsync_target(sk, suppress_oral);
                }
            } else {
                rage_anim::set_visf_lipsync_target(0, false);
            }
            if need_task {
                let spawn_now = st
                    .try_borrow()
                    .map(|s| s.spicy_audio_task.is_none())
                    .unwrap_or(false);
                if spawn_now {
                    let st_tick = Rc::clone(&st);
                    let id = g.every(200, move |g| {
                        let now = g.now_ms();
                        let vam_playing = st_tick
                            .try_borrow()
                            .map(|s| s.playback.is_some())
                            .unwrap_or(false);
                        let keep = vam_audio::tick_spicy_audio(now, vam_playing);
                        if !keep {
                            rage_anim::set_visf_lipsync_target(0, false);
                            if let Ok(mut s) = st_tick.try_borrow_mut() {
                                if s.hud_visible_now && s.playback.is_none() {
                                    let _ = g.clear_help_text();
                                    s.hud_visible_now = false;
                                }
                                s.spicy_audio_task = None;
                            }
                            return Ok(Flow::Stop);
                        }
                        if let Ok(mut s) = st_tick.try_borrow_mut() {
                            if !vam_playing {
                                update_live_audio_hud(g, &mut s, now);
                            }
                        }
                        Ok(Flow::Continue)
                    });
                    if let Ok(mut s) = st.try_borrow_mut() {
                        s.spicy_audio_task = Some(id);
                    }
                }
            }
            Ok(())
        });
    }

    // Clean teardown for hot reload & exit (always unfreeze & restore collision on paired peds!).
    {
        let st = Rc::clone(&state);
        m.on_unload(move |g| {
            let mut s = st.borrow_mut();
            if let Some(id) = s.tick_task.take() {
                let _ = g.cancel(id);
            }
            if let Some(id) = s.spicy_audio_task.take() {
                let _ = g.cancel(id);
            }
            if s.hud_visible_now {
                let _ = g.clear_help_text();
                s.hud_visible_now = false;
            }
            rage_anim::set_visf_lipsync_target(0, false);
            stop_playback_now(g, &mut s);
            vam_audio::shutdown();
            emit_vam_scene_inactive(g, &mut s, true);
            rage_anim::uninstall_hooks();
            viper::log!("vam-anim: unloaded cleanly");
            Ok(())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_folds_sibling_vama_cache_onto_source() {
        let scanned = alloc::vec![
            ScannedFile {
                path: String::from("C:\\Game\\mods\\vam_anims\\dance.var"),
                file_name: String::from("dance.var"),
                stem: String::from("dance"),
                ext: String::from("var"),
                size: 1000,
                modified: 55,
            },
            ScannedFile {
                path: String::from("C:\\Game\\mods\\vam_anims\\dance.vama"),
                file_name: String::from("dance.vama"),
                stem: String::from("dance"),
                ext: String::from("vama"),
                size: 200,
                modified: 56,
            },
            ScannedFile {
                path: String::from("C:\\Game\\mods\\vam_anims\\solo.vama"),
                file_name: String::from("solo.vama"),
                stem: String::from("solo"),
                ext: String::from("vama"),
                size: 150,
                modified: 57,
            },
        ];
        let sources = build_library_sources(scanned);
        assert_eq!(sources.len(), 2);
        assert_eq!(sources[0].file.stem, "dance");
        assert!(sources[0].has_vama_cache);
        assert_eq!(sources[1].file.stem, "solo");
        assert!(sources[1].has_vama_cache);
    }

    #[test]
    fn blend_in_and_blend_out_curves_are_smooth() {
        assert!((compute_blend_weight(PlayPhase::Active, 0, 0, 1.0, 250) - 0.0).abs() < 1e-6);
        assert!((compute_blend_weight(PlayPhase::Active, 125, 0, 1.0, 250) - 0.5).abs() < 1e-4);
        assert!((compute_blend_weight(PlayPhase::Active, 250, 0, 1.0, 250) - 1.0).abs() < 1e-6);
        assert!((compute_blend_weight(PlayPhase::BlendingOut, 250, 0, 0.8, 250) - 0.8).abs() < 1e-6);
        assert!((compute_blend_weight(PlayPhase::BlendingOut, 250, 125, 0.8, 250) - 0.4).abs() < 1e-4);
        assert!((compute_blend_weight(PlayPhase::BlendingOut, 250, 250, 0.8, 250) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn format_mmss_handles_edge_cases() {
        assert_eq!(format_mmss(0.0), "00:00");
        assert_eq!(format_mmss(247.0), "04:07");
        assert_eq!(format_mmss(-5.0), "00:00");
        assert_eq!(format_mmss(f32::NAN), "00:00");
    }

    #[test]
    fn paired_world_placement_preserves_relative_geometry_across_swap_roles_and_spacing() {
        let anchor = [120.5, -44.2, 12.0];
        let hdg = 1.15f32; // arbitrary heading in radians
        let rel = [0.25, -1.70, 0.0]; // e.g. Partner B sitting 1.70m behind Actor A
        let rel_yaw = core::f32::consts::PI; // facing opposite

        // 1. Normal mode: Player = Actor 0 at anchor, Partner = Actor 1
        let (p0_a, h0_a, p1_a, h1_a) =
            compute_paired_world_placement(anchor, hdg, rel, rel_yaw, false, 0.0);
        assert_eq!(p0_a, anchor);
        assert!((h0_a - wrap_angle_rad(hdg)).abs() < 1e-5);
        assert_eq!(p1_a[2], anchor[2]);

        // Transform (p1 - p0) back into Actor 0's local frame: must equal `rel`!
        let local_a = Quat::from_rot_z(-h0_a).rotate([p1_a[0] - p0_a[0], p1_a[1] - p0_a[1], 0.0]);
        assert!((local_a[0] - rel[0]).abs() < 1e-4, "local_a={local_a:?}");
        assert!((local_a[1] - rel[1]).abs() < 1e-4, "local_a={local_a:?}");
        assert!((wrap_angle_rad(h1_a - h0_a) - wrap_angle_rad(rel_yaw)).abs() < 1e-4);

        // 2. Swapped roles: Player stays at anchor as Actor 1, Partner placed as Actor 0!
        let (p0_b, h0_b, p1_b, h1_b) =
            compute_paired_world_placement(anchor, hdg, rel, rel_yaw, true, 0.0);
        assert_eq!(p1_b, anchor);
        assert!((h1_b - wrap_angle_rad(hdg)).abs() < 1e-5);

        // Relative vector (Actor 0 -> Actor 1) in Actor 0's local frame must be IDENTICAL!
        let local_b = Quat::from_rot_z(-h0_b).rotate([p1_b[0] - p0_b[0], p1_b[1] - p0_b[1], 0.0]);
        assert!((local_b[0] - rel[0]).abs() < 1e-4, "local_b={local_b:?}");
        assert!((local_b[1] - rel[1]).abs() < 1e-4, "local_b={local_b:?}");
        assert!((wrap_angle_rad(h1_b - h0_b) - wrap_angle_rad(rel_yaw)).abs() < 1e-4);

        // 3. Spacing nudge (+0.15 m increases separation by exactly 0.15 m along separation axis).
        let base_dist = sqrt_f32(rel[0] * rel[0] + rel[1] * rel[1]);
        let (p0_n, _, p1_n, _) =
            compute_paired_world_placement(anchor, hdg, rel, rel_yaw, false, 0.15);
        let nudged_dist = sqrt_f32(
            (p1_n[0] - p0_n[0]) * (p1_n[0] - p0_n[0])
                + (p1_n[1] - p0_n[1]) * (p1_n[1] - p0_n[1]),
        );
        assert!((nudged_dist - (base_dist + 0.15)).abs() < 1e-4);
    }

    #[test]
    fn vam_scene_state_classification_and_male_actor_ordering() {
        // Foreplay / dance / lap dance
        assert_eq!(classify_vam_scene_contact("012 Cyber Striptease", "Segment 1 / Anim A1"), (1, 0));
        assert_eq!(classify_vam_scene_contact("049 Confident - Part 3", "Anim 1"), (1, 0));
        assert_eq!(classify_vam_scene_contact("Lap Dance Club", "Clip 1"), (1, 0));

        // Oral (FemaleToMale, MaleToFemale, Mutual69)
        assert_eq!(classify_vam_scene_contact("Blowjob Scene", "Part 1"), (2, 1));
        assert_eq!(classify_vam_scene_contact("Oral M2F Cunnilingus", "Clip 2"), (2, 2));
        assert_eq!(classify_vam_scene_contact("Hot 69 Session", "Loop"), (2, 3));

        // Vaginal
        assert_eq!(classify_vam_scene_contact("Cowgirl Ride", "Fast"), (3, 0));
        assert_eq!(classify_vam_scene_contact("Missionary Passion", "Main"), (3, 0));
        assert_eq!(classify_vam_scene_contact("Doggy Style", "Slow"), (3, 0));

        // Anal (must NOT false-trigger on "Final" or "Canal"!)
        assert_eq!(classify_vam_scene_contact("Anal Play", "Clip 1"), (4, 0));
        assert_eq!(classify_vam_scene_contact("Final Canal Walk", "Pose 1"), (0, 0));

        // Actor ordering: male ALWAYS in actor0_ped when paired & one is male!
        assert_eq!(resolve_bus_actors(true, 0x1000, false, 0x2000, true), (0x2000, 0x1000));
        assert_eq!(resolve_bus_actors(true, 0x2000, true, 0x1000, false), (0x2000, 0x1000));
        assert_eq!(resolve_bus_actors(false, 0x1000, false, 0x2000, true), (0x1000, 0));
        assert!(is_male_model_hash(HASH_LEAD_MAN));
        assert!(is_female_model_hash(HASH_LEAD_WOMAN));
        assert!(is_companion_model_hash(HASH_LEAD_MAN));
        assert!(is_companion_model_hash(HASH_LEAD_WOMAN));
        assert!(is_male_actor_name("TheDUDE"));
        assert!(!is_male_actor_name("Girl"));
    }

    #[test]
    fn partner_z_offset_defaults_ground_aligned_and_clamps_fine_tune() {
        assert_eq!(compute_partner_z_offset(0.0), 0.0);
        assert!((compute_partner_z_offset(0.06) - 0.06).abs() < 1e-6);
        assert!((compute_partner_z_offset(-0.08) - (-0.08)).abs() < 1e-6);
        assert!((compute_partner_z_offset(2.0) - 0.30).abs() < 1e-6);
        assert!((compute_partner_z_offset(-2.0) - (-0.30)).abs() < 1e-6);
        assert_eq!(compute_partner_z_offset(f32::NAN), 0.0);
    }

    #[test]
    fn wardrobe_and_body_pack_events_debounce_and_target_correct_slot() {
        let mut deadlines = [0u64; 2];
        let ped_lucia = 0x26248_86C0usize;
        let ped_jason = 0x26248_85C0usize;

        // Unrelated background NPC wardrobe event must be ignored!
        assert_eq!(
            schedule_wardrobe_rebind(&mut deadlines, ped_lucia, ped_jason, true, 0x9999_0000, 1000),
            [false, false]
        );
        assert_eq!(deadlines, [0, 0]);

        // Lucia strips mid-animation -> only Slot 0 pauses & debounces +250 ms; Slot 1 keeps dancing!
        assert_eq!(
            schedule_wardrobe_rebind(&mut deadlines, ped_lucia, ped_jason, true, ped_lucia, 1000),
            [true, false]
        );
        assert_eq!(deadlines, [1250, 0]);

        // 80 ms later Model Replacement emits `mr:body_pack_changed(ped_lucia)` -> refreshes debounce!
        assert_eq!(
            schedule_wardrobe_rebind(&mut deadlines, ped_lucia, ped_jason, true, ped_lucia, 1080),
            [true, false]
        );
        assert_eq!(deadlines, [1330, 0]);

        // Broadcast `ped_addr == 0` pauses BOTH active slots!
        assert_eq!(
            schedule_wardrobe_rebind(&mut deadlines, ped_lucia, ped_jason, true, 0, 2000),
            [true, true]
        );
        assert_eq!(deadlines, [2250, 2250]);
    }

    #[test]
    fn paired_anchor_drift_guard_triggers_beyond_5cm_and_ignores_jitter_or_nan() {
        let exp = [100.0, -250.0, 24.5];
        // Tiny sub-5 cm float jitter must NOT re-pin.
        assert!(!paired_anchor_drift_exceeds([100.01, -250.02, 24.51], exp, PAIRED_MAX_DRIFT_M));
        assert!(!paired_anchor_drift_exceeds([100.049, -250.0, 24.5], exp, PAIRED_MAX_DRIFT_M));
        // > 5 cm drift (e.g. phone script yanking Lucia 2.9 m away!) MUST trigger re-pin.
        assert!(paired_anchor_drift_exceeds([100.06, -250.0, 24.5], exp, PAIRED_MAX_DRIFT_M));
        assert!(paired_anchor_drift_exceeds([102.9, -250.0, 24.5], exp, PAIRED_MAX_DRIFT_M));
        assert!(paired_anchor_drift_exceeds([100.0, -250.0, 24.58], exp, PAIRED_MAX_DRIFT_M));
        // Non-finite coords fail safely without teleporting to NaN.
        assert!(!paired_anchor_drift_exceeds([f32::NAN, -250.0, 24.5], exp, PAIRED_MAX_DRIFT_M));
    }

    #[test]
    fn live_paired_contact_detects_oral_vaginal_and_foreplay_with_hysteresis() {
        let male_hip = [0.0, 0.0, 0.50];
        let male_fwd = [0.0, -1.0, 0.0]; // facing -Y toward standing/kneeling female

        // 1. Standing 1.5 m away -> falls back to static Foreplay (1, 0)
        assert_eq!(
            classify_live_paired_contact(1, 1, 0, [0.0, -1.5, 1.05], Some([0.0, -1.4, 1.55]), male_hip, male_fwd),
            (1, 0)
        );

        // 2. Lap dance / cowgirl (hip within 0.25 m of male pelvis, head high above) -> Vaginal (3, 0)!
        assert_eq!(
            classify_live_paired_contact(1, 1, 0, [0.0, -0.15, 0.70], Some([0.0, -0.12, 1.25]), male_hip, male_fwd),
            (3, 0)
        );

        // 3. Segment 3 kneeling oral (head within 0.26 m of male groin, hips 0.65 m back) -> Oral FemaleToMale (2, 1)!
        assert_eq!(
            classify_live_paired_contact(1, 1, 0, [0.0, -0.65, 0.30], Some([0.0, -0.26, 0.64]), male_hip, male_fwd),
            (2, 1)
        );

        // 4. Hysteresis: once in Oral (2), head pulling back briefly to 0.55 m stays locked in Oral (2, 1)!
        assert_eq!(
            classify_live_paired_contact(2, 1, 0, [0.0, -0.80, 0.30], Some([0.0, -0.58, 0.75]), male_hip, male_fwd),
            (2, 1)
        );
        // Once in Vaginal (3), bouncing up to 0.50 m stays locked in Vaginal (3, 0)!
        assert_eq!(
            classify_live_paired_contact(3, 1, 0, [0.0, -0.15, 0.98], Some([0.0, -0.12, 1.50]), male_hip, male_fwd),
            (3, 0)
        );
        // Cowgirl forward lean (prev_mode=3, d_hip=0.35 m, d_head=0.29 m) MUST NOT flicker into Oral!
        assert_eq!(
            classify_live_paired_contact(3, 1, 0, [0.0, -0.15, 0.84], Some([0.0, -0.18, 0.83]), male_hip, male_fwd),
            (3, 0)
        );
        // Pulling back past 0.62 m exits cleanly back to Foreplay (1, 0)
        assert_eq!(
            classify_live_paired_contact(2, 1, 0, [0.0, -1.10, 0.50], Some([0.0, -0.95, 0.95]), male_hip, male_fwd),
            (1, 0)
        );
    }

    #[test]
    fn sequential_playlist_mode_and_pause_watch_invariants() {
        // 1. RepeatMode cycle + legacy bool parsing + sequential advance
        assert_eq!(RepeatMode::parse("true"), RepeatMode::LoopClip);
        assert_eq!(RepeatMode::parse("false"), RepeatMode::PlayOnce);
        assert_eq!(RepeatMode::parse("sequential"), RepeatMode::Sequential);
        assert_eq!(RepeatMode::LoopClip.cycled(), RepeatMode::Sequential);
        assert_eq!(RepeatMode::Sequential.cycled(), RepeatMode::PlayOnce);
        assert_eq!(RepeatMode::PlayOnce.cycled(), RepeatMode::LoopClip);

        assert_eq!(next_sequential_clip(RepeatMode::Sequential, 0, 5), Some(1));
        assert_eq!(next_sequential_clip(RepeatMode::Sequential, 3, 5), Some(4));
        assert_eq!(next_sequential_clip(RepeatMode::Sequential, 4, 5), None);
        assert_eq!(next_sequential_clip(RepeatMode::LoopClip, 0, 5), None);
        assert_eq!(next_sequential_clip(RepeatMode::PlayOnce, 0, 5), None);

        // 2. GamePauseWatch detects frozen GET_GAME_TIMER cleanly and resumes immediately!
        let mut pw = GamePauseWatch::new();
        assert!(!pw.update(1000, 1_000_000));
        assert!(!pw.update(1016, 1_016_000)); // ticking normally
        assert!(!pw.update(1016, 1_100_000)); // 84 ms still (< 120 ms)
        assert!(pw.update(1016, 1_140_000));  // 124 ms frozen -> PAUSED!
        assert!(pw.update(1016, 5_000_000));  // still in pause menu
        assert!(!pw.update(1032, 5_016_000)); // game timer advanced -> RESUMED immediately!
    }
}
