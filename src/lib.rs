//! VaM Animation Player (`viper_vam_anim_player`): plays Virt-A-Mate (VaM)
//! `AcidBubbles.Timeline` animations (`.var` / `.json`) directly on GTA VI peds
//! (both vanilla peds and VaM body packs) via pre-expression RAGE 9 `crFrame` injection
//! (`crExpressions::ProcessAll` @ `0x0011_B580`), live ped-adaptive analytical 2-bone limb IK,
//! 30-bone finger retargeting, native FaceEngine expressions, and `.vama` binary caching.

#![cfg_attr(not(test), no_std)]
#![cfg_attr(test, allow(dead_code))]

extern crate alloc;

mod fs_scan;
mod ik_solver;
mod math3d;
mod rage_anim;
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
use viper::{Flow, Game, Key, Mod, Ped, Result, TaskId};
#[cfg(test)]
use viper::TaskId;

use crate::fs_scan::{cache_path_for, ScannedFile};
use crate::ik_solver::{PedBindRig, RootMotionMode};
#[cfg(not(test))]
use crate::math3d::abs_f32;
use crate::math3d::smoothstep01;
#[cfg(not(test))]
use crate::rage_anim::HookState;
use crate::rage_anim::AnimHookDiagnostics;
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
const MAX_SOURCE_READ_BYTES: usize = 320 * 1024 * 1024;
const DEFAULT_BLEND_MS: u32 = 250;

const SPEED_PRESETS: &[f32] = &[0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00];

// Persistent store keys
const K_TARGET: &str = "vam_anim.target";
const K_LOOP: &str = "vam_anim.loop";
const K_SPEED_IDX: &str = "vam_anim.speed_idx";
const K_ROOT_MOTION: &str = "vam_anim.root_motion";
const K_FACIAL: &str = "vam_anim.facial";
const K_CANCEL_MOVE: &str = "vam_anim.cancel_move";

// Menu page IDs
const PAGE_MAIN: u32 = 0;
const PAGE_FILES: u32 = 1;
const PAGE_CLIPS: u32 = 2;

// Main page row indices
const ROW_BROWSE: usize = 0;
const ROW_PLAY_STOP: usize = 1;
const ROW_TARGET: usize = 2;
const ROW_LOOP: usize = 3;
const ROW_SPEED: usize = 4;
const ROW_ROOT_MOTION: usize = 5;
const ROW_FACIAL: usize = 6;
const ROW_CANCEL_MOVE: usize = 7;
const ROW_RESCAN: usize = 8;
const ROW_DIAGNOSTICS: usize = 9;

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
    phase: PlayPhase,
    clip_time_sec: f32,
    elapsed_in_ms: u64,
    blend_out_start_ms: u64,
    blend_out_from_w: f32,
    last_tick_us: u64,
    target_mode: TargetMode,
    /// Locked ped pointer for `NearestNpc` so the dancing NPC stays locked throughout the clip.
    locked_ped_addr: usize,
    last_skel_ptr: usize,
    bind_rig: PedBindRig,
}

struct ModState {
    roots: Vec<String>,
    sources: Vec<LibrarySource>,
    browsing_source_idx: usize,
    last_selected_clip: Option<(usize, usize)>,
    playback: Option<ActivePlayback>,
    target_mode: TargetMode,
    loop_anim: bool,
    speed_idx: usize,
    root_motion: RootMotionMode,
    facial_enabled: bool,
    cancel_on_move: bool,
    blend_ms: u32,
    tick_task: Option<TaskId>,
    last_menu_refresh_ms: u64,
    menu_open: bool,
    scanned_once: bool,
}

impl Default for ModState {
    fn default() -> Self {
        Self {
            roots: Vec::new(),
            sources: Vec::new(),
            browsing_source_idx: 0,
            last_selected_clip: None,
            playback: None,
            target_mode: TargetMode::Player,
            loop_anim: true,
            speed_idx: 3, // 1.00x
            root_motion: RootMotionMode::InPlace,
            facial_enabled: true,
            cancel_on_move: true,
            blend_ms: DEFAULT_BLEND_MS,
            tick_task: None,
            last_menu_refresh_ms: 0,
            menu_open: false,
            scanned_once: false,
        }
    }
}

impl ModState {
    #[inline]
    fn speed(&self) -> f32 {
        SPEED_PRESETS[self.speed_idx.min(SPEED_PRESETS.len() - 1)]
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
        format!("{hs} | {} | {hits} hits", format_mmss(p.clip_time_sec))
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
            "{} ({}/{}) Target={}",
            p.clip_label,
            format_mmss(p.clip_time_sec),
            format_mmss(dur),
            p.target_mode.label()
        ),
        _ => String::from("None"),
    };
    format!(
        "Hook={} (pose={}/{} upd={} hair={}/{} face={}/{} descs={}) | Clip={} | FaceDOFs={}/21 written={}",
        rage_anim::hook_state().label(),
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
fn load_persisted_settings(g: &Game<'_>, m_settings: &ModState, st: &mut ModState) {
    let _ = m_settings;
    // 1. Read launcher TOML `[mod]` defaults first.
    let cfg = g.settings();
    if let Some(t) = cfg.get("default_target") {
        st.target_mode = TargetMode::parse(&t);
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
    if let Some(b) = cfg.get_bool("default_loop") {
        st.loop_anim = b;
    }
    if let Some(b) = cfg.get_bool("default_facial") {
        st.facial_enabled = b;
    }
    if let Some(b) = cfg.get_bool("default_cancel_on_move") {
        st.cancel_on_move = b;
    }

    // 2. Overlay in-game store overrides (so in-game menu toggles survive restarts).
    let store = g.store();
    if let Some(t) = store.get(K_TARGET) {
        st.target_mode = TargetMode::parse(&t);
    }
    if let Some(b) = store.get_bool(K_LOOP) {
        st.loop_anim = b;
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
    if let Some(b) = store.get_bool(K_CANCEL_MOVE) {
        st.cancel_on_move = b;
    }
}

#[cfg(not(test))]
fn find_target_ped<'g>(g: &'g Game<'g>, mode: TargetMode, locked_addr: usize) -> Option<Ped<'g>> {
    match mode {
        TargetMode::Player => {
            let p = g.player().ok()?;
            if !p.is_alive() {
                return None;
            }
            // Player derefs to Ped; fetch matching Ped handle by address from pool or via nearby.
            let addr = p.address();
            g.peds().into_iter().find(|ped| ped.address() == addr)
        }
        TargetMode::NearestNpc => {
            let player_addr = g.player().ok().map(|p| p.address()).unwrap_or(0);
            let peds = g.nearby_peds(20.0).ok()?;
            if locked_addr != 0 {
                if let Some(found) = peds.iter().find(|p| p.address() == locked_addr && p.is_alive()) {
                    // Return owned matching ped.
                    let target_a = found.address();
                    return peds.into_iter().find(|p| p.address() == target_a);
                }
                return None;
            }
            let me_pos = g.player().ok()?.position().ok()?;
            let mut best_addr = 0usize;
            let mut best_d2 = f32::MAX;
            for ped in &peds {
                if ped.address() == player_addr || !ped.is_alive() {
                    continue;
                }
                if ped.death_state().map(|d| d.is_dead()).unwrap_or(true) {
                    continue;
                }
                if ped.vehicle().ok().flatten().is_some() {
                    continue;
                }
                if let Ok(pos) = ped.position() {
                    let dx = pos.x - me_pos.x;
                    let dy = pos.y - me_pos.y;
                    let dz = pos.z - me_pos.z;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_addr = ped.address();
                    }
                }
            }
            if best_addr == 0 {
                return None;
            }
            peds.into_iter().find(|p| p.address() == best_addr)
        }
    }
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
    if st.playback.is_some() {
        rage_anim::update_render_options(
            monotonic_now_us(g),
            st.loop_anim,
            st.speed(),
            st.root_motion,
            st.facial_enabled,
        );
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

    let (target_mode, clip_label, clip_clone, loop_anim, speed, root_motion, facial, blend_ms) = {
        let mut st = state.borrow_mut();
        let arch = match st.ensure_source_loaded(source_idx) {
            Ok(a) => a,
            Err(e) => {
                viper::log!("vam-anim: load failed: {e}");
                let _ = g.notify(&format!("Failed to load animation: {e}"));
                return Ok(());
            }
        };
        let Some(cl) = arch.clips.get(clip_idx) else {
            return Ok(());
        };
        let lbl = if cl.segment.is_empty() {
            cl.name.clone()
        } else {
            format!("{} / {}", cl.segment, cl.name)
        };
        let clip_clone = cl.clone();
        (
            st.target_mode,
            lbl,
            clip_clone,
            st.loop_anim,
            st.speed(),
            st.root_motion,
            st.facial_enabled,
            st.blend_ms,
        )
    };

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
    let rig = rage_anim::read_ped_bind_rig(skel);
    let now_us = monotonic_now_us(g);
    let ped_addr = ped.address();

    // Hand clip + live rig directly to the render-FPS solver (60–120 FPS inside PoseAndUpdateFused!).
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
            phase: PlayPhase::Active,
            clip_time_sec: 0.0,
            elapsed_in_ms: 0,
            blend_out_start_ms: 0,
            blend_out_from_w: 1.0,
            last_tick_us: now_us,
            target_mode,
            locked_ped_addr: ped_addr,
            last_skel_ptr: skel,
            bind_rig: rig,
        });
    }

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
            target_mode,
            locked_addr,
            cancel_on_move,
            menu_open,
            speed,
            loop_anim,
            blend_ms,
            elapsed_in_ms,
        ) = {
            let pb = st.playback.as_ref().unwrap();
            (
                pb.target_mode,
                pb.locked_ped_addr,
                st.cancel_on_move,
                st.menu_open,
                st.speed(),
                st.loop_anim,
                st.blend_ms,
                pb.elapsed_in_ms,
            )
        };

        let Some(ped) = find_target_ped(g, target_mode, locked_addr) else {
            viper::log!("vam-anim: stopped (target ped lost)");
            rage_anim::clear_pose();
            st.playback = None;
            st.tick_task = None;
            return Ok(Flow::Stop);
        };

        // Immediately abort if dead or entered a vehicle.
        let dead = ped.death_state().map(|d| d.is_dead()).unwrap_or(false);
        let in_veh = ped.vehicle().ok().flatten().is_some();
        if dead || in_veh {
            viper::log!("vam-anim: stopped (dead={dead} in_veh={in_veh})");
            rage_anim::clear_pose();
            st.playback = None;
            st.tick_task = None;
            return Ok(Flow::Stop);
        }

        // Smooth cancel on player movement / combat input ONLY after startup grace period and
        // while the VIper menu is closed (prevents Xbox controller `A`/stick menu navigation from
        // immediately self-cancelling Play on tick 1!).
        if target_mode == TargetMode::Player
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

        // Refresh bind rig if ped skeleton rebuilt (e.g., outfit change or body pack swap).
        let Some(skel) = rage_anim::ped_skel_ptr(&ped) else {
            rage_anim::clear_pose();
            return Ok(Flow::Continue);
        };
        if let Some(pb) = st.playback.as_mut() {
            if pb.last_skel_ptr != skel {
                pb.last_skel_ptr = skel;
                let new_rig = rage_anim::read_ped_bind_rig(skel);
                pb.bind_rig = new_rig;
                rage_anim::update_render_rig(ped.address(), skel, new_rig);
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
            rage_anim::clear_pose();
            st.playback = None;
            st.tick_task = None;
            return Ok(Flow::Stop);
        }

        let Some(clip_dur) = st
            .sources
            .get(src_idx)
            .and_then(|s| s.loaded.as_ref())
            .and_then(|a| a.clips.get(clip_idx))
            .map(|clip| clip.duration_sec)
        else {
            rage_anim::clear_pose();
            st.playback = None;
            st.tick_task = None;
            return Ok(Flow::Stop);
        };

        // End-of-clip smooth blend-out when non-looping.
        if !loop_anim && phase == PlayPhase::Active && clip_time >= clip_dur {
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

        let root_str = match st.root_motion {
            RootMotionMode::InPlace => "In-Place",
            RootMotionMode::Full => "Full",
        };

        vec![
            Row::submenu("Browse Animations")
                .detail(browse_detail)
                .description(
                    "Browse VaM .var, .json, and .vama files in <game>\\mods\\vam_anims\\ or %LOCALAPPDATA%\\VIper\\vam_anims\\.",
                ),
            Row::action(play_label)
                .detail(play_detail)
                .description("Plays the last chosen VaM clip or smoothly blends out the currently active animation."),
            Row::action("Target Ped")
                .detail(st.target_mode.label())
                .description("Switch between playing VaM animations on the Player ped or the nearest living on-foot NPC (within 20m)."),
            Row::toggle("Loop Animation", st.loop_anim)
                .description("Repeat the active clip seamlessly when it reaches the end."),
            Row::action("Playback Speed")
                .detail(format!("{:.2}x", st.speed()))
                .description("Cycle playback speed (0.25x to 2.00x)."),
            Row::action("Root Motion")
                .detail(root_str)
                .description("In-Place keeps the ped anchored on the spot (preserving crouch/jump height). Full applies VaM stage travel."),
            Row::toggle("Facial Expressions", st.facial_enabled)
                .description("Drive GTA VI native FaceEngine channels (eyelids, jaw, brows, lips) from VaM Face layers."),
            Row::toggle("Cancel on Move", st.cancel_on_move)
                .description("Automatically blend out when pressing WASD, moving the stick, jumping, aiming, or entering a vehicle (paused while menu is open)."),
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
                        format!("{} clips", arch.clips.len())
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
                let detail = format!("{} | {}c", format_mmss(cl.duration_sec), cl.controller_count());
                let desc = format!(
                    "Duration {} ({} frames @ {:.0} Hz) | {} IK controllers | Fingers={} | Face={} | Loop={}",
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
                {
                    let mut st = self.state.borrow_mut();
                    match row {
                        ROW_LOOP => {
                            st.loop_anim = on;
                            let _ = g.store().set(K_LOOP, if on { "true" } else { "false" });
                            sync_live_render_options(g, &st);
                        }
                        ROW_FACIAL => {
                            st.facial_enabled = on;
                            let _ = g.store().set(K_FACIAL, if on { "true" } else { "false" });
                            sync_live_render_options(g, &st);
                        }
                        ROW_CANCEL_MOVE => {
                            st.cancel_on_move = on;
                            let _ = g.store().set(K_CANCEL_MOVE, if on { "true" } else { "false" });
                        }
                        _ => {}
                    }
                }
                if let Some(p) = menu.page_mut() {
                    p.set_rows(self.build_main_rows());
                }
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
                ROW_TARGET => {
                    let next = {
                        let mut st = self.state.borrow_mut();
                        st.target_mode = st.target_mode.toggled();
                        st.target_mode
                    };
                    let _ = g.store().set(K_TARGET, next.as_str());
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
                ROW_RESCAN => {
                    let count = {
                        let mut st = self.state.borrow_mut();
                        st.rescan();
                        st.sources.len()
                    };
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

    // Initialize defaults and scan `mods\vam_anims\` (zero game hooks installed until first Play!).
    {
        let st = Rc::clone(&state);
        m.on_start(move |g| {
            {
                let mut s = st.borrow_mut();
                let dummy = ModState::default();
                load_persisted_settings(g, &dummy, &mut s);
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

    // Clean teardown for hot reload & exit.
    {
        let st = Rc::clone(&state);
        m.on_unload(move |g| {
            let mut s = st.borrow_mut();
            if let Some(id) = s.tick_task.take() {
                let _ = g.cancel(id);
            }
            s.playback = None;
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
}
