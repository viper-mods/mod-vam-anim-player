//! Pre-expression RAGE 9 `crFrame` animation driver (`crExpressions::ProcessAll` @ `0x0011_B580`)
//! with automatic `crSkeleton_UpdateObjects` (`0x04DA_5740`) fallback, live `crSkeletonData`
//! bind-rig extraction, and lock-free 4-slot worker-thread ring buffers (`#![no_std]` + `alloc`).

use alloc::string::String;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::ik_solver::{
    joaat_lower, PedBindRig, SolvedPose, B_PELVIS, B_ROOT, CANON_BONE_HASHES, NUM_CANON_BONES,
    NUM_RAGE_FACE_OUTPUTS,
};
use crate::math3d::Quat;

// =================================================================================================
// 1. Verified GTA VI 1.0.2.1 RVAs, Prologues & RAGE 9 Track Hashes
// =================================================================================================

/// `crExpressions::ProcessAll(exprs, frame_proxy, ctx, scratch, u32, usize, ...)`
pub const RVA_CR_EXPR_PROCESS_ALL: u32 = 0x0011_B580;

/// Exact 16-byte position-independent prologue of `crExpressions::ProcessAll`:
/// `push rbp; push r15..rbx; sub rsp, 0x78`.
pub const PROLOGUE_CR_EXPR_PROCESS_ALL: [u8; 16] = [
    0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x78,
];

/// `crSkeleton::UpdateObjects` fallback RVA and verified 16-byte prologue:
/// `push r15..rbx; sub rsp, 0x128`.
pub const RVA_SKEL_UPDATE_OBJECTS: u32 = 0x04DA_5740;
pub const PROLOGUE_SKEL_UPDATE_OBJECTS: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x28,
];

/// RAGE 9 `crFrameData` track-type hashes (`joaat_lower` of track names).
pub const TRACK_BONE_ROTATION: u32 = joaat_lower("bonerotation");
pub const TRACK_BONE_TRANSLATION: u32 = joaat_lower("bonetranslation");
pub const TRACK_FACIAL_TRANSLATION: u32 = 0x364D_3BDB; // joaat("facialtranslation")
pub const TRACK_GENERIC_CONTROL: u32 = 0x2DEE_FADD; // joaat("genericcontrol")

/// RAGE 9 `crFrameData` DOF value formats (`anim_clips.py` + `face-values.md`).
pub const FMT_QUAT: u8 = 0;
pub const FMT_VEC3: u8 = 2;
pub const FMT_PAIR: u8 = 3;
pub const FMT_FLOAT: u8 = 4;

/// GenericControl switches enabling RAGE 9's FaceEngine facial layer (`1.0f`).
pub const FACE_SWITCH_IDS: [u32; 2] = [0xFA01_9324, 0x37FA_9CFD];

/// `crFrameProxy` / `crFrame` / `crFrameData` offsets (verified in GTA VI `1.0.2.1`).
const PROXY_OFF_SKEL: usize = 0x08;
const PROXY_OFF_FRAME: usize = 0x20;
const FRAME_OFF_VALUES: usize = 0x00;
const FRAME_OFF_DESC: usize = 0x08;
const DESC_OFF_ENTRIES: usize = 0x00;
const DESC_OFF_COUNT: usize = 0x30;
const DOF_ENTRY_SIZE: usize = 12;
const MAX_DOF_ENTRIES: usize = 4096;

/// `crSkeleton` offsets for the optional `crSkeleton::UpdateObjects` fallback.
const SKEL_BUFFER_OFF: usize = 0x00;
const SKEL_ACTIVE_BONES_OFF: usize = 0x1D8;
const TRANSFORM_V_SIZE: usize = 0x30;
const INVALID_OFF: u16 = u16::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookState {
    NotInstalled,
    ExprInstalled,
    ExprAlreadyHooked,
    SkelFallbackInstalled,
    PrologueMismatch,
    Failed,
}

impl HookState {
    pub const fn label(self) -> &'static str {
        match self {
            Self::NotInstalled => "Idle",
            Self::ExprInstalled => "crExpr Active",
            Self::ExprAlreadyHooked => "crExpr Shared",
            Self::SkelFallbackInstalled => "crSkel Fallback",
            Self::PrologueMismatch => "Prologue Mismatch",
            Self::Failed => "Hook Failed",
        }
    }
}

/// Live diagnostics surfaced in the in-game menu & logs.
#[derive(Clone, Copy, Debug, Default)]
pub struct AnimHookDiagnostics {
    #[allow(dead_code)]
    pub state_code: u8,
    pub expr_calls: u64,
    pub expr_hits: u64,
    pub dofs_written: u64,
    pub body_dofs_found: u32,
    pub face_dofs_found: u32,
    pub skel_hits: u64,
    pub using_skel_fallback: bool,
}

// =================================================================================================
// 2. Lock-Free Worker Ring Buffers (Published by Script Tick, Read by Worker Threads)
// =================================================================================================

#[derive(Clone, Copy)]
struct PosePlan {
    active: bool,
    weight: f32,
    pose: SolvedPose,
}

impl PosePlan {
    const EMPTY: Self = Self {
        active: false,
        weight: 0.0,
        pose: SolvedPose {
            bone_mask: 0,
            local_rot: [Quat::IDENTITY; NUM_CANON_BONES],
            world_delta: [Quat::IDENTITY; NUM_CANON_BONES],
            root_delta: [0.0; 3],
            face_active: false,
            face_writes: [crate::ik_solver::RageFaceWrite {
                id: 0,
                is_pair: false,
                x: 0.0,
                y: 0.0,
            }; NUM_RAGE_FACE_OUTPUTS],
        },
    };
}

/// Script-thread-validated float offsets inside a specific `crFrameData*` layout.
#[derive(Clone, Copy)]
pub(crate) struct ValidatedDesc {
    desc_ptr: usize,
    max_float_idx: usize,
    bone_rot_off: [u16; NUM_CANON_BONES],
    root_trans_off: u16,
    pelvis_trans_off: u16,
    face_off: [u16; NUM_RAGE_FACE_OUTPUTS],
    face_is_pair: [bool; NUM_RAGE_FACE_OUTPUTS],
    switch_off: [u16; 2],
    body_dofs: u32,
    face_dofs: u32,
}

impl ValidatedDesc {
    const EMPTY: Self = Self {
        desc_ptr: 0,
        max_float_idx: 0,
        bone_rot_off: [INVALID_OFF; NUM_CANON_BONES],
        root_trans_off: INVALID_OFF,
        pelvis_trans_off: INVALID_OFF,
        face_off: [INVALID_OFF; NUM_RAGE_FACE_OUTPUTS],
        face_is_pair: [false; NUM_RAGE_FACE_OUTPUTS],
        switch_off: [INVALID_OFF; 2],
        body_dofs: 0,
        face_dofs: 0,
    };
}

/// Cached `crSkeleton` bone slots + bind rotations for the optional `crSkeleton` fallback.
#[derive(Clone, Copy)]
struct SkelFallbackCache {
    skel_ptr: usize,
    active_bones: u32,
    slots: [u16; NUM_CANON_BONES],
    bind_rot: [Quat; NUM_CANON_BONES],
}

impl SkelFallbackCache {
    const EMPTY: Self = Self {
        skel_ptr: 0,
        active_bones: 0,
        slots: [INVALID_OFF; NUM_CANON_BONES],
        bind_rot: [Quat::IDENTITY; NUM_CANON_BONES],
    };
}

struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncCell<T> {}

static PLAN_RING: [SyncCell<PosePlan>; 4] = [
    SyncCell(UnsafeCell::new(PosePlan::EMPTY)),
    SyncCell(UnsafeCell::new(PosePlan::EMPTY)),
    SyncCell(UnsafeCell::new(PosePlan::EMPTY)),
    SyncCell(UnsafeCell::new(PosePlan::EMPTY)),
];
static PLAN_IDX: AtomicUsize = AtomicUsize::new(0);

static DESC_RING: [SyncCell<ValidatedDesc>; 4] = [
    SyncCell(UnsafeCell::new(ValidatedDesc::EMPTY)),
    SyncCell(UnsafeCell::new(ValidatedDesc::EMPTY)),
    SyncCell(UnsafeCell::new(ValidatedDesc::EMPTY)),
    SyncCell(UnsafeCell::new(ValidatedDesc::EMPTY)),
];
static DESC_IDX: AtomicUsize = AtomicUsize::new(0);

static SKEL_CACHE_RING: [SyncCell<SkelFallbackCache>; 2] = [
    SyncCell(UnsafeCell::new(SkelFallbackCache::EMPTY)),
    SyncCell(UnsafeCell::new(SkelFallbackCache::EMPTY)),
];
static SKEL_CACHE_IDX: AtomicUsize = AtomicUsize::new(0);

static HOOK_ACTIVE: AtomicBool = AtomicBool::new(false);
static IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
static TARGET_SKEL: AtomicUsize = AtomicUsize::new(0);
static SEEN_DESC_PTR: AtomicUsize = AtomicUsize::new(0);

static EXPR_TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);
static SKEL_TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);
static HOOK_STATE_CODE: AtomicU32 = AtomicU32::new(0);
static USING_SKEL_FALLBACK: AtomicBool = AtomicBool::new(false);

static EXPR_CALLS: AtomicU64 = AtomicU64::new(0);
static EXPR_HITS: AtomicU64 = AtomicU64::new(0);
static DOFS_WRITTEN: AtomicU64 = AtomicU64::new(0);
static SKEL_HITS: AtomicU64 = AtomicU64::new(0);
static BODY_DOFS_FOUND: AtomicU32 = AtomicU32::new(0);
static FACE_DOFS_FOUND: AtomicU32 = AtomicU32::new(0);

/// Formats a byte slice as uppercase spaced hex (`"55 41 57 ..."`).
pub fn hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(bytes.len() * 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xF) as usize] as char);
    }
    out
}

/// Checks whether `actual` matches `expected` or starts with a valid jump detour (`E9`/`FF 25`).
pub fn check_prologue_status(actual: &[u8], expected: &[u8]) -> &'static str {
    if actual.len() >= expected.len() && actual[..expected.len()] == *expected {
        return "match";
    }
    if actual.len() >= 2 && (actual[0] == 0xE9 || (actual[0] == 0xFF && actual[1] == 0x25)) {
        return "already_hooked";
    }
    "mismatch"
}

/// Publishes a new solved pose into the lock-free 4-slot ring buffer.
pub fn publish_pose(target_skel: usize, weight: f32, pose: &SolvedPose) {
    let next = (PLAN_IDX.load(Ordering::Relaxed) + 1) & 3;
    let w = if weight.is_finite() { weight.clamp(0.0, 1.0) } else { 0.0 };
    unsafe {
        *PLAN_RING[next].0.get() = PosePlan {
            active: target_skel != 0 && w > 1e-3,
            weight: w,
            pose: *pose,
        };
    }
    PLAN_IDX.store(next, Ordering::Release);
    TARGET_SKEL.store(target_skel, Ordering::Release);
}

/// Clears active animation output immediately.
pub fn clear_pose() {
    TARGET_SKEL.store(0, Ordering::Release);
    let next = (PLAN_IDX.load(Ordering::Relaxed) + 1) & 3;
    unsafe {
        *PLAN_RING[next].0.get() = PosePlan::EMPTY;
    }
    PLAN_IDX.store(next, Ordering::Release);
}

pub fn hook_state() -> HookState {
    match HOOK_STATE_CODE.load(Ordering::Acquire) {
        1 => HookState::ExprInstalled,
        2 => HookState::ExprAlreadyHooked,
        3 => HookState::SkelFallbackInstalled,
        4 => HookState::PrologueMismatch,
        5 => HookState::Failed,
        _ => HookState::NotInstalled,
    }
}

pub fn diagnostics() -> AnimHookDiagnostics {
    AnimHookDiagnostics {
        state_code: HOOK_STATE_CODE.load(Ordering::Acquire) as u8,
        expr_calls: EXPR_CALLS.load(Ordering::Relaxed),
        expr_hits: EXPR_HITS.load(Ordering::Relaxed),
        dofs_written: DOFS_WRITTEN.load(Ordering::Relaxed),
        body_dofs_found: BODY_DOFS_FOUND.load(Ordering::Relaxed),
        face_dofs_found: FACE_DOFS_FOUND.load(Ordering::Relaxed),
        skel_hits: SKEL_HITS.load(Ordering::Relaxed),
        using_skel_fallback: USING_SKEL_FALLBACK.load(Ordering::Acquire),
    }
}

// =================================================================================================
// 3. Pure DOF Table Validator (Testable Offline + Safe on Script Thread)
// =================================================================================================

/// Parses a raw 12-byte-per-entry `crFrameData` DOF array `{u32 id, u32 track, u8 fmt, u8 pad, u16 off}`
/// verifying strict `(track, id)` ascending order and extracting offsets for our 58 bones + 21 face channels.
pub(crate) fn parse_frame_dof_entries(desc_ptr: usize, raw: &[u8]) -> Option<ValidatedDesc> {
    let count = raw.len() / DOF_ENTRY_SIZE;
    if count == 0 || count > MAX_DOF_ENTRIES {
        return None;
    }
    let mut out = ValidatedDesc::EMPTY;
    out.desc_ptr = desc_ptr;

    let mut prev_key: Option<(u32, u32)> = None;
    let mut max_idx = 0usize;

    let face_ids: [u32; NUM_RAGE_FACE_OUTPUTS] = [
        0xFFA7_2C3E, 0x3CAA_0E93, 0xA2DB_6D0A, 0x91D2_9CB2, 0x9DEF_BF9B, 0x0F6B_4EC1, 0x5992_383A,
        0xD280_E051, 0xD94D_3CAD, 0x922D_157A, 0xDAA5_FD3F, 0xEC20_33EF, 0x8004_659D, 0xC560_CD5A,
        0x3CCC_960B, 0xEA1A_CBAF, 0xC20A_6996, 0xBC11_FCBE, 0x19D6_49D2, 0x69C8_6D97, 0x3F1E_068A,
    ];

    for i in 0..count {
        let base = i * DOF_ENTRY_SIZE;
        let id = u32::from_le_bytes([raw[base], raw[base + 1], raw[base + 2], raw[base + 3]]);
        let track = u32::from_le_bytes([raw[base + 4], raw[base + 5], raw[base + 6], raw[base + 7]]);
        let fmt = raw[base + 8];
        let off = u16::from_le_bytes([raw[base + 10], raw[base + 11]]);

        // Verify sorted (track, id) invariant checked by RAGE 9 `crFrame::FindDof`.
        let key = (track, id);
        if let Some(prev) = prev_key {
            if key <= prev {
                return None;
            }
        }
        prev_key = Some(key);

        let width = match fmt {
            FMT_QUAT => 4usize,
            FMT_VEC3 => 4usize,
            FMT_PAIR => 2usize,
            FMT_FLOAT => 1usize,
            _ => 1usize,
        };
        let end = (off as usize).saturating_add(width);
        if end > 65_535 {
            return None;
        }
        if end > max_idx {
            max_idx = end;
        }

        match track {
            TRACK_BONE_ROTATION if fmt == FMT_QUAT => {
                for (bi, &bh) in CANON_BONE_HASHES.iter().enumerate() {
                    if bh == id {
                        out.bone_rot_off[bi] = off;
                        out.body_dofs += 1;
                        break;
                    }
                }
            }
            TRACK_BONE_TRANSLATION if fmt == FMT_VEC3 => {
                if id == CANON_BONE_HASHES[B_ROOT] {
                    out.root_trans_off = off;
                } else if id == CANON_BONE_HASHES[B_PELVIS] {
                    out.pelvis_trans_off = off;
                }
            }
            TRACK_FACIAL_TRANSLATION if fmt == FMT_PAIR || fmt == FMT_FLOAT => {
                for (fi, &fid) in face_ids.iter().enumerate() {
                    if fid == id {
                        out.face_off[fi] = off;
                        out.face_is_pair[fi] = fmt == FMT_PAIR;
                        out.face_dofs += 1;
                        break;
                    }
                }
            }
            TRACK_GENERIC_CONTROL if fmt == FMT_FLOAT => {
                if id == FACE_SWITCH_IDS[0] {
                    out.switch_off[0] = off;
                } else if id == FACE_SWITCH_IDS[1] {
                    out.switch_off[1] = off;
                }
            }
            _ => {}
        }
    }

    if out.body_dofs == 0 && out.face_dofs == 0 {
        return None;
    }
    out.max_float_idx = max_idx;
    Some(out)
}

// =================================================================================================
// 4. Windows x86_64 Runtime Hooks & Live `crSkeletonData` Reader
// =================================================================================================

#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
mod runtime {
    use super::*;
    use alloc::vec;
    use core::ffi::c_void;
    use viper::facial::{SkeletonBufferView, TransformV};
    use viper::native_mesh::{ped_skeleton, skeleton_bone_index};
    use viper::Ped;
    use viper_rt::hooks;
    use viper_rt::sys;

    #[inline]
    unsafe fn try_rd<T: Copy>(addr: usize) -> Option<T> {
        if addr < 0x1_0000 {
            return None;
        }
        let mut val = core::mem::MaybeUninit::<T>::zeroed();
        let dst = core::slice::from_raw_parts_mut(
            val.as_mut_ptr() as *mut u8,
            core::mem::size_of::<T>(),
        );
        if sys::try_read_bytes(addr, dst) {
            Some(val.assume_init())
        } else {
            None
        }
    }

    /// Reads the target ped's live `crSkeleton*` pointer via VIper's verified `ped_skeleton`.
    pub fn ped_skel_ptr(ped: &Ped) -> Option<usize> {
        let s = ped_skeleton(ped);
        (s >= 0x1_0000).then_some(s)
    }

    /// Reads live `crSkeletonData` bind pose from `skel`, un-rotates by `inv(root_bind_rot)`,
    /// and caches slots for the optional `crSkeleton::UpdateObjects` fallback.
    pub fn read_ped_bind_rig(skel: usize) -> PedBindRig {
        let mut rig = PedBindRig::default_humanoid();
        let Some(view) = (unsafe { SkeletonBufferView::from_skeleton(skel) }) else {
            return rig;
        };
        let total = view.total_bones();
        if total == 0 || total > 4096 {
            return rig;
        }

        // Compose bind object transforms top-down for every bone in `skel`.
        let mut memo: alloc::vec::Vec<Option<TransformV>> = vec![None; total];
        fn bind_obj_of(
            view: &SkeletonBufferView,
            idx: usize,
            memo: &mut [Option<TransformV>],
            depth: usize,
        ) -> Option<TransformV> {
            if idx >= memo.len() || depth > 64 {
                return None;
            }
            if let Some(t) = memo[idx] {
                return Some(t);
            }
            let local = view.read_bind_local(idx)?;
            let obj = match view.parent_index(idx) {
                Some(p) => TransformV::compose(bind_obj_of(view, p, memo, depth + 1)?, local),
                None => local,
            };
            memo[idx] = Some(obj);
            Some(obj)
        }

        // Measure static root bind rotation (RAGE 9 stores 180 deg Z on SKEL_ROOT in crSkeletonData
        // while live m_Object places SKEL_ROOT at identity!).
        let root_inv = skeleton_bone_index(skel, CANON_BONE_HASHES[B_ROOT])
            .and_then(|bi| usize::try_from(bi).ok())
            .and_then(|bi| bind_obj_of(&view, bi, &mut memo, 0))
            .map(|t| Quat::from_array(t.rot).normalized().conj())
            .unwrap_or(Quat::IDENTITY);

        let mut fb = SkelFallbackCache::EMPTY;
        fb.skel_ptr = skel;
        fb.active_bones = view.active_bones() as u32;

        let mut found_any = false;
        for b in 0..NUM_CANON_BONES {
            if let Some(bi) = skeleton_bone_index(skel, CANON_BONE_HASHES[b])
                .and_then(|v| usize::try_from(v).ok())
            {
                if let Some(obj) = bind_obj_of(&view, bi, &mut memo, 0) {
                    let pos = root_inv.rotate([obj.trans[0], obj.trans[1], obj.trans[2]]);
                    let rot = root_inv.mul(Quat::from_array(obj.rot).normalized());
                    if pos[0].is_finite() && pos[1].is_finite() && pos[2].is_finite() && rot.is_finite() {
                        rig.present[b] = true;
                        rig.bind_pos[b] = pos;
                        rig.bind_rot[b] = rot;
                        found_any = true;
                    }
                    if let Some(slot) = view.bone_to_slot(bi) {
                        if slot < u16::MAX as usize {
                            fb.slots[b] = slot as u16;
                            fb.bind_rot[b] = rot;
                        }
                    }
                } else {
                    rig.present[b] = false;
                }
            } else {
                rig.present[b] = false;
            }
        }
        if found_any {
            rig.recompute_metrics();
            let next = (SKEL_CACHE_IDX.load(Ordering::Relaxed) + 1) & 1;
            unsafe { *SKEL_CACHE_RING[next].0.get() = fb; }
            SKEL_CACHE_IDX.store(next, Ordering::Release);
        }
        rig
    }

    /// Script-thread tick: validates any newly seen `crFrameData*` safely via `try_read_bytes`
    /// and activates the `crSkeleton` fallback if a ped's `crFrame` exposes zero body DOFs.
    pub fn validate_pending_desc() {
        let seen = SEEN_DESC_PTR.load(Ordering::Acquire);
        if seen < 0x1_0000 {
            return;
        }
        let cur_idx = DESC_IDX.load(Ordering::Acquire);
        let cur_ptr = unsafe { (*DESC_RING[cur_idx].0.get()).desc_ptr };
        if cur_ptr == seen {
            return;
        }
        let Some(entries_ptr) = (unsafe { try_rd::<usize>(seen + DESC_OFF_ENTRIES) }) else {
            return;
        };
        let Some(count_u32) = (unsafe { try_rd::<u32>(seen + DESC_OFF_COUNT) }) else {
            return;
        };
        let count = count_u32 as usize;
        if entries_ptr < 0x1_0000 || count == 0 || count > MAX_DOF_ENTRIES {
            return;
        }
        let mut raw = vec![0u8; count * DOF_ENTRY_SIZE];
        if !unsafe { sys::try_read_bytes(entries_ptr, &mut raw) } {
            return;
        }
        let Some(validated) = parse_frame_dof_entries(seen, &raw) else {
            viper::log!(
                "vam-anim: crFrameData {seen:#x} ({count} DOFs) failed sorted/body/face validation"
            );
            return;
        };
        let body_n = validated.body_dofs;
        let face_n = validated.face_dofs;
        BODY_DOFS_FOUND.store(body_n, Ordering::Relaxed);
        FACE_DOFS_FOUND.store(face_n, Ordering::Relaxed);

        let next = (cur_idx + 1) & 3;
        unsafe { *DESC_RING[next].0.get() = validated; }
        DESC_IDX.store(next, Ordering::Release);
        viper::log!(
            "vam-anim: validated crFrameData {seen:#x}: {count} total DOFs, {body_n}/58 body bone rots, {face_n}/21 facial channels (root_t={}, pel_t={})",
            validated.root_trans_off != INVALID_OFF,
            validated.pelvis_trans_off != INVALID_OFF,
        );

        // If this ped's crExpressions frame carries facial DOFs only (0 body DOFs), engage the
        // crSkeleton_UpdateObjects fallback automatically for body bones while keeping facial live!
        if body_n == 0 && !USING_SKEL_FALLBACK.load(Ordering::Acquire) {
            viper::log!("vam-anim: crFrame has 0 body bone DOFs — installing crSkeleton_UpdateObjects fallback for body");
            install_skel_fallback();
        }
    }

    /// Lock-free pre-expression detour on `crExpressions::ProcessAll` (`0x0011_B580`).
    /// Runs on multiple game worker threads: ZERO allocs, ZERO locks, ZERO logging.
    extern "C" fn expr_process_all_detour(
        a1: usize,
        frame_proxy: usize,
        a3: usize,
        a4: usize,
        a5: usize,
        a6: usize,
        a7: usize,
        a8: usize,
    ) -> u64 {
        EXPR_CALLS.fetch_add(1, Ordering::Relaxed);
        let tramp = EXPR_TRAMPOLINE.load(Ordering::Acquire);
        let orig: extern "C" fn(usize, usize, usize, usize, usize, usize, usize, usize) -> u64 =
            unsafe { core::mem::transmute(tramp) };

        if !HOOK_ACTIVE.load(Ordering::Acquire) || frame_proxy < 0x1_0000 {
            return orig(a1, frame_proxy, a3, a4, a5, a6, a7, a8);
        }
        let target = TARGET_SKEL.load(Ordering::Acquire);
        if target == 0 {
            return orig(a1, frame_proxy, a3, a4, a5, a6, a7, a8);
        }

        IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        unsafe {
            let skel = core::ptr::read_unaligned((frame_proxy + PROXY_OFF_SKEL) as *const usize);
            if skel == target {
                EXPR_HITS.fetch_add(1, Ordering::Relaxed);
                let frame = core::ptr::read_unaligned((frame_proxy + PROXY_OFF_FRAME) as *const usize);
                if frame >= 0x1_0000 {
                    let values = core::ptr::read_unaligned((frame + FRAME_OFF_VALUES) as *const usize);
                    let desc = core::ptr::read_unaligned((frame + FRAME_OFF_DESC) as *const usize);
                    if values >= 0x1_0000 && desc >= 0x1_0000 {
                        let d_idx = DESC_IDX.load(Ordering::Acquire);
                        let vd = &*DESC_RING[d_idx].0.get();
                        if vd.desc_ptr != desc {
                            SEEN_DESC_PTR.store(desc, Ordering::Release);
                        } else {
                            let p_idx = PLAN_IDX.load(Ordering::Acquire);
                            let plan = &*PLAN_RING[p_idx].0.get();
                            if plan.active && plan.weight > 1e-3 {
                                let w = plan.weight.clamp(0.0, 1.0);
                                let fptr = values as *mut f32;
                                let mut written = 0u64;

                                // 1. Body & finger local rotations (`BoneRotation`)
                                for b in 0..NUM_CANON_BONES {
                                    if (plan.pose.bone_mask & (1u64 << b)) == 0 {
                                        continue;
                                    }
                                    let off = vd.bone_rot_off[b];
                                    if off == INVALID_OFF || (off as usize) + 4 > vd.max_float_idx {
                                        continue;
                                    }
                                    let p = fptr.add(off as usize);
                                    let cur = Quat::new(
                                        core::ptr::read_unaligned(p),
                                        core::ptr::read_unaligned(p.add(1)),
                                        core::ptr::read_unaligned(p.add(2)),
                                        core::ptr::read_unaligned(p.add(3)),
                                    );
                                    let blended = Quat::slerp(cur, plan.pose.local_rot[b], w);
                                    core::ptr::write_unaligned(p, blended.x);
                                    core::ptr::write_unaligned(p.add(1), blended.y);
                                    core::ptr::write_unaligned(p.add(2), blended.z);
                                    core::ptr::write_unaligned(p.add(3), blended.w);
                                    written += 1;
                                }

                                // 2. Root / pelvis translation offset (`BoneTranslation`)
                                let t_off = if vd.root_trans_off != INVALID_OFF {
                                    vd.root_trans_off
                                } else {
                                    vd.pelvis_trans_off
                                };
                                if t_off != INVALID_OFF && (t_off as usize) + 3 <= vd.max_float_idx {
                                    let p = fptr.add(t_off as usize);
                                    for k in 0..3 {
                                        let cur = core::ptr::read_unaligned(p.add(k));
                                        if cur.is_finite() {
                                            core::ptr::write_unaligned(
                                                p.add(k),
                                                cur + plan.pose.root_delta[k] * w,
                                            );
                                        }
                                    }
                                    written += 1;
                                }

                                // 3. Native FaceEngine facial channels (`FacialTranslation` + switches)
                                if plan.pose.face_active && vd.face_dofs > 0 {
                                    for sw in vd.switch_off {
                                        if sw != INVALID_OFF && (sw as usize) < vd.max_float_idx {
                                            core::ptr::write_unaligned(fptr.add(sw as usize), 1.0f32);
                                        }
                                    }
                                    for fi in 0..NUM_RAGE_FACE_OUTPUTS {
                                        let off = vd.face_off[fi];
                                        if off == INVALID_OFF {
                                            continue;
                                        }
                                        let fw = plan.pose.face_writes[fi];
                                        if vd.face_is_pair[fi] && fw.is_pair {
                                            if (off as usize) + 2 <= vd.max_float_idx {
                                                let p = fptr.add(off as usize);
                                                let cx = core::ptr::read_unaligned(p);
                                                let cy = core::ptr::read_unaligned(p.add(1));
                                                core::ptr::write_unaligned(p, cx + (fw.x - cx) * w);
                                                core::ptr::write_unaligned(p.add(1), cy + (fw.y - cy) * w);
                                                written += 1;
                                            }
                                        } else if !vd.face_is_pair[fi] && !fw.is_pair {
                                            if (off as usize) < vd.max_float_idx {
                                                let p = fptr.add(off as usize);
                                                let cx = core::ptr::read_unaligned(p);
                                                core::ptr::write_unaligned(p, cx + (fw.x - cx) * w);
                                                written += 1;
                                            }
                                        }
                                    }
                                }

                                DOFS_WRITTEN.fetch_add(written, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        }
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        orig(a1, frame_proxy, a3, a4, a5, a6, a7, a8)
    }

    /// Optional post-IK fallback on `crSkeleton::UpdateObjects` (`0x04DA_5740`) engaged only
    /// if `crExpressions::ProcessAll` prologue mismatches or a ped's `crFrame` exposes 0 body DOFs.
    extern "C" fn skel_update_fallback_detour(skel: usize, a2: usize, a3: usize, a4: usize) -> u64 {
        let tramp = SKEL_TRAMPOLINE.load(Ordering::Acquire);
        let orig: extern "C" fn(usize, usize, usize, usize) -> u64 =
            unsafe { core::mem::transmute(tramp) };
        let ret = orig(skel, a2, a3, a4);

        if !HOOK_ACTIVE.load(Ordering::Acquire) || !USING_SKEL_FALLBACK.load(Ordering::Acquire) {
            return ret;
        }
        let target = TARGET_SKEL.load(Ordering::Acquire);
        if target == 0 || skel != target {
            return ret;
        }

        IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        SKEL_HITS.fetch_add(1, Ordering::Relaxed);
        unsafe {
            let c_idx = SKEL_CACHE_IDX.load(Ordering::Acquire);
            let cache = &*SKEL_CACHE_RING[c_idx].0.get();
            let p_idx = PLAN_IDX.load(Ordering::Acquire);
            let plan = &*PLAN_RING[p_idx].0.get();
            if cache.skel_ptr == skel && plan.active && plan.weight > 1e-3 {
                let buf = core::ptr::read_volatile((skel + SKEL_BUFFER_OFF) as *const usize);
                let active = core::ptr::read_volatile((skel + SKEL_ACTIVE_BONES_OFF) as *const i32);
                if buf >= 0x1_0000 && active > 0 && active as u32 == cache.active_bones {
                    let act = active as usize;
                    let obj_base = buf + (act + 1) * TRANSFORM_V_SIZE;
                    let w = plan.weight.clamp(0.0, 1.0);
                    for b in 0..NUM_CANON_BONES {
                        if (plan.pose.bone_mask & (1u64 << b)) == 0 {
                            continue;
                        }
                        let slot = cache.slots[b];
                        if slot == INVALID_OFF || (slot as usize) >= act {
                            continue;
                        }
                        let ptr = (obj_base + (slot as usize) * TRANSFORM_V_SIZE) as *mut TransformV;
                        let mut xf = core::ptr::read_unaligned(ptr);
                        if b == B_ROOT {
                            xf.trans[0] += plan.pose.root_delta[0] * w;
                            xf.trans[1] += plan.pose.root_delta[1] * w;
                            xf.trans[2] += plan.pose.root_delta[2] * w;
                        } else {
                            let target_rot = plan.pose.world_delta[b].mul(cache.bind_rot[b]);
                            let cur = Quat::from_array(xf.rot).normalized();
                            let blended = Quat::slerp(cur, target_rot, w);
                            xf.rot = blended.to_array();
                        }
                        core::ptr::write_unaligned(ptr, xf);
                    }
                }
            }
        }
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        ret
    }

    fn install_skel_fallback() {
        if SKEL_TRAMPOLINE.load(Ordering::Acquire) != 0 {
            USING_SKEL_FALLBACK.store(true, Ordering::Release);
            return;
        }
        let base = hooks::game_base();
        let size = hooks::game_size();
        if base < 0x1_0000 {
            return;
        }
        let mut live = [0u8; 32];
        let ok_read = unsafe { sys::try_read_bytes(base + RVA_SKEL_UPDATE_OBJECTS as usize, &mut live) };
        if !ok_read {
            viper::log!("vam-anim: cannot read crSkeleton::UpdateObjects @ {RVA_SKEL_UPDATE_OBJECTS:#x}");
            return;
        }
        let res = unsafe {
            hooks::detour_prologue(
                base,
                size,
                RVA_SKEL_UPDATE_OBJECTS,
                &PROLOGUE_SKEL_UPDATE_OBJECTS,
                skel_update_fallback_detour as *const c_void,
                Some(&SKEL_TRAMPOLINE),
            )
        };
        match res {
            Ok(Some(_)) => {
                USING_SKEL_FALLBACK.store(true, Ordering::Release);
                if HOOK_STATE_CODE.load(Ordering::Acquire) != 1 {
                    HOOK_STATE_CODE.store(3, Ordering::Release);
                }
                viper::log!("vam-anim: installed crSkeleton::UpdateObjects fallback hook @ {RVA_SKEL_UPDATE_OBJECTS:#x}");
            }
            Ok(None) => {
                viper::log!(
                    "vam-anim: crSkeleton::UpdateObjects @ {RVA_SKEL_UPDATE_OBJECTS:#x} already hooked (bytes: {})",
                    hex_bytes(&live)
                );
            }
            Err(e) => {
                viper::log!(
                    "vam-anim: crSkeleton fallback failed: {e} (live 32B: {})",
                    hex_bytes(&live)
                );
            }
        }
    }

    /// Installs the primary `crExpressions::ProcessAll` (`0x0011_B580`) detour with strict
    /// 32-byte diagnostic logging and automatic fallback if the prologue mismatches.
    pub fn install_hooks() -> HookState {
        let cur = hook_state();
        if matches!(cur, HookState::ExprInstalled | HookState::SkelFallbackInstalled) {
            HOOK_ACTIVE.store(true, Ordering::Release);
            return cur;
        }
        let base = hooks::game_base();
        let size = hooks::game_size();
        if base < 0x1_0000 {
            HOOK_STATE_CODE.store(5, Ordering::Release);
            return HookState::Failed;
        }

        let mut live32 = [0u8; 32];
        if !unsafe { sys::try_read_bytes(base + RVA_CR_EXPR_PROCESS_ALL as usize, &mut live32) } {
            viper::log!("vam-anim: unreadable crExpressions::ProcessAll @ {RVA_CR_EXPR_PROCESS_ALL:#x}");
            HOOK_STATE_CODE.store(5, Ordering::Release);
            return HookState::Failed;
        }
        let status = check_prologue_status(&live32, &PROLOGUE_CR_EXPR_PROCESS_ALL);
        viper::log!(
            "vam-anim: probe crExpressions::ProcessAll @ {RVA_CR_EXPR_PROCESS_ALL:#x} => {status} (live 32B: {})",
            hex_bytes(&live32)
        );

        match status {
            "match" => {
                let res = unsafe {
                    hooks::detour_prologue(
                        base,
                        size,
                        RVA_CR_EXPR_PROCESS_ALL,
                        &PROLOGUE_CR_EXPR_PROCESS_ALL,
                        expr_process_all_detour as *const c_void,
                        Some(&EXPR_TRAMPOLINE),
                    )
                };
                match res {
                    Ok(Some(_)) => {
                        HOOK_ACTIVE.store(true, Ordering::Release);
                        HOOK_STATE_CODE.store(1, Ordering::Release);
                        viper::log!("vam-anim: crExpressions::ProcessAll pre-expression hook LIVE");
                        HookState::ExprInstalled
                    }
                    Ok(None) => {
                        HOOK_STATE_CODE.store(2, Ordering::Release);
                        install_skel_fallback();
                        hook_state()
                    }
                    Err(e) => {
                        viper::log!("vam-anim: crExpressions::ProcessAll detour failed: {e}");
                        HOOK_STATE_CODE.store(5, Ordering::Release);
                        install_skel_fallback();
                        hook_state()
                    }
                }
            }
            "already_hooked" => {
                viper::log!("vam-anim: crExpressions::ProcessAll already hooked by another tool; engaging crSkeleton fallback");
                HOOK_STATE_CODE.store(2, Ordering::Release);
                HOOK_ACTIVE.store(true, Ordering::Release);
                install_skel_fallback();
                hook_state()
            }
            _ => {
                viper::log!(
                    "vam-anim: crExpressions::ProcessAll prologue mismatch! Expected {} | Engaging crSkeleton fallback",
                    hex_bytes(&PROLOGUE_CR_EXPR_PROCESS_ALL)
                );
                HOOK_STATE_CODE.store(4, Ordering::Release);
                HOOK_ACTIVE.store(true, Ordering::Release);
                install_skel_fallback();
                hook_state()
            }
        }
    }

    /// Cleanly disables hooks and drains worker threads on mod unload / hot reload.
    pub fn uninstall_hooks() {
        clear_pose();
        HOOK_ACTIVE.store(false, Ordering::Release);
        USING_SKEL_FALLBACK.store(false, Ordering::Release);
        // Brief spin-drain so no worker thread remains inside our detour.
        for _ in 0..100_000 {
            if IN_FLIGHT.load(Ordering::Acquire) == 0 {
                break;
            }
            core::hint::spin_loop();
        }
    }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64", not(test))))]
mod runtime {
    use super::*;
    use viper::Ped;

    pub fn ped_skel_ptr(_ped: &Ped) -> Option<usize> {
        None
    }
    pub fn read_ped_bind_rig(_skel: usize) -> PedBindRig {
        PedBindRig::default_humanoid()
    }
    pub fn validate_pending_desc() {}
    pub fn install_hooks() -> HookState {
        HookState::NotInstalled
    }
    pub fn uninstall_hooks() {
        clear_pose();
    }
}

#[cfg(not(test))]
pub use runtime::{
    install_hooks, ped_skel_ptr, read_ped_bind_rig, uninstall_hooks, validate_pending_desc,
};

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn prologue_matcher_and_hex_formatter() {
        let mut live = [0u8; 32];
        live[..16].copy_from_slice(&PROLOGUE_CR_EXPR_PROCESS_ALL);
        assert_eq!(check_prologue_status(&live, &PROLOGUE_CR_EXPR_PROCESS_ALL), "match");

        live[0] = 0xE9;
        assert_eq!(check_prologue_status(&live, &PROLOGUE_CR_EXPR_PROCESS_ALL), "already_hooked");

        live[0] = 0x90;
        assert_eq!(check_prologue_status(&live, &PROLOGUE_CR_EXPR_PROCESS_ALL), "mismatch");
        assert!(hex_bytes(&PROLOGUE_CR_EXPR_PROCESS_ALL).starts_with("55 41 57 41 56"));
    }

    #[test]
    fn parse_sorted_crframe_dof_table() {
        // Build a synthetic sorted 12-byte DOF array with BoneRotation + BoneTranslation + FacialTranslation + GenericControl.
        let mut entries: Vec<(u32, u32, u8, u16)> = Vec::new();
        entries.push((CANON_BONE_HASHES[B_ROOT], TRACK_BONE_TRANSLATION, FMT_VEC3, 0));
        entries.push((CANON_BONE_HASHES[B_PELVIS], TRACK_BONE_ROTATION, FMT_QUAT, 4));
        entries.push((CANON_BONE_HASHES[crate::ik_solver::B_HEAD], TRACK_BONE_ROTATION, FMT_QUAT, 8));
        entries.push((0xFFA7_2C3E, TRACK_FACIAL_TRANSLATION, FMT_PAIR, 12)); // jaw
        entries.push((0x3CAA_0E93, TRACK_FACIAL_TRANSLATION, FMT_FLOAT, 14)); // lid.a
        entries.push((FACE_SWITCH_IDS[0], TRACK_GENERIC_CONTROL, FMT_FLOAT, 15));
        entries.push((FACE_SWITCH_IDS[1], TRACK_GENERIC_CONTROL, FMT_FLOAT, 16));
        entries.sort_by_key(|&(id, tr, _, _)| (tr, id));

        let mut raw = Vec::new();
        for (id, tr, fmt, off) in entries {
            raw.extend_from_slice(&id.to_le_bytes());
            raw.extend_from_slice(&tr.to_le_bytes());
            raw.push(fmt);
            raw.push(0);
            raw.extend_from_slice(&off.to_le_bytes());
        }

        let vd = parse_frame_dof_entries(0x1234_5000, &raw).expect("valid DOF table");
        assert_eq!(vd.body_dofs, 2);
        assert_eq!(vd.face_dofs, 2);
        assert_eq!(vd.root_trans_off, 0);
        assert_eq!(vd.bone_rot_off[B_PELVIS], 4);
        assert_eq!(vd.face_off[0], 12);
        assert!(vd.face_is_pair[0]);
        assert_eq!(vd.switch_off, [15, 16]);

        // Unsorted DOF table must be rejected (fail-closed safety invariant).
        let mut unsorted = raw.clone();
        let last = unsorted.len() - DOF_ENTRY_SIZE;
        for k in 0..DOF_ENTRY_SIZE {
            unsorted.swap(k, last + k);
        }
        assert!(parse_frame_dof_entries(0x1234_5000, &unsorted).is_none());
    }
}
