//! Pre-expression RAGE 9 `crFrame` animation driver (`crExpressions::ProcessAll` @ `0x0011_B580`)
//! with safe `E9 rel32` / `FF 25` detour chaining (alongside Appearance Menu, Spicy Manager,
//! Hot-CofVIe, and VISF), automatic topological `crSkeleton::UpdateObjects` (`0x04DA_5740`)
//! fallback, live `crSkeletonData` bind-rig extraction, and lock-free worker ring buffers.

use alloc::string::String;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::ik_solver::{
    joaat_lower, PedBindRig, SolvedPose, B_PELVIS, B_ROOT, CANON_BONE_HASHES, NUM_CANON_BONES,
    NUM_RAGE_FACE_OUTPUTS,
};
use crate::math3d::Quat;

// =================================================================================================
// 1. Verified GTA VI 1.0.2.1 RVAs, Prologues, Intact Tails & RAGE 9 Track Hashes
// =================================================================================================

/// `crExpressions::ProcessAll(exprs, frame_proxy, ctx, scratch, u32, usize, ...)`
pub const RVA_CR_EXPR_PROCESS_ALL: u32 = 0x0011_B580;

/// Exact 16-byte RIP-free prologue of `crExpressions::ProcessAll`:
/// `push rbp; push r15..rbx; sub rsp, 0x78`.
pub const PROLOGUE_CR_EXPR_PROCESS_ALL: [u8; 16] = [
    0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x78,
];

/// Exact 10-byte intact instruction tail at `RVA_CR_EXPR_PROCESS_ALL + 0x10`:
/// `lea rbp, [rsp+0x70]; cmp qword ptr [rdx+8], 0`.
pub const TAIL_CR_EXPR_PROCESS_ALL: [u8; 10] = [
    0x48, 0x8D, 0x6C, 0x24, 0x70, 0x48, 0x83, 0x7A, 0x08, 0x00,
];

/// `crSkeleton::PoseAndUpdateFused` / `UpdateObjects` (`0x144DA5740`).
/// Note: upstream MinHook / Appearance Menu detours replace the first 12 bytes (`push r15..rbx`)
/// with `E9 <rel32> CC*7`, leaving `sub rsp, 0x128` (`48 81 EC 28 01 00 00`) intact at `+0x0C`!
pub const RVA_SKEL_UPDATE_OBJECTS: u32 = 0x04DA_5740;
pub const PROLOGUE_SKEL_UPDATE_OBJECTS: [u8; 12] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
];
pub const TAIL_SKEL_UPDATE_OBJECTS: [u8; 7] = [0x48, 0x81, 0xEC, 0x28, 0x01, 0x00, 0x00];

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

/// `crSkeleton` offsets for the topological `crSkeleton::UpdateObjects` fallback.
const SKEL_BUFFER_OFF: usize = 0x00;
const SKEL_ACTIVE_BONES_OFF: usize = 0x1D8;
const TRANSFORM_V_SIZE: usize = 0x30;
const INVALID_OFF: u16 = u16::MAX;
const NO_CANON_BONE: u8 = u8::MAX;
const MAX_PROP_NODES: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookState {
    NotInstalled,
    ExprFresh,
    ExprChained,
    SkelFallback,
    PrologueMismatch,
    Failed,
}

impl HookState {
    pub const fn label(self) -> &'static str {
        match self {
            Self::NotInstalled => "Idle",
            Self::ExprFresh => "crExpr Fresh",
            Self::ExprChained => "crExpr Chained",
            Self::SkelFallback => "crSkel Chained",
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
    pub skel_calls: u64,
    pub skel_hits: u64,
    pub using_skel_fallback: bool,
}

// =================================================================================================
// 2. Pure Chained-Entry Classifier & Encoder (Unit-Tested on Real Live Bytes)
// =================================================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    Fresh,
    ChainedE9(usize),
    ChainedFf25(usize),
    Mismatch,
}

/// Classifies the live entry bytes of a target function at `target_addr`:
/// - `Fresh`: exact match to `expected_prologue` (and `expected_tail` at `+expected_prologue.len()`).
/// - `ChainedE9(dest)`: starts with `E9 rel32` AND bytes past the prologue (`+expected_prologue.len()`)
///   still match `expected_tail`, confirming it is the exact verified function hooked by an upstream
///   detour (`Appearance Menu`, `Spicy Manager`, `Hot-CofVIe`, `VISF`, `MinHook`).
/// - `ChainedFf25(dest)`: starts with `FF 25 00 00 00 00 <u64>` AND intact `expected_tail`.
pub fn classify_entry_bytes(
    cur: &[u8],
    expected_prologue: &[u8],
    expected_tail: &[u8],
    target_addr: usize,
) -> EntryKind {
    let tail_off = expected_prologue.len();
    let tail_ok = if expected_tail.is_empty() {
        true
    } else {
        cur.len() >= tail_off + expected_tail.len()
            && cur[tail_off..tail_off + expected_tail.len()] == *expected_tail
    };
    if !tail_ok {
        return EntryKind::Mismatch;
    }
    if cur.len() >= expected_prologue.len() && cur[..expected_prologue.len()] == *expected_prologue {
        return EntryKind::Fresh;
    }
    if cur.len() >= 5 && cur[0] == 0xE9 {
        let rel = i32::from_le_bytes([cur[1], cur[2], cur[3], cur[4]]);
        let dest = target_addr.wrapping_add(5).wrapping_add_signed(rel as isize);
        return EntryKind::ChainedE9(dest);
    }
    if cur.len() >= 14 && cur[0] == 0xFF && cur[1] == 0x25 && cur[2..6] == [0, 0, 0, 0] {
        let dest = u64::from_le_bytes([
            cur[6], cur[7], cur[8], cur[9], cur[10], cur[11], cur[12], cur[13],
        ]) as usize;
        return EntryKind::ChainedFf25(dest);
    }
    EntryKind::Mismatch
}

pub fn encode_e9(from: usize, to: usize) -> Option<[u8; 5]> {
    let diff = (to as i128) - ((from + 5) as i128);
    let rel = i32::try_from(diff).ok()?;
    let b = rel.to_le_bytes();
    Some([0xE9, b[0], b[1], b[2], b[3]])
}

pub fn encode_ff25(target: usize) -> [u8; 14] {
    let mut out = [0u8; 14];
    out[0] = 0xFF;
    out[1] = 0x25;
    out[6..14].copy_from_slice(&(target as u64).to_le_bytes());
    out
}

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

// =================================================================================================
// 3. Lock-Free Worker Ring Buffers & Topological Subtree Cache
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
    pub desc_ptr: usize,
    pub max_float_idx: usize,
    pub bone_rot_off: [u16; NUM_CANON_BONES],
    pub root_trans_off: u16,
    pub pelvis_trans_off: u16,
    pub face_off: [u16; NUM_RAGE_FACE_OUTPUTS],
    pub face_is_pair: [bool; NUM_RAGE_FACE_OUTPUTS],
    pub switch_off: [u16; 2],
    pub body_dofs: u32,
    pub face_dofs: u32,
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

/// One node in parent-before-child topological order for `crSkeleton::UpdateObjects` fallback.
#[derive(Clone, Copy)]
struct PropNode {
    slot: u16,
    parent_slot: u16,
    canon_idx: u8,
}

impl PropNode {
    const EMPTY: Self = Self {
        slot: INVALID_OFF,
        parent_slot: INVALID_OFF,
        canon_idx: NO_CANON_BONE,
    };
}

/// Cached topological `crSkeleton` propagation table + bind rotations for the `0x04DA_5740` fallback.
#[derive(Clone, Copy)]
struct SkelFallbackCache {
    skel_ptr: usize,
    active_bones: u32,
    prop_len: usize,
    prop_nodes: [PropNode; MAX_PROP_NODES],
    bind_rot: [Quat; NUM_CANON_BONES],
}

impl SkelFallbackCache {
    const EMPTY: Self = Self {
        skel_ptr: 0,
        active_bones: 0,
        prop_len: 0,
        prop_nodes: [PropNode::EMPTY; MAX_PROP_NODES],
        bind_rot: [Quat::IDENTITY; NUM_CANON_BONES],
    };
}

/// Restoration record so `on_unload` can cleanly restore a chained `E9 rel32` if we are still
/// at the head of the chain.
#[derive(Clone, Copy)]
struct ChainRestore {
    target_addr: usize,
    is_e9: bool,
    old_bytes: [u8; 8],
    new_bytes: [u8; 8],
}

impl ChainRestore {
    const EMPTY: Self = Self {
        target_addr: 0,
        is_e9: false,
        old_bytes: [0; 8],
        new_bytes: [0; 8],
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

static EXPR_RESTORE: SyncCell<ChainRestore> = SyncCell(UnsafeCell::new(ChainRestore::EMPTY));
static SKEL_RESTORE: SyncCell<ChainRestore> = SyncCell(UnsafeCell::new(ChainRestore::EMPTY));

static HOOK_ACTIVE: AtomicBool = AtomicBool::new(false);
static IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
static TARGET_SKEL: AtomicUsize = AtomicUsize::new(0);
static SEEN_DESC_PTR: AtomicUsize = AtomicUsize::new(0);

static EXPR_ORIG: AtomicUsize = AtomicUsize::new(0);
static SKEL_ORIG: AtomicUsize = AtomicUsize::new(0);
static HOOK_STATE_CODE: AtomicU32 = AtomicU32::new(0);
static USING_SKEL_FALLBACK: AtomicBool = AtomicBool::new(false);

static EXPR_CALLS: AtomicU64 = AtomicU64::new(0);
static EXPR_HITS: AtomicU64 = AtomicU64::new(0);
static DOFS_WRITTEN: AtomicU64 = AtomicU64::new(0);
static SKEL_CALLS: AtomicU64 = AtomicU64::new(0);
static SKEL_HITS: AtomicU64 = AtomicU64::new(0);
static BODY_DOFS_FOUND: AtomicU32 = AtomicU32::new(0);
static FACE_DOFS_FOUND: AtomicU32 = AtomicU32::new(0);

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
        1 => HookState::ExprFresh,
        2 => HookState::ExprChained,
        3 => HookState::SkelFallback,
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
        skel_calls: SKEL_CALLS.load(Ordering::Relaxed),
        skel_hits: SKEL_HITS.load(Ordering::Relaxed),
        using_skel_fallback: USING_SKEL_FALLBACK.load(Ordering::Acquire),
    }
}

// =================================================================================================
// 4. Pure DOF Table Validator (Testable Offline + Safe on Script Thread)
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

        let key = (track, id);
        if let Some(prev) = prev_key {
            if key <= prev {
                return None;
            }
        }
        prev_key = Some(key);

        let width = match fmt {
            FMT_QUAT | FMT_VEC3 => 4usize,
            FMT_PAIR => 2usize,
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
// 5. Windows x86_64 Chained Detours & Live `crSkeletonData` Reader
// =================================================================================================

#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
mod runtime {
    use super::*;
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::ffi::c_void;
    use viper::facial::{SkeletonBufferView, TransformV};
    use viper::native_mesh::{ped_skeleton, skeleton_bone_index};
    use viper::Ped;
    use viper_rt::{hooks, sys, win32};

    const PAGE_LEN: usize = 0x1000;
    const SLOT_LEN: usize = 64;
    const MAX_SLOTS: usize = PAGE_LEN / SLOT_LEN;
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;

    static RELAY_PAGE: AtomicUsize = AtomicUsize::new(0);
    static RELAY_NEXT: AtomicUsize = AtomicUsize::new(0);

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

    fn is_executable_addr(addr: usize) -> bool {
        if addr < 0x1_0000 {
            return false;
        }
        if let Some(reg) = sys::query(addr) {
            return reg.readable();
        }
        // Fallback if VirtualQueryEx import is unbound on a custom runner: probe 1 byte safely.
        let mut b = [0u8; 1];
        unsafe { sys::try_read_bytes(addr, &mut b) }
    }

    unsafe fn alloc_relay_slot(near: usize) -> Result<(usize, usize), String> {
        let mut page = RELAY_PAGE.load(Ordering::Acquire);
        if page == 0 || (near as i128 - page as i128).abs() > 0x7000_0000 {
            let api = win32::api().ok_or_else(|| String::from("Win32 API unavailable"))?;
            let step: usize = 0x10000;
            let base_aligned = near & !(step - 1);
            let mut allocated = 0usize;
            for k in 1..4096usize {
                for dir in [1isize, -1isize] {
                    let cand = base_aligned.wrapping_add_signed(dir * (k as isize) * (step as isize));
                    if cand < 0x1000_0000 || (near as i128 - cand as i128).abs() > 0x7000_0000 {
                        continue;
                    }
                    let p = (api.virtual_alloc)(
                        cand as *const c_void,
                        PAGE_LEN,
                        MEM_COMMIT_RESERVE,
                        PAGE_READWRITE,
                    ) as usize;
                    if p != 0 && (near as i128 - p as i128).abs() <= 0x7FFF_0000 {
                        allocated = p;
                        break;
                    }
                }
                if allocated != 0 {
                    break;
                }
            }
            if allocated == 0 {
                return Err(String::from("no +/-2GB relay page available"));
            }
            RELAY_PAGE.store(allocated, Ordering::Release);
            RELAY_NEXT.store(0, Ordering::Release);
            page = allocated;
        }
        let slot_idx = RELAY_NEXT.fetch_add(1, Ordering::AcqRel);
        if slot_idx >= MAX_SLOTS {
            return Err(String::from("relay page exhausted"));
        }
        Ok((page, page + slot_idx * SLOT_LEN))
    }

    /// Installs a fresh prologue detour OR safely chains on top of an existing `E9 rel32` /
    /// `FF 25 [rip+0]` detour, validating both the intact prologue tail and upstream target memory.
    unsafe fn detour_or_chain_rva(
        rva: u32,
        expected_prologue: &[u8],
        expected_tail: &[u8],
        replacement: usize,
        orig_out: &AtomicUsize,
        restore_slot: &SyncCell<ChainRestore>,
    ) -> Result<&'static str, String> {
        let base = hooks::game_base();
        let size = hooks::game_size();
        if base < 0x1_0000 {
            return Err(String::from("game image base unavailable"));
        }
        let api = win32::api().ok_or_else(|| String::from("Win32 API unavailable"))?;
        let read_len = (expected_prologue.len() + expected_tail.len()).max(32);
        let end = (rva as usize)
            .checked_add(read_len)
            .ok_or_else(|| String::from("RVA overflow"))?;
        if end > size {
            return Err(format!("RVA {rva:#x} outside image"));
        }
        let target = base + rva as usize;
        let mut live = [0u8; 32];
        if !sys::try_read_bytes(target, &mut live) {
            return Err(format!("unreadable target @ {rva:#x}"));
        }
        let kind = classify_entry_bytes(&live, expected_prologue, expected_tail, target);

        match kind {
            EntryKind::ChainedE9(prev_dest) => {
                if !is_executable_addr(prev_dest) {
                    return Err(format!(
                        "chained-e9 target {prev_dest:#x} not readable (live 32B: {})",
                        hex_bytes(&live)
                    ));
                }
                let (page, relay) = alloc_relay_slot(target)?;
                let relay_stub = encode_ff25(replacement);
                let new_e9 = encode_e9(target, relay)
                    .ok_or_else(|| format!("relay {relay:#x} out of rel32 reach"))?;

                let mut old_p = 0u32;
                if (api.virtual_protect)(page as *const c_void, PAGE_LEN, PAGE_EXECUTE_READWRITE, &mut old_p) == 0 {
                    return Err(String::from("VirtualProtect(RWX relay) failed"));
                }
                core::ptr::copy_nonoverlapping(relay_stub.as_ptr(), relay as *mut u8, relay_stub.len());
                let mut unused = 0u32;
                (api.virtual_protect)(page as *const c_void, PAGE_LEN, PAGE_EXECUTE_READ, &mut unused);
                (api.flush_instruction_cache)((api.get_current_process)(), relay as *const c_void, relay_stub.len());

                orig_out.store(prev_dest, Ordering::Release);

                let mut restore = ChainRestore::EMPTY;
                restore.target_addr = target;
                restore.is_e9 = true;
                restore.old_bytes[..4].copy_from_slice(&live[1..5]);
                restore.new_bytes[..4].copy_from_slice(&new_e9[1..5]);
                *restore_slot.0.get() = restore;

                let mut old_t = 0u32;
                if (api.virtual_protect)(target as *const c_void, 5, PAGE_EXECUTE_READWRITE, &mut old_t) == 0 {
                    return Err(String::from("VirtualProtect(RWX chain-e9) failed"));
                }
                core::ptr::copy_nonoverlapping(new_e9[1..5].as_ptr(), (target + 1) as *mut u8, 4);
                (api.virtual_protect)(target as *const c_void, 5, old_t, &mut unused);
                (api.flush_instruction_cache)((api.get_current_process)(), target as *const c_void, 5);
                Ok("chained-e9")
            }
            EntryKind::ChainedFf25(prev_dest) => {
                if !is_executable_addr(prev_dest) {
                    return Err(format!("chained-ff25 target {prev_dest:#x} not readable"));
                }
                orig_out.store(prev_dest, Ordering::Release);
                let new_bytes = (replacement as u64).to_le_bytes();
                let mut restore = ChainRestore::EMPTY;
                restore.target_addr = target;
                restore.is_e9 = false;
                restore.old_bytes.copy_from_slice(&live[6..14]);
                restore.new_bytes.copy_from_slice(&new_bytes);
                *restore_slot.0.get() = restore;

                let mut old_t = 0u32;
                if (api.virtual_protect)((target + 6) as *const c_void, 8, PAGE_EXECUTE_READWRITE, &mut old_t) == 0 {
                    return Err(String::from("VirtualProtect(RWX chain-ff25) failed"));
                }
                core::ptr::copy_nonoverlapping(new_bytes.as_ptr(), (target + 6) as *mut u8, 8);
                let mut unused = 0u32;
                (api.virtual_protect)((target + 6) as *const c_void, 8, old_t, &mut unused);
                (api.flush_instruction_cache)((api.get_current_process)(), target as *const c_void, 14);
                Ok("chained-ff25")
            }
            EntryKind::Fresh => {
                let (page, relay) = alloc_relay_slot(target)?;
                let relay_stub = encode_ff25(replacement);
                let tramp = relay + 16;
                let back_jmp = encode_ff25(target + expected_prologue.len());
                if 16 + expected_prologue.len() + back_jmp.len() > SLOT_LEN {
                    return Err(String::from("prologue exceeds relay slot"));
                }
                let entry_e9 = encode_e9(target, relay)
                    .ok_or_else(|| format!("relay {relay:#x} out of rel32 reach"))?;

                let mut old_p = 0u32;
                if (api.virtual_protect)(page as *const c_void, PAGE_LEN, PAGE_EXECUTE_READWRITE, &mut old_p) == 0 {
                    return Err(String::from("VirtualProtect(RWX relay) failed"));
                }
                core::ptr::copy_nonoverlapping(relay_stub.as_ptr(), relay as *mut u8, relay_stub.len());
                core::ptr::copy_nonoverlapping(expected_prologue.as_ptr(), tramp as *mut u8, expected_prologue.len());
                core::ptr::copy_nonoverlapping(
                    back_jmp.as_ptr(),
                    (tramp + expected_prologue.len()) as *mut u8,
                    back_jmp.len(),
                );
                let mut unused = 0u32;
                (api.virtual_protect)(page as *const c_void, PAGE_LEN, PAGE_EXECUTE_READ, &mut unused);
                (api.flush_instruction_cache)((api.get_current_process)(), relay as *const c_void, SLOT_LEN);

                orig_out.store(tramp, Ordering::Release);

                let mut old_t = 0u32;
                if (api.virtual_protect)(target as *const c_void, 5, PAGE_EXECUTE_READWRITE, &mut old_t) == 0 {
                    return Err(String::from("VirtualProtect(RWX fresh) failed"));
                }
                core::ptr::copy_nonoverlapping(entry_e9.as_ptr(), target as *mut u8, 5);
                (api.virtual_protect)(target as *const c_void, 5, old_t, &mut unused);
                (api.flush_instruction_cache)((api.get_current_process)(), target as *const c_void, 5);
                Ok("fresh")
            }
            EntryKind::Mismatch => Err(format!(
                "prologue/tail mismatch at {rva:#x} (live 32B: {})",
                hex_bytes(&live)
            )),
        }
    }

    /// Safely restores a chained `E9 rel32` or `FF 25` pointer ONLY if the entry point still
    /// points to our installed stub (never breaking a mod that chained after us).
    unsafe fn try_restore_chain(restore_slot: &SyncCell<ChainRestore>) {
        let r = *restore_slot.0.get();
        if r.target_addr < 0x1_0000 {
            return;
        }
        let Some(api) = win32::api() else {
            return;
        };
        if r.is_e9 {
            let mut cur = [0u8; 5];
            if sys::try_read_bytes(r.target_addr, &mut cur)
                && cur[0] == 0xE9
                && cur[1..5] == r.new_bytes[..4]
            {
                let mut old_t = 0u32;
                if (api.virtual_protect)(r.target_addr as *const c_void, 5, PAGE_EXECUTE_READWRITE, &mut old_t) != 0 {
                    core::ptr::copy_nonoverlapping(r.old_bytes.as_ptr(), (r.target_addr + 1) as *mut u8, 4);
                    let mut unused = 0u32;
                    (api.virtual_protect)(r.target_addr as *const c_void, 5, old_t, &mut unused);
                    (api.flush_instruction_cache)((api.get_current_process)(), r.target_addr as *const c_void, 5);
                }
            }
        } else {
            let mut cur = [0u8; 14];
            if sys::try_read_bytes(r.target_addr, &mut cur)
                && cur[0] == 0xFF
                && cur[1] == 0x25
                && cur[6..14] == r.new_bytes
            {
                let mut old_t = 0u32;
                if (api.virtual_protect)((r.target_addr + 6) as *const c_void, 8, PAGE_EXECUTE_READWRITE, &mut old_t) != 0 {
                    core::ptr::copy_nonoverlapping(r.old_bytes.as_ptr(), (r.target_addr + 6) as *mut u8, 8);
                    let mut unused = 0u32;
                    (api.virtual_protect)((r.target_addr + 6) as *const c_void, 8, old_t, &mut unused);
                    (api.flush_instruction_cache)((api.get_current_process)(), r.target_addr as *const c_void, 14);
                }
            }
        }
        *restore_slot.0.get() = ChainRestore::EMPTY;
    }

    /// Reads the target ped's live `crSkeleton*` pointer via VIper's verified `ped_skeleton`.
    pub fn ped_skel_ptr(ped: &Ped) -> Option<usize> {
        let s = ped_skeleton(ped);
        (s >= 0x1_0000).then_some(s)
    }

    /// Reads live `crSkeletonData` bind pose from `skel`, un-rotates by `inv(root_bind_rot)`,
    /// and builds a parent-before-child topological `prop_nodes` table for the `0x04DA_5740` fallback.
    pub fn read_ped_bind_rig(skel: usize) -> PedBindRig {
        let mut rig = PedBindRig::default_humanoid();
        let Some(view) = (unsafe { SkeletonBufferView::from_skeleton(skel) }) else {
            return rig;
        };
        let total = view.total_bones();
        let active = view.active_bones();
        if total == 0 || total > 4096 || active == 0 || active > 4096 {
            return rig;
        }

        let mut memo: Vec<Option<TransformV>> = vec![None; total];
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

        // Un-rotate static SKEL_ROOT bind rotation (RAGE 9 stores 180 deg Z in crSkeletonData
        // while live m_Object places SKEL_ROOT at identity!).
        let root_inv = skeleton_bone_index(skel, CANON_BONE_HASHES[B_ROOT])
            .and_then(|bi| usize::try_from(bi).ok())
            .and_then(|bi| bind_obj_of(&view, bi, &mut memo, 0))
            .map(|t| Quat::from_array(t.rot).normalized().conj())
            .unwrap_or(Quat::IDENTITY);

        let mut fb = SkelFallbackCache::EMPTY;
        fb.skel_ptr = skel;
        fb.active_bones = active as u32;

        // Map slot -> canonical bone index for all 58 driven bones.
        let mut slot_to_canon = vec![NO_CANON_BONE; active];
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
                        fb.bind_rot[b] = rot;
                        found_any = true;
                    }
                    if let Some(slot) = view.bone_to_slot(bi) {
                        if slot < active {
                            slot_to_canon[slot] = b as u8;
                        }
                    }
                } else {
                    rig.present[b] = false;
                }
            } else {
                rig.present[b] = false;
            }
        }

        // Build depth-sorted topological propagation table over all active bones in `skel`
        // so every child bone (BM_*, MH_*, RB_*, SEC_*, clothing, fingers) follows parent poses!
        let mut order: Vec<(usize, u16, u16, u8)> = Vec::with_capacity(active.min(MAX_PROP_NODES));
        let mut seen_slot = vec![false; active];
        for bi in 0..total {
            let Some(slot) = view.bone_to_slot(bi) else {
                continue;
            };
            if slot >= active || seen_slot[slot] {
                continue;
            }
            seen_slot[slot] = true;
            let mut depth = 0usize;
            let mut cur = bi;
            for _ in 0..64 {
                match view.parent_index(cur) {
                    Some(p) if p != cur => {
                        cur = p;
                        depth += 1;
                    }
                    _ => break,
                }
            }
            let parent_slot = view
                .parent_index(bi)
                .and_then(|p| view.bone_to_slot(p))
                .filter(|&ps| ps < active && ps != slot)
                .map(|ps| ps as u16)
                .unwrap_or(INVALID_OFF);
            order.push((depth, slot as u16, parent_slot, slot_to_canon[slot]));
        }
        order.sort_unstable_by_key(|&(d, s, _, _)| (d, s));
        let n = order.len().min(MAX_PROP_NODES);
        fb.prop_len = n;
        for i in 0..n {
            fb.prop_nodes[i] = PropNode {
                slot: order[i].1,
                parent_slot: order[i].2,
                canon_idx: order[i].3,
            };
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
    /// and engages the chained `crSkeleton::UpdateObjects` fallback if `body_dofs < 10`.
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
            "vam-anim: validated crFrameData {seen:#x}: {count} total DOFs, {body_n}/58 body rots, {face_n}/21 facial channels (root_t={}, pel_t={})",
            validated.root_trans_off != INVALID_OFF,
            validated.pelvis_trans_off != INVALID_OFF,
        );

        // If this ped's crExpressions frame holds only facial DOFs (< 10 body DOFs), chain onto
        // crSkeleton::UpdateObjects (0x04DA_5740) for full-body bones while keeping crExpr facial live!
        if body_n < 10 && !USING_SKEL_FALLBACK.load(Ordering::Acquire) {
            viper::log!(
                "vam-anim: crFrame has {body_n} body DOFs — chaining crSkeleton::UpdateObjects (0x04DA_5740) for body + keeping crExpr facial"
            );
            install_skel_fallback();
        }
    }

    /// Lock-free pre-expression detour on `crExpressions::ProcessAll` (`0x0011_B580`).
    /// Writes our `crFrame` DOFs BEFORE calling `orig` (upstream mod + Rockstar `ProcessAll`).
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
        let orig_addr = EXPR_ORIG.load(Ordering::Acquire);
        let orig: extern "C" fn(usize, usize, usize, usize, usize, usize, usize, usize) -> u64 =
            unsafe { core::mem::transmute(orig_addr) };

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

    /// Chained post-FK topological fallback on `crSkeleton::UpdateObjects` (`0x04DA_5740`).
    /// Propagates every child bone (`BM_*`, `MH_*`, `RB_*`, `SEC_*`, clothing, fingers) cleanly
    /// via parent-before-child `TransformV::compose(parent_obj, local)` so limbs never detach!
    extern "C" fn skel_update_fallback_detour(skel: usize, a2: usize, a3: usize, a4: usize) -> u64 {
        SKEL_CALLS.fetch_add(1, Ordering::Relaxed);
        let orig_addr = SKEL_ORIG.load(Ordering::Acquire);
        let orig: extern "C" fn(usize, usize, usize, usize) -> u64 =
            unsafe { core::mem::transmute(orig_addr) };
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
            if cache.skel_ptr == skel && cache.prop_len > 0 && plan.active && plan.weight > 1e-3 {
                let buf = core::ptr::read_volatile((skel + SKEL_BUFFER_OFF) as *const usize);
                let active = core::ptr::read_volatile((skel + SKEL_ACTIVE_BONES_OFF) as *const i32);
                if buf >= 0x1_0000 && active > 0 && active as u32 == cache.active_bones {
                    let act = active as usize;
                    let obj_base = buf + (act + 1) * TRANSFORM_V_SIZE;
                    let w = plan.weight.clamp(0.0, 1.0);
                    let mut written = 0u64;

                    for i in 0..cache.prop_len {
                        let node = cache.prop_nodes[i];
                        let slot = node.slot as usize;
                        if slot >= act {
                            continue;
                        }
                        let local = core::ptr::read_unaligned((buf + slot * TRANSFORM_V_SIZE) as *const TransformV);
                        let old_obj = core::ptr::read_unaligned((obj_base + slot * TRANSFORM_V_SIZE) as *const TransformV);
                        if !old_obj.trans[0].is_finite() || !old_obj.trans[1].is_finite() || !old_obj.trans[2].is_finite() {
                            continue;
                        }
                        let mut new_obj = if node.parent_slot != INVALID_OFF && (node.parent_slot as usize) < act {
                            let po = core::ptr::read_unaligned(
                                (obj_base + (node.parent_slot as usize) * TRANSFORM_V_SIZE) as *const TransformV,
                            );
                            TransformV::compose(po, local)
                        } else {
                            old_obj
                        };

                        let ci = node.canon_idx as usize;
                        if ci == B_ROOT {
                            new_obj.trans[0] += plan.pose.root_delta[0] * w;
                            new_obj.trans[1] += plan.pose.root_delta[1] * w;
                            new_obj.trans[2] += plan.pose.root_delta[2] * w;
                            written += 1;
                        } else if ci < NUM_CANON_BONES && (plan.pose.bone_mask & (1u64 << ci)) != 0 {
                            let target_rot = plan.pose.world_delta[ci].mul(cache.bind_rot[ci]);
                            let cur_rot = Quat::from_array(new_obj.rot).normalized();
                            new_obj.rot = Quat::slerp(cur_rot, target_rot, w).to_array();
                            written += 1;
                        }

                        core::ptr::write_unaligned((obj_base + slot * TRANSFORM_V_SIZE) as *mut TransformV, new_obj);
                    }
                    DOFS_WRITTEN.fetch_add(written, Ordering::Relaxed);
                }
            }
        }
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        ret
    }

    fn install_skel_fallback() {
        if SKEL_ORIG.load(Ordering::Acquire) != 0 {
            USING_SKEL_FALLBACK.store(true, Ordering::Release);
            return;
        }
        match unsafe {
            detour_or_chain_rva(
                RVA_SKEL_UPDATE_OBJECTS,
                &PROLOGUE_SKEL_UPDATE_OBJECTS,
                &TAIL_SKEL_UPDATE_OBJECTS,
                skel_update_fallback_detour as *const c_void as usize,
                &SKEL_ORIG,
                &SKEL_RESTORE,
            )
        } {
            Ok(mode) => {
                USING_SKEL_FALLBACK.store(true, Ordering::Release);
                if HOOK_STATE_CODE.load(Ordering::Acquire) != 1 && HOOK_STATE_CODE.load(Ordering::Acquire) != 2 {
                    HOOK_STATE_CODE.store(3, Ordering::Release);
                }
                viper::log!(
                    "vam-anim: crSkeleton::UpdateObjects @ {RVA_SKEL_UPDATE_OBJECTS:#x} hooked ({mode}, orig={:#x})",
                    SKEL_ORIG.load(Ordering::Acquire)
                );
            }
            Err(e) => {
                viper::log!("vam-anim: crSkeleton::UpdateObjects hook failed: {e}");
            }
        }
    }

    /// Installs or chains onto `crExpressions::ProcessAll` (`0x0011_B580`), falling back cleanly
    /// to chained `crSkeleton::UpdateObjects` (`0x04DA_5740`) if needed.
    pub fn install_hooks() -> HookState {
        let cur = hook_state();
        if matches!(cur, HookState::ExprFresh | HookState::ExprChained | HookState::SkelFallback) {
            HOOK_ACTIVE.store(true, Ordering::Release);
            return cur;
        }
        match unsafe {
            detour_or_chain_rva(
                RVA_CR_EXPR_PROCESS_ALL,
                &PROLOGUE_CR_EXPR_PROCESS_ALL,
                &TAIL_CR_EXPR_PROCESS_ALL,
                expr_process_all_detour as *const c_void as usize,
                &EXPR_ORIG,
                &EXPR_RESTORE,
            )
        } {
            Ok(mode) => {
                HOOK_ACTIVE.store(true, Ordering::Release);
                let code = if mode == "fresh" { 1 } else { 2 };
                HOOK_STATE_CODE.store(code, Ordering::Release);
                viper::log!(
                    "vam-anim: crExpressions::ProcessAll @ {RVA_CR_EXPR_PROCESS_ALL:#x} hooked ({mode}, orig={:#x})",
                    EXPR_ORIG.load(Ordering::Acquire)
                );
                hook_state()
            }
            Err(e) => {
                viper::log!("vam-anim: crExpressions::ProcessAll hook failed: {e}; trying crSkeleton::UpdateObjects chain");
                HOOK_STATE_CODE.store(4, Ordering::Release);
                HOOK_ACTIVE.store(true, Ordering::Release);
                install_skel_fallback();
                hook_state()
            }
        }
    }

    /// Cleanly disables hooks, drains in-flight worker threads, and restores chained `E9`/`FF 25`
    /// pointers if we are still at the head of the chain.
    pub fn uninstall_hooks() {
        clear_pose();
        HOOK_ACTIVE.store(false, Ordering::Release);
        USING_SKEL_FALLBACK.store(false, Ordering::Release);
        for _ in 0..100_000 {
            if IN_FLIGHT.load(Ordering::Acquire) == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        unsafe {
            try_restore_chain(&EXPR_RESTORE);
            try_restore_chain(&SKEL_RESTORE);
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
    fn classify_chained_e9_using_live_captures() {
        let base: usize = 0x1_4000_0000;

        // Exact 32-byte capture from live test log at `crExpressions::ProcessAll` (0x11B580):
        // E9 3B 4B AA FF CC*11 + intact tail `48 8D 6C 24 70 48 83 7A 08 00 ...`
        let expr_live: [u8; 32] = [
            0xE9, 0x3B, 0x4B, 0xAA, 0xFF, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
            0xCC, 0xCC, 0x48, 0x8D, 0x6C, 0x24, 0x70, 0x48, 0x83, 0x7A, 0x08, 0x00, 0x4C, 0x89,
            0x4D, 0xF8, 0x48, 0x89,
        ];
        let expr_addr = base + RVA_CR_EXPR_PROCESS_ALL as usize;
        let expected_dest = expr_addr
            .wrapping_add(5)
            .wrapping_add_signed(i32::from_le_bytes([0x3B, 0x4B, 0xAA, 0xFF]) as isize);
        assert_eq!(
            classify_entry_bytes(&expr_live, &PROLOGUE_CR_EXPR_PROCESS_ALL, &TAIL_CR_EXPR_PROCESS_ALL, expr_addr),
            EntryKind::ChainedE9(expected_dest)
        );

        // Exact 32-byte capture from live test log at `crSkeleton::UpdateObjects` (0x4DA5740):
        // E9 BB A8 E1 FA CC*7 + intact tail `48 81 EC 28 01 00 00 ...`
        let skel_live: [u8; 32] = [
            0xE9, 0xBB, 0xA8, 0xE1, 0xFA, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0x48, 0x81,
            0xEC, 0x28, 0x01, 0x00, 0x00, 0xC5, 0x78, 0x29, 0x9C, 0x24, 0x10, 0x01, 0x00, 0x00,
            0xC5, 0x78, 0x29, 0x94,
        ];
        let skel_addr = base + RVA_SKEL_UPDATE_OBJECTS as usize;
        let expected_skel_dest = skel_addr
            .wrapping_add(5)
            .wrapping_add_signed(i32::from_le_bytes([0xBB, 0xA8, 0xE1, 0xFA]) as isize);
        assert_eq!(
            classify_entry_bytes(&skel_live, &PROLOGUE_SKEL_UPDATE_OBJECTS, &TAIL_SKEL_UPDATE_OBJECTS, skel_addr),
            EntryKind::ChainedE9(expected_skel_dest)
        );

        // Corrupt tail MUST fail closed with Mismatch even if byte 0 is E9!
        let mut bad_tail = expr_live;
        bad_tail[16] = 0x90;
        assert_eq!(
            classify_entry_bytes(&bad_tail, &PROLOGUE_CR_EXPR_PROCESS_ALL, &TAIL_CR_EXPR_PROCESS_ALL, expr_addr),
            EntryKind::Mismatch
        );

        // Fresh stock prologue + tail must classify as Fresh!
        let mut fresh = [0u8; 32];
        fresh[..16].copy_from_slice(&PROLOGUE_CR_EXPR_PROCESS_ALL);
        fresh[16..26].copy_from_slice(&TAIL_CR_EXPR_PROCESS_ALL);
        assert_eq!(
            classify_entry_bytes(&fresh, &PROLOGUE_CR_EXPR_PROCESS_ALL, &TAIL_CR_EXPR_PROCESS_ALL, expr_addr),
            EntryKind::Fresh
        );
        assert!(hex_bytes(&PROLOGUE_CR_EXPR_PROCESS_ALL).starts_with("55 41 57 41 56"));
    }

    #[test]
    fn encode_e9_and_ff25_roundtrip() {
        let from = 0x1_4011_B580usize;
        let to = 0x1_3FBC_00C0usize;
        let e9 = encode_e9(from, to).expect("within rel32");
        let rel = i32::from_le_bytes([e9[1], e9[2], e9[3], e9[4]]);
        assert_eq!(from.wrapping_add(5).wrapping_add_signed(rel as isize), to);

        let ff25 = encode_ff25(0x7FF6_ABCD_1234);
        assert_eq!(&ff25[0..6], &[0xFF, 0x25, 0, 0, 0, 0]);
        let decoded = u64::from_le_bytes(ff25[6..14].try_into().unwrap()) as usize;
        assert_eq!(decoded, 0x7FF6_ABCD_1234);
    }

    #[test]
    fn parse_sorted_crframe_dof_table() {
        let mut entries: Vec<(u32, u32, u8, u16)> = Vec::new();
        entries.push((CANON_BONE_HASHES[B_ROOT], TRACK_BONE_TRANSLATION, FMT_VEC3, 0));
        entries.push((CANON_BONE_HASHES[B_PELVIS], TRACK_BONE_ROTATION, FMT_QUAT, 4));
        entries.push((CANON_BONE_HASHES[crate::ik_solver::B_HEAD], TRACK_BONE_ROTATION, FMT_QUAT, 8));
        entries.push((0xFFA7_2C3E, TRACK_FACIAL_TRANSLATION, FMT_PAIR, 12));
        entries.push((0x3CAA_0E93, TRACK_FACIAL_TRANSLATION, FMT_FLOAT, 14));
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

        let mut unsorted = raw.clone();
        let last = unsorted.len() - DOF_ENTRY_SIZE;
        for k in 0..DOF_ENTRY_SIZE {
            unsorted.swap(k, last + k);
        }
        assert!(parse_frame_dof_entries(0x1234_5000, &unsorted).is_none());
    }
}
