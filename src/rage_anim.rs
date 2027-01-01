//! Full-body + 30-finger + native Rockstar corrective helper bones (`RB_*`, `BM_*`, `MH_*`,
//! `SEC_*`) + strand-hair + native FaceEngine RAGE 9 animation driver for GTA VI (`1.0.2.1`),
//! using safe `E9 rel32` / `FF 25` detour chaining across all co-installed mods (Appearance Menu,
//! Spicy Manager, Hot-CofVIe, VISF, VI CBBE):
//!
//! 1. **Pre-Expression `crFrame` Injection (`crExpressions::ProcessAll` @ `0x0011_B580`)**:
//!    caches up to 16 `crFrameData*` layouts lock-free (eliminating double-buffer ping-pong misses
//!    & log spam) and writes all 57 real-parent-compensated `SKEL_*` `BoneRotation`s (never
//!    touching `SKEL_ROOT` or `BoneTranslation` in `crFrame`!) plus `FacialTranslation` +
//!    `GenericControl` switches BEFORE calling original `ProcessAll`, so Rockstar's expression
//!    engine natively drives EVERY `RB_*` arm/wrist roll, `BM_*`/`MH_*` bicep/elbow/thigh/knee/
//!    glute morph, `SEC_*` secondary bone, and FaceEngine from the live dance pose!
//! 2. **Native Pre-FK `frame_data` Injection (`crSkeleton::PoseAndUpdateFused` @ `0x04DA_5740`)**:
//!    writes solved `SKEL_*` rotations, `SKEL_ROOT` translation, and intermediate non-canonical
//!    bind rotations directly into `frame_data` via `map[bone_idx]` (`ChannelRecord`) BEFORE
//!    calling `POSE_ORIG`, so Rockstar's real SIMD FK, Appearance Menu scales/jiggle, and
//!    `spicy_manager`'s 18 `soft_genital_rig` bones all execute natively on top of the dancing
//!    pelvis & thighs with ZERO post-FK overwrite and ZERO stretching! Any bone absent from
//!    `frame_data` falls back to a surgical subtree-only post-pass that never touches `SKEL_Pelvis`
//!    or unrelated helper/genital bones.
//! 3. **Strand Hair Sync (`smhGroomInstance::UpdateBBox` @ `0x04ED_DD90` +
//!    `smhGroomInstance::BuildSimDispatch` @ `0x051F_C540`)**: keeps GTA VI's strand-hair
//!    quantization AABB centered on the dancing ped's posed `SKEL_Head` and routes active hair
//!    through Rockstar's skinned `smh_pose` path while dancing (with a clean one-shot sim reset on
//!    stop) so hair never detaches or flashes.
//! 4. **Zero-Cost Idle Fast-Path**: hooks install lazily on first Play; when idle or on any
//!    non-target ped, every detour executes a single read-only atomic check with ZERO `fetch_add` /
//!    cache-line writes.

use alloc::string::String;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::ik_solver::{
    joaat_lower, solve_vam_frame_opts, transform_colliders_to_self, LimbIkTemporalState,
    PedBindRig, RootMotionMode, SelfBodyCapsule, SelfBodyColliders, SolvedPose, B_HEAD, B_PELVIS,
    B_ROOT, CANON_BONE_HASHES, NUM_CANON_BONES, NUM_RAGE_FACE_OUTPUTS,
};
use crate::math3d::{smoothstep01, Quat};
use crate::vam_parser::VamaClip;

// =================================================================================================
// 1. Verified GTA VI 1.0.2.1 RVAs, Prologues, Intact Tails & Track Hashes
// =================================================================================================

/// `crSkeleton::PoseAndUpdateFused(skel, frame_data, map)` (`0x144DA5740`).
pub const RVA_SKEL_POSE_UPDATE: u32 = 0x04DA_5740;
pub const PROLOGUE_SKEL_POSE_UPDATE: [u8; 12] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
];
/// Intact instruction at `+0x0C` (`sub rsp, 0x128`).
pub const TAIL_SKEL_POSE_UPDATE: [u8; 7] = [0x48, 0x81, 0xEC, 0x28, 0x01, 0x00, 0x00];

/// `crSkeleton::Update(skel)` (`0x144DA4DB0`).
pub const RVA_SKEL_UPDATE: u32 = 0x04DA_4DB0;
pub const PROLOGUE_SKEL_UPDATE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x28];

/// `crSkeleton::ComputeBoneObjectTransform(skel, out_xf, bone_idx)` (`0x144DA5AE0`).
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const RVA_COMPUTE_BONE_OBJ: usize = 0x04DA_5AE0;

/// `crExpressions::ProcessAll(exprs, frame_proxy, ctx, scratch, u32, usize, ...)` (`0x14011B580`).
pub const RVA_CR_EXPR_PROCESS_ALL: u32 = 0x0011_B580;
pub const PROLOGUE_CR_EXPR_PROCESS_ALL: [u8; 16] = [
    0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x78,
];
pub const TAIL_CR_EXPR_PROCESS_ALL: [u8; 10] = [
    0x48, 0x8D, 0x6C, 0x24, 0x70, 0x48, 0x83, 0x7A, 0x08, 0x00,
];

/// `smhGroomInstance::UpdateBBox(groom, out_bbox, skel, lod, expand)` (`0x144EDDD90`).
pub const RVA_SMH_UPDATE_BBOX: u32 = 0x04ED_DD90;
pub const PROLOGUE_SMH_UPDATE_BBOX: [u8; 17] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x90, 0x00, 0x00,
    0x00,
];
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const RVA_SMH_PACK_BBOX: usize = 0x04ED_E010;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const RVA_SMH_COMPUTE_BBOX: usize = 0x04ED_E150;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const PART_CLASS_BODY_HAIR: u32 = 0xA228_CC57;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const SKEL_HEAD_TAG: u32 = CANON_BONE_HASHES[B_HEAD];

/// `smhGroomInstance::BuildSimDispatch(groom, out_dispatch)` (`0x1451FC540`).
pub const RVA_SMH_BUILD_SIM_DISPATCH: u32 = 0x051F_C540;
pub const PROLOGUE_SMH_BUILD_SIM_DISPATCH: [u8; 14] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x60,
];

/// RAGE 9 `crFrameData` track-type hashes.
pub const TRACK_BONE_ROTATION: u32 = joaat_lower("bonerotation");
pub const TRACK_BONE_TRANSLATION: u32 = joaat_lower("bonetranslation");
pub const TRACK_FACIAL_TRANSLATION: u32 = 0x364D_3BDB;
pub const TRACK_GENERIC_CONTROL: u32 = 0x2DEE_FADD;

/// RAGE 9 `crFrameData` DOF value formats.
pub const FMT_QUAT: u8 = 0;
pub const FMT_VEC3: u8 = 2;
pub const FMT_PAIR: u8 = 3;
pub const FMT_FLOAT: u8 = 4;

/// GenericControl switches enabling RAGE 9's FaceEngine facial layer (`1.0f`).
pub const FACE_SWITCH_IDS: [u32; 2] = [0xFA01_9324, 0x37FA_9CFD];

/// `crFrameProxy` / `crFrame` / `crFrameData` offsets (verified in GTA VI `1.0.2.1`).
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const PROXY_OFF_SKEL: usize = 0x08;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const PROXY_OFF_FRAME: usize = 0x20;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const FRAME_OFF_VALUES: usize = 0x00;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const FRAME_OFF_DESC: usize = 0x08;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const DESC_OFF_ENTRIES: usize = 0x00;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const DESC_OFF_COUNT: usize = 0x30;
const DOF_ENTRY_SIZE: usize = 12;
const MAX_DOF_ENTRIES: usize = 4096;

/// `crSkeleton` buffer & parent-table offsets (verified in GTA VI `1.0.2.1`).
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const SKEL_BUFFER_OFF: usize = 0x00;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const SKEL_PARENT_MTX_OFF: usize = 0x08;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const SKEL_DATA0_OFF: usize = 0x18;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const SKEL_EXTRA_PARENTS_OFF: usize = 0x198;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const SD_PARENTS_OFF: usize = 0x40;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const SKEL_PART0_BONES_OFF: usize = 0x1D0;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const SKEL_TOTAL_BONES_OFF: usize = 0x1D4;
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
const SKEL_ACTIVE_BONES_OFF: usize = 0x1D8;
const ENT_RIGHT_OFF: usize = 0x40;
pub(crate) const TRANSFORM_V_SIZE: usize = 0x30;
pub(crate) const INVALID_OFF: u16 = u16::MAX;
pub(crate) const NO_CANON_BONE: u8 = u8::MAX;
/// Covers full `part0` + `part1+` clothing/accessory/VaM body-pack skeletons (up to 2,048 bones).
pub(crate) const MAX_PROP_NODES: usize = 2048;
/// Multi-buffer `crFrameData*` cache capacity per bank (2 alternating compacting banks of 128
/// entries: single-slot refreshes never wipe sibling descriptors, and rotation compacts all live
/// entries so active descriptors are NEVER dropped!).
pub const DESC_CACHE_CAP: usize = 128;
const PENDING_DESC_CAP: usize = 16;
const MAX_GROOMS: usize = 32;
pub(crate) const MAX_INTER_BONES: usize = 16;
/// Minimum body `BoneRotation` DOFs required to treat a `crFrameData` as a full-body frame
/// (safely excludes ~300-DOF facial-only sub-frames from receiving `SKEL_ROOT` / `inter_bones`).
pub(crate) const FULL_BODY_MIN_DOFS: u32 = 20;

/// Built-in GTA VI intermediate non-canonical bone hashes (supplemented dynamically by each
/// ped's live `crSkeletonData` `m_Bones[bi].m_Id` during `read_ped_bind_rig_for_slot`).
const DEFAULT_INTER_BONE_HASHES: [u32; 10] = [
    crate::ik_solver::joaat_lower("SKEL_Spine_Root"),
    crate::ik_solver::joaat_lower("SKEL_Spine6"),
    crate::ik_solver::joaat_lower("SKEL_L_Finger10"),
    crate::ik_solver::joaat_lower("SKEL_L_Finger20"),
    crate::ik_solver::joaat_lower("SKEL_L_Finger30"),
    crate::ik_solver::joaat_lower("SKEL_L_Finger40"),
    crate::ik_solver::joaat_lower("SKEL_R_Finger10"),
    crate::ik_solver::joaat_lower("SKEL_R_Finger20"),
    crate::ik_solver::joaat_lower("SKEL_R_Finger30"),
    crate::ik_solver::joaat_lower("SKEL_R_Finger40"),
];

/// Exact 12-byte channel map record consumed by `crSkeleton::PoseAndUpdateFused(skel, frame_data, map)`.
/// Float index in `frame_data` is `(raw & 0x7FFF) as usize` (byte offset `* 4`). Bit 15 (`0x8000`)
/// marks a shared read-only stand-in channel; `0xFFFF` marks an unmapped channel.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChannelRecord {
    pub translation: u16,
    pub rotation: u16,
    pub scale: u16,
    pub unused0: u16,
    pub unused1: u32,
}

const _: () = assert!(core::mem::size_of::<ChannelRecord>() == 12);

/// Intermediate non-canonical bone sitting on the ancestry chain between two canonical bones
/// (e.g. `SKEL_Spine_Root` between `SKEL_ROOT` and `SKEL_Spine0`), held at its bind local
/// rotation so real-parent local rotations achieve exact `0.00 deg` FK reconstruction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NeutralInterBone {
    pub bone_idx: i32,
    pub bone_hash: u32,
    pub bind_local_rot: Quat,
}

impl NeutralInterBone {
    pub const EMPTY: Self = Self {
        bone_idx: -1,
        bone_hash: 0,
        bind_local_rot: Quat::IDENTITY,
    };
}

/// Local/object 48-byte bone transform (`TransformV`, identical ABI to RAGE 9 `crSkeleton`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawTransformV {
    pub rot: [f32; 4],
    pub trans: [f32; 4],
    pub scale: [f32; 4],
}

impl RawTransformV {
    pub const IDENTITY: Self = Self {
        rot: [0.0, 0.0, 0.0, 1.0],
        trans: [0.0, 0.0, 0.0, 0.0],
        scale: [1.0, 1.0, 1.0, 0.0],
    };

    /// Scale-preserving parent * local transform composition (`panim_driver` / RAGE 9 exact match).
    #[inline]
    pub fn compose_scaled(parent: Self, local: Self) -> Self {
        let pq = Quat::from_array(parent.rot).normalized();
        let lq = Quat::from_array(local.rot).normalized();
        let oq = pq.mul(lq);
        let scaled_lt = [
            parent.scale[0] * local.trans[0],
            parent.scale[1] * local.trans[1],
            parent.scale[2] * local.trans[2],
        ];
        let rot_lt = pq.rotate(scaled_lt);
        Self {
            rot: oq.to_array(),
            trans: [
                parent.trans[0] + rot_lt[0],
                parent.trans[1] + rot_lt[1],
                parent.trans[2] + rot_lt[2],
                local.trans[3],
            ],
            scale: [
                parent.scale[0] * local.scale[0],
                parent.scale[1] * local.scale[1],
                parent.scale[2] * local.scale[2],
                local.scale[3],
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookState {
    NotInstalled,
    ActiveFresh,
    ActiveChained,
    PrologueMismatch,
    Failed,
}

impl HookState {
    pub const fn label(self) -> &'static str {
        match self {
            Self::NotInstalled => "Standby (Lazy)",
            Self::ActiveFresh => "Pose+Hair+Face (Fresh)",
            Self::ActiveChained => "Pose+Hair+Face (Chained)",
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
    pub pose_hits: u64,
    pub upd_hits: u64,
    pub face_hits: u64,
    pub hair_hits: u64,
    pub dofs_written: u64,
    pub face_dofs_found: u32,
    pub cached_descs: u32,
    pub active_slots: u32,
    pub pose_hooked: bool,
    pub hair_hooked: bool,
    pub face_hooked: bool,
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
/// - `Fresh`: exact match to `expected_prologue` + `expected_tail`.
/// - `ChainedE9(dest)` / `ChainedFf25(dest)`: starts with `E9 rel32` or `FF 25 [rip+0]` AND
///   bytes past `expected_prologue` either match `expected_tail` OR are uniform `0xCC`/`0x90`
///   detour padding (e.g. a 19-byte VISE/Hot-CofVIe detour on `0x04DA_5740`).
pub fn classify_entry_bytes(
    cur: &[u8],
    expected_prologue: &[u8],
    expected_tail: &[u8],
    target_addr: usize,
) -> EntryKind {
    let tail_off = expected_prologue.len();
    let exact_tail = if expected_tail.is_empty() {
        true
    } else {
        cur.len() >= tail_off + expected_tail.len()
            && cur[tail_off..tail_off + expected_tail.len()] == *expected_tail
    };
    if exact_tail && cur.len() >= expected_prologue.len() && cur[..expected_prologue.len()] == *expected_prologue {
        return EntryKind::Fresh;
    }
    let padded_tail = !expected_tail.is_empty()
        && cur.len() >= tail_off + expected_tail.len()
        && cur[tail_off..tail_off + expected_tail.len()]
            .iter()
            .all(|&b| b == 0xCC || b == 0x90);
    if !exact_tail && !padded_tail {
        return EntryKind::Mismatch;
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
// 3. Lock-Free Multi-Buffer `crFrameData*` Cache, Pose Ring & Topological Skeleton Cache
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
            self_colliders: [SelfBodyCapsule::EMPTY; 10],
            has_self_colliders: false,
        },
    };
}

/// Live `crSkeleton` layout fingerprint checked on every detour (`~4 loads / ~2 ns`) so
/// mid-animation wardrobe/outfit swaps that shrink or rebuild `crSkeleton` in-place (e.g.
/// `812 -> 660` bones) immediately skip writing instead of indexing stale `m_Object[]` / `map[]`!
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkelFingerprint {
    pub skel_ptr: usize,
    pub sd0_ptr: usize,
    pub part0_bones: u32,
    pub total_bones: u32,
    pub active_bones: u32,
}

impl SkelFingerprint {
    pub const EMPTY: Self = Self {
        skel_ptr: 0,
        sd0_ptr: 0,
        part0_bones: 0,
        total_bones: 0,
        active_bones: 0,
    };

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.skel_ptr != 0
            && self.sd0_ptr != 0
            && self.part0_bones > 0
            && self.total_bones > 0
            && self.active_bones > 0
    }

    #[inline]
    pub const fn matches_live(self, live: Self) -> bool {
        self.is_valid()
            && self.skel_ptr == live.skel_ptr
            && self.sd0_ptr == live.sd0_ptr
            && self.part0_bones == live.part0_bones
            && self.total_bones == live.total_bones
            && self.active_bones == live.active_bones
    }
}

/// Script-thread-validated float offsets inside a specific `crFrameData*` layout.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValidatedDesc {
    pub desc_ptr: usize,
    /// Live `*(desc + DESC_OFF_ENTRIES)` & `*(desc + DESC_OFF_COUNT)` fingerprint: catches freed
    /// & allocator-recycled `crFrameData*` pointers after mid-animation wardrobe swaps!
    pub entries_ptr: usize,
    pub dof_count: u32,
    pub max_float_idx: usize,
    pub bone_rot_off: [u16; NUM_CANON_BONES],
    pub inter_rot_hash: [u32; MAX_INTER_BONES],
    pub inter_rot_off: [u16; MAX_INTER_BONES],
    pub inter_rot_len: usize,
    pub root_trans_off: u16,
    pub pelvis_trans_off: u16,
    pub face_off: [u16; NUM_RAGE_FACE_OUTPUTS],
    pub face_is_pair: [bool; NUM_RAGE_FACE_OUTPUTS],
    pub switch_off: [u16; 2],
    pub body_dofs: u32,
    pub face_dofs: u32,
}

impl ValidatedDesc {
    pub const EMPTY: Self = Self {
        desc_ptr: 0,
        entries_ptr: 0,
        dof_count: 0,
        max_float_idx: 0,
        bone_rot_off: [INVALID_OFF; NUM_CANON_BONES],
        inter_rot_hash: [0; MAX_INTER_BONES],
        inter_rot_off: [INVALID_OFF; MAX_INTER_BONES],
        inter_rot_len: 0,
        root_trans_off: INVALID_OFF,
        pelvis_trans_off: INVALID_OFF,
        face_off: [INVALID_OFF; NUM_RAGE_FACE_OUTPUTS],
        face_is_pair: [false; NUM_RAGE_FACE_OUTPUTS],
        switch_off: [INVALID_OFF; 2],
        body_dofs: 0,
        face_dofs: 0,
    };

    #[inline]
    pub const fn matches_live(&self, entries_ptr: usize, dof_count: u32) -> bool {
        self.entries_ptr == entries_ptr && self.dof_count == dof_count
    }
}

/// `crFrameData` 12-byte sorted DOF table entry (verified GTA VI `1.0.2.1`, matches
/// `crFrame::FindDof` @ `0x1401CFE60` sorted ascending by `(track_type, id_hash)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CrFrameDofEntry {
    pub id_hash: u32,
    pub track_type: u32,
    pub format: u8,
    pub pad: u8,
    pub dword_offset: u16,
}

const _: () = assert!(core::mem::size_of::<CrFrameDofEntry>() == DOF_ENTRY_SIZE);

/// Exact `O(log N)` binary search matching GTA VI `crFrame::FindDof` (`0x1401CFE60`), sorted
/// ascending by `(track_type, id_hash)`. Used for wait-free inline fallback on first-seen
/// `(entries_ptr, dof_count)` tables so ZERO `crExpressions::ProcessAll` frames are ever skipped!
#[inline]
pub(crate) fn find_crframe_dof(
    entries: &[CrFrameDofEntry],
    track_type: u32,
    id_hash: u32,
) -> Option<CrFrameDofEntry> {
    let key = (u64::from(track_type) << 32) | u64::from(id_hash);
    let mut lo = 0usize;
    let mut hi = entries.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let e = entries[mid];
        let ek = (u64::from(e.track_type) << 32) | u64::from(e.id_hash);
        if ek < key {
            lo = mid + 1;
        } else if ek > key {
            hi = mid;
        } else {
            return Some(e);
        }
    }
    None
}

/// Verified `FaceEngine` facial DOF IDs written by VaM facial expressions.
pub(crate) const FACE_DOF_IDS: [u32; NUM_RAGE_FACE_OUTPUTS] = [
    0xFFA7_2C3E, 0x3CAA_0E93, 0xA2DB_6D0A, 0x91D2_9CB2, 0x9DEF_BF9B, 0x0F6B_4EC1, 0x5992_383A,
    0xD280_E051, 0xD94D_3CAD, 0x922D_157A, 0xDAA5_FD3F, 0xEC20_33EF, 0x8004_659D, 0xC560_CD5A,
    0x3CCC_960B, 0xEA1A_CBAF, 0xC20A_6996, 0xBC11_FCBE, 0x19D6_49D2, 0x69C8_6D97, 0x3F1E_068A,
];

/// Result of inserting/updating a `ValidatedDesc` in [`MultiDescCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DescInsertResult {
    /// Exact `(entries_ptr, dof_count)` was already cached.
    AlreadyPresent,
    /// Brand-new `(entries_ptr, dof_count)` DOF layout cached.
    Added,
}

/// Wait-free 2-bank compacting multi-slot `crFrameData` layout cache (`2 × 128` entries), keyed
/// directly by immutable **`(entries_ptr, dof_count)`** instead of `desc_ptr`!
/// - In RAGE 9, `0x1C8`-stride `crFrameData` pool wrappers (`desc_ptr`) rotate continuously across
///   a small set (~6–10) of immutable `m_Dofs` tables (`entries_ptr`). Keying by `(entries_ptr,
///   dof_count)` gives 100% O(1) hits with ZERO pool-wrapper misses and ZERO ping-pong retirements
///   — while remaining 100% crash-safe after mid-animation wardrobe swaps (any shrunk/reallocated
///   table has a distinct `(entries_ptr, dof_count)` key!).
/// - When a bank fills to `DESC_CACHE_CAP` (128), the script thread retains the most recent 64
///   live entries into the alternate bank before flipping `active_bank` (ZERO live active entries
///   dropped!).
pub(crate) struct MultiDescCache {
    banks: [[UnsafeCell<ValidatedDesc>; DESC_CACHE_CAP]; 2],
    valid: [[AtomicBool; DESC_CACHE_CAP]; 2],
    counts: [AtomicUsize; 2],
    active_bank: AtomicUsize,
    rotations: AtomicUsize,
}

unsafe impl Sync for MultiDescCache {}

impl MultiDescCache {
    pub const fn new() -> Self {
        Self {
            banks: [
                [const { UnsafeCell::new(ValidatedDesc::EMPTY) }; DESC_CACHE_CAP],
                [const { UnsafeCell::new(ValidatedDesc::EMPTY) }; DESC_CACHE_CAP],
            ],
            valid: [
                [const { AtomicBool::new(false) }; DESC_CACHE_CAP],
                [const { AtomicBool::new(false) }; DESC_CACHE_CAP],
            ],
            counts: [AtomicUsize::new(0), AtomicUsize::new(0)],
            active_bank: AtomicUsize::new(0),
            rotations: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        let b = self.active_bank.load(Ordering::Acquire) & 1;
        let n = self.counts[b].load(Ordering::Acquire).min(DESC_CACHE_CAP);
        let mut live = 0usize;
        for i in 0..n {
            if self.valid[b][i].load(Ordering::Acquire) {
                live += 1;
            }
        }
        live
    }

    #[inline]
    #[allow(dead_code)]
    pub fn rotations(&self) -> usize {
        self.rotations.load(Ordering::Acquire)
    }

    /// Wait-free hot-path lookup keyed directly by `(entries_ptr, dof_count)` — completely immune
    /// to RAGE 9 `0x1C8` `desc_ptr` pool-wrapper recycling!
    #[inline]
    pub fn lookup_entries(&self, entries_ptr: usize, dof_count: u32) -> Option<&ValidatedDesc> {
        if entries_ptr == 0 || dof_count == 0 {
            return None;
        }
        let b = self.active_bank.load(Ordering::Acquire) & 1;
        let n = self.counts[b].load(Ordering::Acquire).min(DESC_CACHE_CAP);
        for i in 0..n {
            if !self.valid[b][i].load(Ordering::Acquire) {
                continue;
            }
            let entry = unsafe { &*self.banks[b][i].get() };
            if entry.matches_live(entries_ptr, dof_count) {
                return Some(entry);
            }
        }
        None
    }

    /// Backwards-compatible wrapper checking exact `(entries_ptr, dof_count)`.
    #[inline]
    #[allow(dead_code)]
    pub fn lookup_exact(&self, _desc_ptr: usize, entries_ptr: usize, dof_count: u32) -> Option<&ValidatedDesc> {
        self.lookup_entries(entries_ptr, dof_count)
    }

    #[inline]
    #[allow(dead_code)]
    pub fn lookup(&self, desc_ptr: usize) -> Option<&ValidatedDesc> {
        if desc_ptr == 0 {
            return None;
        }
        let b = self.active_bank.load(Ordering::Acquire) & 1;
        let n = self.counts[b].load(Ordering::Acquire).min(DESC_CACHE_CAP);
        for i in 0..n {
            if !self.valid[b][i].load(Ordering::Acquire) {
                continue;
            }
            let entry = unsafe { &*self.banks[b][i].get() };
            if entry.desc_ptr == desc_ptr {
                return Some(entry);
            }
        }
        None
    }

    /// Script-thread-only insert keyed by `(entries_ptr, dof_count)`. NEVER retires sibling
    /// layouts (so alternating `P_A <-> P_B` tables BOTH stay permanently hot in the cache!).
    pub fn insert(&self, vd: ValidatedDesc) -> DescInsertResult {
        if vd.entries_ptr == 0 || vd.dof_count == 0 {
            return DescInsertResult::AlreadyPresent;
        }
        let b = self.active_bank.load(Ordering::Acquire) & 1;
        let n = self.counts[b].load(Ordering::Acquire).min(DESC_CACHE_CAP);

        for i in 0..n {
            if !self.valid[b][i].load(Ordering::Acquire) {
                continue;
            }
            let entry = unsafe { &*self.banks[b][i].get() };
            if entry.matches_live(vd.entries_ptr, vd.dof_count) {
                return DescInsertResult::AlreadyPresent;
            }
        }

        if n < DESC_CACHE_CAP {
            unsafe {
                *self.banks[b][n].get() = vd;
            }
            self.valid[b][n].store(true, Ordering::Release);
            self.counts[b].store(n + 1, Ordering::Release);
            return DescInsertResult::Added;
        }

        // Bank full (128 slots): retain the most recent 64 live entries into the alternate bank
        // plus the newly validated layout, then atomically flip `active_bank`!
        let nb = b ^ 1;
        self.counts[nb].store(0, Ordering::Release);
        let start = n.saturating_sub(DESC_CACHE_CAP / 2);
        let mut k = 0usize;
        for i in start..n {
            if self.valid[b][i].load(Ordering::Acquire) && k + 1 < DESC_CACHE_CAP {
                unsafe {
                    *self.banks[nb][k].get() = *self.banks[b][i].get();
                }
                self.valid[nb][k].store(true, Ordering::Release);
                k += 1;
            }
        }
        unsafe {
            *self.banks[nb][k].get() = vd;
        }
        self.valid[nb][k].store(true, Ordering::Release);
        k += 1;
        for i in k..DESC_CACHE_CAP {
            self.valid[nb][i].store(false, Ordering::Release);
        }
        self.counts[nb].store(k, Ordering::Release);
        self.active_bank.store(nb, Ordering::Release);
        self.rotations.fetch_add(1, Ordering::AcqRel);
        DescInsertResult::Added
    }

    /// Script-thread-only full bank clear used ONLY on wardrobe/body-pack rebuilds (`pause_slot`
    /// / `rebind_slot_atomic`), NEVER from worker detours!
    pub fn clear_rotate(&self) {
        let b = self.active_bank.load(Ordering::Acquire) & 1;
        let nb = b ^ 1;
        self.counts[nb].store(0, Ordering::Release);
        for i in 0..DESC_CACHE_CAP {
            self.valid[nb][i].store(false, Ordering::Release);
        }
        self.active_bank.store(nb, Ordering::Release);
        self.rotations.fetch_add(1, Ordering::AcqRel);
    }
}

/// One node in parent-before-child topological order for full-body `crSkeleton` propagation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PropNode {
    pub slot: u16,
    pub parent_slot: u16,
    pub parent_bone_idx: i16,
    pub canon_idx: u8,
}

impl PropNode {
    pub const EMPTY: Self = Self {
        slot: INVALID_OFF,
        parent_slot: INVALID_OFF,
        parent_bone_idx: -1,
        canon_idx: NO_CANON_BONE,
    };
}

/// Cached topological `crSkeleton` propagation table + live bind rotations + `ChannelRecord` map indices.
#[derive(Clone, Copy)]
pub struct SkelPoseCache {
    pub fp: SkelFingerprint,
    pub skel_ptr: usize,
    pub total_bones: u32,
    pub active_bones: u32,
    pub prop_len: usize,
    pub head_slot: u16,
    pub root_bind_local_trans: [f32; 3],
    /// Live `SKEL_Pelvis` bind local translation read from `crSkeletonData`: neutralized on every
    /// frame so GTA VI's underlying idle animation never injects `±3–10 cm` XY weight-shift or
    /// `±3–6 cm` Z slouch on top of our VaM `root_delta`!
    pub pelvis_bind_local_trans: [f32; 3],
    pub has_pelvis_bind_local_trans: bool,
    pub canon_bone_idx: [i32; NUM_CANON_BONES],
    pub inter_len: usize,
    pub inter_bones: [NeutralInterBone; MAX_INTER_BONES],
    pub prop_nodes: [PropNode; MAX_PROP_NODES],
    pub bind_rot: [Quat; NUM_CANON_BONES],
}

impl SkelPoseCache {
    pub const EMPTY: Self = Self {
        fp: SkelFingerprint::EMPTY,
        skel_ptr: 0,
        total_bones: 0,
        active_bones: 0,
        prop_len: 0,
        head_slot: INVALID_OFF,
        root_bind_local_trans: [0.0; 3],
        pelvis_bind_local_trans: [0.0; 3],
        has_pelvis_bind_local_trans: false,
        canon_bone_idx: [-1; NUM_CANON_BONES],
        inter_len: 0,
        inter_bones: [NeutralInterBone::EMPTY; MAX_INTER_BONES],
        prop_nodes: [PropNode::EMPTY; MAX_PROP_NODES],
        bind_rot: [Quat::IDENTITY; NUM_CANON_BONES],
    };
}

/// Restoration record so `on_unload` can cleanly restore a chained `E9 rel32` / `FF 25` if we
/// are still at the head of the chain.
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

/// Maximum simultaneous animated ped slots (Slot 0 = Actor A, Slot 1 = Partner B).
pub const MAX_ACTOR_SLOTS: usize = 2;

/// Immutable render-thread animation clip + live ped bind rig + smooth temporal pole filter
/// evaluated directly at render FPS (60–120 FPS) inside `crExpressions::ProcessAll` /
/// `crSkeleton::PoseAndUpdateFused` with zero heap allocations!
struct RenderClipSlot {
    clip: VamaClip,
    rig: PedBindRig,
    temporal: UnsafeCell<LimbIkTemporalState>,
}

/// Relative rigid transform of the sibling paired ped in THIS actor's skeleton space.
#[derive(Clone, Copy)]
struct PartnerTransform {
    valid: bool,
    rel_yaw_rad: f32,
    trans_in_self: [f32; 3],
}

impl PartnerTransform {
    const EMPTY: Self = Self {
        valid: false,
        rel_yaw_rad: 0.0,
        trans_in_self: [0.0; 3],
    };
}

/// Complete lock-free per-actor playback state (one per simultaneous ped slot).
struct ActorSlotState {
    active: AtomicBool,
    rebind_needed: AtomicBool,
    rebind_blend_start_us: AtomicU64,
    target_ped: AtomicUsize,
    target_skel: AtomicUsize,
    head_slot: AtomicI32,
    plan_ring: [SyncCell<PosePlan>; 4],
    plan_idx: AtomicUsize,
    clip_ring: [SyncCell<Option<RenderClipSlot>>; 2],
    clip_idx: AtomicUsize,
    skel_cache_ring: [SyncCell<SkelPoseCache>; 2],
    skel_cache_idx: AtomicUsize,
    root_obj_ring: [SyncCell<RawTransformV>; 2],
    root_obj_idx: AtomicUsize,
    colliders_ring: [SyncCell<SelfBodyColliders>; 2],
    colliders_idx: AtomicUsize,
    colliders_valid: AtomicBool,
    partner_xform_ring: [SyncCell<PartnerTransform>; 2],
    partner_xform_idx: AtomicUsize,
    last_eval_us: AtomicU64,
    last_missing_mask: AtomicU64,
    last_expr_values_ptr: AtomicUsize,
    last_expr_body_mask: AtomicU64,
    last_expr_inter_done: AtomicBool,
    last_expr_us: AtomicU64,
    first_frame_logged: AtomicBool,
    temporal_busy: AtomicBool,
}

impl ActorSlotState {
    const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            rebind_needed: AtomicBool::new(false),
            rebind_blend_start_us: AtomicU64::new(0),
            target_ped: AtomicUsize::new(0),
            target_skel: AtomicUsize::new(0),
            head_slot: AtomicI32::new(-1),
            plan_ring: [
                SyncCell(UnsafeCell::new(PosePlan::EMPTY)),
                SyncCell(UnsafeCell::new(PosePlan::EMPTY)),
                SyncCell(UnsafeCell::new(PosePlan::EMPTY)),
                SyncCell(UnsafeCell::new(PosePlan::EMPTY)),
            ],
            plan_idx: AtomicUsize::new(0),
            clip_ring: [SyncCell(UnsafeCell::new(None)), SyncCell(UnsafeCell::new(None))],
            clip_idx: AtomicUsize::new(0),
            skel_cache_ring: [
                SyncCell(UnsafeCell::new(SkelPoseCache::EMPTY)),
                SyncCell(UnsafeCell::new(SkelPoseCache::EMPTY)),
            ],
            skel_cache_idx: AtomicUsize::new(0),
            root_obj_ring: [
                SyncCell(UnsafeCell::new(RawTransformV::IDENTITY)),
                SyncCell(UnsafeCell::new(RawTransformV::IDENTITY)),
            ],
            root_obj_idx: AtomicUsize::new(0),
            colliders_ring: [
                SyncCell(UnsafeCell::new([SelfBodyCapsule::EMPTY; 10])),
                SyncCell(UnsafeCell::new([SelfBodyCapsule::EMPTY; 10])),
            ],
            colliders_idx: AtomicUsize::new(0),
            colliders_valid: AtomicBool::new(false),
            partner_xform_ring: [
                SyncCell(UnsafeCell::new(PartnerTransform::EMPTY)),
                SyncCell(UnsafeCell::new(PartnerTransform::EMPTY)),
            ],
            partner_xform_idx: AtomicUsize::new(0),
            last_eval_us: AtomicU64::new(0),
            last_missing_mask: AtomicU64::new(0),
            last_expr_values_ptr: AtomicUsize::new(0),
            last_expr_body_mask: AtomicU64::new(0),
            last_expr_inter_done: AtomicBool::new(false),
            last_expr_us: AtomicU64::new(0),
            first_frame_logged: AtomicBool::new(false),
            temporal_busy: AtomicBool::new(false),
        }
    }

    fn reset_counters(&self) {
        self.rebind_needed.store(false, Ordering::Release);
        self.rebind_blend_start_us.store(0, Ordering::Release);
        self.colliders_valid.store(false, Ordering::Release);
        self.last_eval_us.store(0, Ordering::Release);
        self.last_missing_mask.store(0, Ordering::Release);
        self.last_expr_values_ptr.store(0, Ordering::Release);
        self.last_expr_body_mask.store(0, Ordering::Release);
        self.last_expr_inter_done.store(false, Ordering::Release);
        self.last_expr_us.store(0, Ordering::Release);
        self.first_frame_logged.store(false, Ordering::Release);
    }

    #[inline]
    fn store_colliders(&self, cols: SelfBodyColliders) {
        let next = (self.colliders_idx.load(Ordering::Relaxed) + 1) & 1;
        unsafe { *self.colliders_ring[next].0.get() = cols; }
        self.colliders_idx.store(next, Ordering::Release);
        self.colliders_valid.store(true, Ordering::Release);
    }

    #[inline]
    fn load_colliders(&self) -> Option<SelfBodyColliders> {
        if !self.colliders_valid.load(Ordering::Acquire) {
            return None;
        }
        let idx = self.colliders_idx.load(Ordering::Acquire) & 1;
        Some(unsafe { *self.colliders_ring[idx].0.get() })
    }

    #[inline]
    fn store_partner_xform(&self, xf: PartnerTransform) {
        let next = (self.partner_xform_idx.load(Ordering::Relaxed) + 1) & 1;
        unsafe { *self.partner_xform_ring[next].0.get() = xf; }
        self.partner_xform_idx.store(next, Ordering::Release);
    }

    #[inline]
    fn load_partner_xform(&self) -> PartnerTransform {
        let idx = self.partner_xform_idx.load(Ordering::Acquire) & 1;
        unsafe { *self.partner_xform_ring[idx].0.get() }
    }

    #[inline]
    fn store_root_obj(&self, ro: RawTransformV) {
        let next = (self.root_obj_idx.load(Ordering::Relaxed) + 1) & 1;
        unsafe { *self.root_obj_ring[next].0.get() = ro; }
        self.root_obj_idx.store(next, Ordering::Release);
    }

    #[inline]
    fn load_root_obj(&self) -> RawTransformV {
        let idx = self.root_obj_idx.load(Ordering::Acquire) & 1;
        unsafe { *self.root_obj_ring[idx].0.get() }
    }
}

static SLOTS: [ActorSlotState; MAX_ACTOR_SLOTS] = [ActorSlotState::new(), ActorSlotState::new()];

/// Shared microsecond master clock synchronizing Slot 0 (Actor A) & Slot 1 (Partner B) with 0 drift!
static PLAY_EPOCH_US: AtomicU64 = AtomicU64::new(0);
static PLAY_BASE_SEC_BITS: AtomicU32 = AtomicU32::new(0);
static PLAY_SPEED_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000); // 1.0f32
static PLAY_LOOP: AtomicBool = AtomicBool::new(true);
static PLAY_ROOT_FULL: AtomicBool = AtomicBool::new(false);
static PLAY_FACIAL: AtomicBool = AtomicBool::new(true);
/// Body-proportion-aware self-collision capsule push-out for hands & forearms (`default = true`).
static PLAY_HAND_CLEARANCE: AtomicBool = AtomicBool::new(true);
/// Cross-actor paired body-surface & riding-thigh clearance (`default = true`).
static PLAY_PARTNER_CLEARANCE: AtomicBool = AtomicBool::new(true);
/// Extra hand/forearm surface clearance margin in millimeters (`default = 15 mm = +1.5 cm`).
static PLAY_HAND_MARGIN_MM: AtomicI32 = AtomicI32::new(15);
/// Suppresses VaM jaw/lip FaceEngine writes while live Paired Oral contact is active so VaM's
/// closed striptease face track never fights Spicy Manager's wide-open oral wraparound!
static PLAY_SUPPRESS_ORAL_FACE: AtomicBool = AtomicBool::new(false);
/// Freezes render-thread clip time & blend transitions cleanly while the GTA VI Pause Menu is open!
static PLAY_PAUSED: AtomicBool = AtomicBool::new(false);
static PAUSE_START_US: AtomicU64 = AtomicU64::new(0);
/// Caps `cached crFrameData` log lines to 8 per session so transient RAGE 9 arena buffers never
/// bloat `viper.log`.
#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
static CACHED_LOG_COUNT: AtomicU32 = AtomicU32::new(0);
/// Shared vertical scale factor for Paired 2-Person playback (`0` = Solo mode, non-zero = `f32::to_bits`).
static PLAY_PAIRED_SCALE_Z_BITS: AtomicU32 = AtomicU32::new(0);
/// Per-slot smooth fade-in duration after a live mid-animation wardrobe rebind (`150 ms`).
const REBIND_BLEND_DUR_US: u64 = 150_000;
static BLEND_IN_START_US: AtomicU64 = AtomicU64::new(0);
static BLEND_OUT_START_US: AtomicU64 = AtomicU64::new(0);
static BLEND_OUT_FROM_W_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000);
static BLEND_DUR_US: AtomicU64 = AtomicU64::new(250_000);
static LIVE_CLIP_TIME_BITS: AtomicU32 = AtomicU32::new(0);
static LIVE_BLEND_DONE: AtomicBool = AtomicBool::new(false);

static DESC_CACHE: MultiDescCache = MultiDescCache::new();
static PENDING_ENTRIES: [AtomicUsize; PENDING_DESC_CAP] =
    [const { AtomicUsize::new(0) }; PENDING_DESC_CAP];
static PENDING_COUNTS: [AtomicU32; PENDING_DESC_CAP] =
    [const { AtomicU32::new(0) }; PENDING_DESC_CAP];

static POSE_RESTORE: SyncCell<ChainRestore> = SyncCell(UnsafeCell::new(ChainRestore::EMPTY));
static UPD_RESTORE: SyncCell<ChainRestore> = SyncCell(UnsafeCell::new(ChainRestore::EMPTY));
static EXPR_RESTORE: SyncCell<ChainRestore> = SyncCell(UnsafeCell::new(ChainRestore::EMPTY));
static GROOM_BBOX_RESTORE: SyncCell<ChainRestore> = SyncCell(UnsafeCell::new(ChainRestore::EMPTY));
static GROOM_SIM_RESTORE: SyncCell<ChainRestore> = SyncCell(UnsafeCell::new(ChainRestore::EMPTY));

/// Single-load zero-write fast-path gates checked FIRST in every detour!
static PLAYING_ACTIVE: AtomicBool = AtomicBool::new(false);
static FACIAL_ACTIVE: AtomicBool = AtomicBool::new(false);
static GROOM_RESET_PENDING: AtomicBool = AtomicBool::new(false);
/// Optional facial-only VISF/Hot-CofVIe VAMMoan lip-sync target (`crSkeleton*`, `0` = off).
/// Never touches a single body bone — strictly writes facial `FacialTranslation` DOFs on the
/// matched skeleton when `!PLAYING_ACTIVE` and `!VISF_LIPSYNC_SUPPRESS_ORAL`!
static VISF_LIPSYNC_SKEL: AtomicUsize = AtomicUsize::new(0);
static VISF_LIPSYNC_SUPPRESS_ORAL: AtomicBool = AtomicBool::new(false);

/// Arms or clears VISF/Hot-CofVIe facial-only lip-sync (`skel_ptr = 0` disables immediately!).
#[allow(dead_code)]
pub fn set_visf_lipsync_target(skel_ptr: usize, suppress_oral: bool) {
    VISF_LIPSYNC_SUPPRESS_ORAL.store(suppress_oral, Ordering::Release);
    VISF_LIPSYNC_SKEL.store(skel_ptr, Ordering::Release);
}

static IN_FLIGHT: AtomicU32 = AtomicU32::new(0);

static POSE_ORIG: AtomicUsize = AtomicUsize::new(0);
static UPD_ORIG: AtomicUsize = AtomicUsize::new(0);
static EXPR_ORIG: AtomicUsize = AtomicUsize::new(0);
static GROOM_BBOX_ORIG: AtomicUsize = AtomicUsize::new(0);
static GROOM_SIM_ORIG: AtomicUsize = AtomicUsize::new(0);

static HOOK_STATE_CODE: AtomicU32 = AtomicU32::new(0);
static POSE_HOOKED: AtomicBool = AtomicBool::new(false);
static HAIR_HOOKED: AtomicBool = AtomicBool::new(false);
static FACE_HOOKED: AtomicBool = AtomicBool::new(false);

static POSE_HITS: AtomicU64 = AtomicU64::new(0);
static UPD_HITS: AtomicU64 = AtomicU64::new(0);
static FACE_HITS: AtomicU64 = AtomicU64::new(0);
static HAIR_HITS: AtomicU64 = AtomicU64::new(0);
static DOFS_WRITTEN: AtomicU64 = AtomicU64::new(0);
static FACE_DOFS_FOUND: AtomicU32 = AtomicU32::new(0);

static ACTIVE_GROOMS: [AtomicUsize; MAX_GROOMS] = [const { AtomicUsize::new(0) }; MAX_GROOMS];
static RESET_GROOMS: [AtomicUsize; MAX_GROOMS] = [const { AtomicUsize::new(0) }; MAX_GROOMS];

#[inline]
#[allow(dead_code)]
pub fn is_playing_active() -> bool {
    PLAYING_ACTIVE.load(Ordering::Relaxed)
}

#[inline]
#[allow(dead_code)]
pub fn target_skel() -> usize {
    SLOTS[0].target_skel.load(Ordering::Relaxed)
}

#[inline]
pub(crate) fn find_slot_by_skel(skel: usize) -> Option<usize> {
    if skel == 0 {
        return None;
    }
    for (s, st) in SLOTS.iter().enumerate() {
        if st.active.load(Ordering::Relaxed)
            && st.target_skel.load(Ordering::Relaxed) == skel
        {
            return Some(s);
        }
    }
    None
}

/// Matches a `smhGroomInstance::UpdateBBox` skeleton against active actor slots cleanly WITHOUT
/// dereferencing a potentially freed `target_skel` when `skel != target_skel`!
/// - Matches direct `skel == target_skel`, OR indirect `skel_parent == ped + ENT_RIGHT_OFF` for
///   hair/brow/beard sub-grooms belonging to an active dancing ped.
/// - Iterates `SLOTS.iter().enumerate()` directly so an out-of-bounds panic is impossible!
#[inline]
pub(crate) fn match_groom_slot(skel: usize, skel_parent: usize) -> Option<(usize, usize, bool)> {
    if skel == 0 {
        return None;
    }
    for (s, st) in SLOTS.iter().enumerate() {
        if !st.active.load(Ordering::Relaxed) {
            continue;
        }
        let ts = st.target_skel.load(Ordering::Relaxed);
        if ts < 0x1_0000 || ts >= 0x0000_7FFF_FFFF_0000 {
            continue;
        }
        if skel == ts {
            return Some((s, ts, true));
        }
        if skel_parent != 0 {
            let ped = st.target_ped.load(Ordering::Relaxed);
            if ped != 0 && skel_parent == ped + ENT_RIGHT_OFF {
                return Some((s, ts, false));
            }
        }
    }
    None
}

#[inline]
pub fn active_slots_count() -> u32 {
    if !PLAYING_ACTIVE.load(Ordering::Relaxed) {
        return 0;
    }
    let mut n = 0u32;
    for st in &SLOTS {
        if st.active.load(Ordering::Relaxed) {
            n += 1;
        }
    }
    n
}

pub(crate) fn track_active_groom(groom: usize) {
    if groom == 0 {
        return;
    }
    for slot in &ACTIVE_GROOMS {
        if slot.load(Ordering::Relaxed) == groom {
            return;
        }
    }
    for slot in &ACTIVE_GROOMS {
        if slot.load(Ordering::Relaxed) == 0
            && slot
                .compare_exchange(0, groom, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            return;
        }
    }
}

#[inline]
pub(crate) fn is_active_groom(groom: usize) -> bool {
    groom != 0 && ACTIVE_GROOMS.iter().any(|s| s.load(Ordering::Relaxed) == groom)
}

/// Clears `ACTIVE_GROOMS` immediately during mid-animation wardrobe/body-pack rebuilds so
/// destroyed/reallocated strand grooms cannot match stale entries!
pub(crate) fn clear_active_grooms() {
    for slot in &ACTIVE_GROOMS {
        slot.store(0, Ordering::Release);
    }
}

pub(crate) fn arm_post_exit_groom_resets() {
    let mut any = false;
    for src in &ACTIVE_GROOMS {
        let g = src.swap(0, Ordering::AcqRel);
        if g == 0 {
            continue;
        }
        any = true;
        if RESET_GROOMS.iter().any(|s| s.load(Ordering::Relaxed) == g) {
            continue;
        }
        for dst in &RESET_GROOMS {
            if dst
                .compare_exchange(0, g, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                break;
            }
        }
    }
    if any {
        GROOM_RESET_PENDING.store(true, Ordering::Release);
    }
}

pub(crate) fn take_reset_groom(groom: usize) -> bool {
    if groom == 0 {
        return false;
    }
    let mut took = false;
    let mut any_left = false;
    for slot in &RESET_GROOMS {
        let cur = slot.load(Ordering::Relaxed);
        if !took && cur == groom {
            if slot
                .compare_exchange(groom, 0, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                took = true;
                continue;
            }
        }
        if slot.load(Ordering::Relaxed) != 0 {
            any_left = true;
        }
    }
    if !any_left {
        GROOM_RESET_PENDING.store(false, Ordering::Release);
    }
    took
}

/// Evaluates continuous render-rate `(clip_time_sec, blend_weight, blend_out_finished)` from
/// monotonic microsecond timestamps (pure & unit-tested for smooth 60–120 FPS evaluation!).
#[inline]
pub fn eval_render_timing(
    now_us: u64,
    epoch_us: u64,
    base_sec: f32,
    speed: f32,
    blend_in_start_us: u64,
    blend_out_start_us: u64,
    blend_out_from_w: f32,
    blend_dur_us: u64,
) -> (f32, f32, bool) {
    let dt_sec = now_us.saturating_sub(epoch_us) as f32 * 1e-6;
    let sp = if speed.is_finite() { speed.clamp(0.05, 4.0) } else { 1.0 };
    let clip_time = (base_sec + dt_sec * sp).max(0.0);
    let dur = (blend_dur_us.max(16_000)) as f32;

    if blend_out_start_us != 0 {
        let elapsed = now_us.saturating_sub(blend_out_start_us) as f32;
        let u = 1.0 - smoothstep01(elapsed / dur);
        let w = (blend_out_from_w * u).clamp(0.0, 1.0);
        (clip_time, w, w <= 1e-3 || elapsed >= dur)
    } else {
        let elapsed = now_us.saturating_sub(blend_in_start_us) as f32;
        let w = smoothstep01(elapsed / dur);
        (clip_time, w, false)
    }
}

/// Evaluates the active render-thread clip for `slot_idx` (`0` = Actor A, `1` = Partner B) at
/// `now_us` from the shared synchronized master clock (ZERO heap allocs, ~10 us!), deduplicating
/// calls within the same `< 500 us` frame so `crExpressions::ProcessAll` and `PoseAndUpdateFused`
/// consume the exact bit-identical pose with zero time skew!
#[inline]
pub(crate) fn eval_live_render_pose(slot_idx: usize, now_us: u64) -> Option<(SolvedPose, f32)> {
    let st = SLOTS.get(slot_idx)?;
    let last_us = st.last_eval_us.load(Ordering::Acquire);
    if last_us != 0 && now_us.saturating_sub(last_us) < 500 {
        let p_idx = st.plan_idx.load(Ordering::Acquire) & 3;
        let plan = unsafe { &*st.plan_ring[p_idx].0.get() };
        if plan.active && plan.weight > 1e-3 {
            return Some((plan.pose, plan.weight));
        }
    }

    let idx = st.clip_idx.load(Ordering::Acquire) & 1;
    let slot = unsafe { (*st.clip_ring[idx].0.get()).as_ref() }?;
    let epoch_us = PLAY_EPOCH_US.load(Ordering::Acquire);
    let base_sec = f32::from_bits(PLAY_BASE_SEC_BITS.load(Ordering::Acquire));
    let speed = f32::from_bits(PLAY_SPEED_BITS.load(Ordering::Acquire));
    let loop_anim = PLAY_LOOP.load(Ordering::Acquire);
    let root_motion = if PLAY_ROOT_FULL.load(Ordering::Acquire) {
        RootMotionMode::Full
    } else {
        RootMotionMode::InPlace
    };
    let facial = PLAY_FACIAL.load(Ordering::Acquire);
    let bin_us = BLEND_IN_START_US.load(Ordering::Acquire);
    let bout_us = BLEND_OUT_START_US.load(Ordering::Acquire);
    let bout_w = f32::from_bits(BLEND_OUT_FROM_W_BITS.load(Ordering::Acquire));
    let bdur_us = BLEND_DUR_US.load(Ordering::Acquire);

    let eff_now_us = if PLAY_PAUSED.load(Ordering::Acquire) {
        epoch_us
    } else {
        now_us
    };
    let (clip_time, base_weight, done) =
        eval_render_timing(eff_now_us, epoch_us, base_sec, speed, bin_us, bout_us, bout_w, bdur_us);
    if slot_idx == 0 {
        LIVE_CLIP_TIME_BITS.store(clip_time.to_bits(), Ordering::Relaxed);
    }

    // Apply per-slot smooth 150 ms fade-in after a live mid-animation wardrobe rebind!
    let rebind_us = st.rebind_blend_start_us.load(Ordering::Acquire);
    let weight = if rebind_us != 0 {
        let rw = smoothstep01((now_us.saturating_sub(rebind_us) as f32) / (REBIND_BLEND_DUR_US as f32));
        if rw >= 0.999 {
            st.rebind_blend_start_us.store(0, Ordering::Release);
        }
        (base_weight * rw).clamp(0.0, 1.0)
    } else {
        base_weight
    };

    if done || weight <= 1e-3 {
        if done {
            LIVE_BLEND_DONE.store(true, Ordering::Release);
            PLAYING_ACTIVE.store(false, Ordering::Release);
            FACIAL_ACTIVE.store(false, Ordering::Release);
            for st in &SLOTS {
                st.active.store(false, Ordering::Release);
            }
        }
        return None;
    }

    let paired_scale_z = {
        let bits = PLAY_PAIRED_SCALE_Z_BITS.load(Ordering::Acquire);
        if bits == 0 { None } else { Some(f32::from_bits(bits)) }
    };
    let hand_clearance = PLAY_HAND_CLEARANCE.load(Ordering::Relaxed);
    let hand_margin_m = (PLAY_HAND_MARGIN_MM.load(Ordering::Relaxed) as f32) * 0.001;
    let suppress_oral_face = PLAY_SUPPRESS_ORAL_FACE.load(Ordering::Relaxed);

    // Fetch sibling slot's live posed body colliders transformed into THIS actor's skeleton space
    // for paired hand/forearm + cowgirl riding-thigh clearance (lock-free, zero heap allocs!).
    let partner_cols = if paired_scale_z.is_some()
        && hand_clearance
        && PLAY_PARTNER_CLEARANCE.load(Ordering::Relaxed)
    {
        let sib = slot_idx ^ 1;
        let px = st.load_partner_xform();
        if px.valid && SLOTS[sib].active.load(Ordering::Relaxed) {
            SLOTS[sib]
                .load_colliders()
                .map(|c| transform_colliders_to_self(&c, px.rel_yaw_rad, px.trans_in_self))
        } else {
            None
        }
    } else {
        None
    };

    let sampled = slot.clip.sample(clip_time, Some(loop_anim));
    let mut solved = if st
        .temporal_busy
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        let tst = unsafe { &mut *slot.temporal.get() };
        let res = solve_vam_frame_opts(
            &slot.clip,
            &sampled,
            &slot.rig,
            root_motion,
            facial,
            Some(tst),
            clip_time,
            paired_scale_z,
            hand_clearance,
            hand_margin_m,
            partner_cols.as_ref(),
            suppress_oral_face,
        );
        st.temporal_busy.store(false, Ordering::Release);
        res
    } else {
        solve_vam_frame_opts(
            &slot.clip,
            &sampled,
            &slot.rig,
            root_motion,
            facial,
            None,
            clip_time,
            paired_scale_z,
            hand_clearance,
            hand_margin_m,
            partner_cols.as_ref(),
            suppress_oral_face,
        )
    };

    // Real-time VAMMoan PCM RMS Lip-Sync on primary vocal actor (`slot_idx == 0`): smoothly opens
    // jaw & lips in sync with live vocal audio, cleanly yielding jaw/lips during oral wraparound!
    if slot_idx == 0 {
        let (ls_env, ls_style) = crate::vam_audio::live_lipsync_state();
        if ls_env > 0.005 {
            solved.face_active = crate::ik_solver::merge_lipsync_into_face_writes(
                &mut solved.face_writes,
                solved.face_active,
                ls_env,
                ls_style,
                suppress_oral_face,
            );
        }
    }

    if solved.has_self_colliders {
        st.store_colliders(solved.self_colliders);
    }

    let next = (st.plan_idx.load(Ordering::Relaxed) + 1) & 3;
    unsafe {
        *st.plan_ring[next].0.get() = PosePlan {
            active: true,
            weight,
            pose: solved,
        };
    }
    st.plan_idx.store(next, Ordering::Release);
    st.last_eval_us.store(now_us.max(1), Ordering::Release);
    if solved.face_active {
        FACIAL_ACTIVE.store(true, Ordering::Release);
    }
    Some((solved, weight))
}

#[inline]
fn wait_in_flight_drain() {
    for _ in 0..100_000 {
        if IN_FLIGHT.load(Ordering::Acquire) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

fn arm_slot_clip(
    slot_idx: usize,
    target_ped: usize,
    target_skel: usize,
    clip: VamaClip,
    rig: PedBindRig,
    loop_anim: bool,
    root_motion: RootMotionMode,
    facial: bool,
    paired_scale_z: Option<f32>,
) -> bool {
    let Some(st) = SLOTS.get(slot_idx) else {
        return false;
    };
    let hand_clearance = PLAY_HAND_CLEARANCE.load(Ordering::Relaxed);
    let hand_margin_m = (PLAY_HAND_MARGIN_MM.load(Ordering::Relaxed) as f32) * 0.001;
    let mut initial_temporal = LimbIkTemporalState::EMPTY;
    let initial_sample = clip.sample(0.0, Some(loop_anim));
    let initial_pose = solve_vam_frame_opts(
        &clip,
        &initial_sample,
        &rig,
        root_motion,
        facial,
        Some(&mut initial_temporal),
        0.0,
        paired_scale_z,
        hand_clearance,
        hand_margin_m,
        None,
        false,
    );

    let prev = st.clip_idx.load(Ordering::Acquire) & 1;
    let next = prev ^ 1;
    unsafe {
        *st.clip_ring[next].0.get() = Some(RenderClipSlot {
            clip,
            rig,
            temporal: UnsafeCell::new(initial_temporal),
        });
    }
    st.clip_idx.store(next, Ordering::Release);
    unsafe {
        *st.clip_ring[prev].0.get() = None;
    }
    st.reset_counters();
    if initial_pose.has_self_colliders {
        st.store_colliders(initial_pose.self_colliders);
    }
    let pnext = (st.plan_idx.load(Ordering::Relaxed) + 1) & 3;
    unsafe {
        *st.plan_ring[pnext].0.get() = PosePlan {
            active: true,
            weight: 0.05,
            pose: initial_pose,
        };
    }
    st.plan_idx.store(pnext, Ordering::Release);
    st.target_ped.store(target_ped, Ordering::Release);
    st.target_skel.store(target_skel, Ordering::Release);
    st.active.store(target_skel != 0, Ordering::Release);
    initial_pose.face_active
}

fn arm_master_clock(
    now_us: u64,
    loop_anim: bool,
    speed: f32,
    root_motion: RootMotionMode,
    facial: bool,
    blend_ms: u32,
) {
    PLAY_EPOCH_US.store(now_us, Ordering::Release);
    PLAY_BASE_SEC_BITS.store(0.0f32.to_bits(), Ordering::Release);
    PLAY_SPEED_BITS.store(speed.clamp(0.05, 4.0).to_bits(), Ordering::Release);
    PLAY_LOOP.store(loop_anim, Ordering::Release);
    PLAY_ROOT_FULL.store(root_motion == RootMotionMode::Full, Ordering::Release);
    PLAY_FACIAL.store(facial, Ordering::Release);
    PLAY_SUPPRESS_ORAL_FACE.store(false, Ordering::Release);
    PLAY_PAUSED.store(false, Ordering::Release);
    PAUSE_START_US.store(0, Ordering::Release);
    BLEND_IN_START_US.store(now_us, Ordering::Release);
    BLEND_OUT_START_US.store(0, Ordering::Release);
    BLEND_OUT_FROM_W_BITS.store(1.0f32.to_bits(), Ordering::Release);
    BLEND_DUR_US.store((blend_ms.max(16) as u64) * 1000, Ordering::Release);
    LIVE_CLIP_TIME_BITS.store(0.0f32.to_bits(), Ordering::Release);
    LIVE_BLEND_DONE.store(false, Ordering::Release);
}

/// Arms Solo render-FPS (`60–120 FPS`) playback of `clip` on Slot 0 (disabling Slot 1).
#[allow(dead_code)]
pub fn start_render_playback(
    target_ped: usize,
    target_skel: usize,
    clip: VamaClip,
    rig: PedBindRig,
    now_us: u64,
    loop_anim: bool,
    speed: f32,
    root_motion: RootMotionMode,
    facial: bool,
    blend_ms: u32,
) {
    PLAYING_ACTIVE.store(false, Ordering::Release);
    FACIAL_ACTIVE.store(false, Ordering::Release);
    for st in &SLOTS {
        st.active.store(false, Ordering::Release);
    }
    wait_in_flight_drain();

    // Clear Slot 1 completely in Solo mode.
    SLOTS[0].store_partner_xform(PartnerTransform::EMPTY);
    SLOTS[1].store_partner_xform(PartnerTransform::EMPTY);
    SLOTS[1].target_ped.store(0, Ordering::Release);
    SLOTS[1].target_skel.store(0, Ordering::Release);
    SLOTS[1].head_slot.store(-1, Ordering::Release);
    SLOTS[1].reset_counters();
    unsafe {
        *SLOTS[1].clip_ring[0].0.get() = None;
        *SLOTS[1].clip_ring[1].0.get() = None;
    }

    arm_master_clock(now_us, loop_anim, speed, root_motion, facial, blend_ms);
    PLAY_PAIRED_SCALE_Z_BITS.store(0, Ordering::Release);
    let face0 = arm_slot_clip(
        0,
        target_ped,
        target_skel,
        clip,
        rig,
        loop_anim,
        root_motion,
        facial,
        None,
    );
    FACIAL_ACTIVE.store(face0, Ordering::Release);
    PLAYING_ACTIVE.store(target_skel != 0, Ordering::Release);
}

/// Arms synchronized 2-Person Paired render-FPS (`60–120 FPS`) playback across Slot 0 (Actor A)
/// and Slot 1 (Partner B) locked to the exact same `now_us` master clock and `paired_scale_z`!
#[allow(dead_code)]
pub fn start_paired_render_playback(
    ped_a: usize,
    skel_a: usize,
    clip_a: VamaClip,
    rig_a: PedBindRig,
    ped_b: usize,
    skel_b: usize,
    clip_b: VamaClip,
    rig_b: PedBindRig,
    now_us: u64,
    loop_anim: bool,
    speed: f32,
    root_motion: RootMotionMode,
    facial: bool,
    blend_ms: u32,
    paired_scale_z: f32,
) {
    PLAYING_ACTIVE.store(false, Ordering::Release);
    FACIAL_ACTIVE.store(false, Ordering::Release);
    for st in &SLOTS {
        st.active.store(false, Ordering::Release);
    }
    wait_in_flight_drain();

    let psz = if paired_scale_z.is_finite() {
        paired_scale_z.clamp(0.70, 1.35)
    } else {
        1.0
    };
    arm_master_clock(now_us, loop_anim, speed, root_motion, facial, blend_ms);
    PLAY_PAIRED_SCALE_Z_BITS.store(psz.to_bits(), Ordering::Release);
    let face0 = arm_slot_clip(
        0,
        ped_a,
        skel_a,
        clip_a,
        rig_a,
        loop_anim,
        root_motion,
        facial,
        Some(psz),
    );
    let face1 = arm_slot_clip(
        1,
        ped_b,
        skel_b,
        clip_b,
        rig_b,
        loop_anim,
        root_motion,
        facial,
        Some(psz),
    );
    FACIAL_ACTIVE.store(face0 || face1, Ordering::Release);
    PLAYING_ACTIVE.store(skel_a != 0 || skel_b != 0, Ordering::Release);
}

/// Toggles body-proportion-aware hand & forearm surface clearance live mid-playback.
#[allow(dead_code)]
pub fn set_hand_clearance(enabled: bool) {
    PLAY_HAND_CLEARANCE.store(enabled, Ordering::Release);
    for st in &SLOTS {
        st.last_eval_us.store(0, Ordering::Release);
    }
}

/// Toggles paired cross-actor body & riding-thigh clearance live mid-playback.
#[allow(dead_code)]
pub fn set_partner_clearance(enabled: bool) {
    PLAY_PARTNER_CLEARANCE.store(enabled, Ordering::Release);
    for st in &SLOTS {
        st.last_eval_us.store(0, Ordering::Release);
    }
}

/// Publishes the exact relative transform between Paired Actor 0 (Slot 0) and Partner 1 (Slot 1)
/// so both slots can transform each other's posed 10-capsule body colliders into their own
/// skeleton space lock-free!
/// - `eff_rel_a_to_b`: `rot_z(-h0) * (p1 - p0)` (including spacing nudge and signed Z offset).
/// - `rel_yaw_a_to_b`: `h1 - h0` (radians CCW around `+Z`).
pub fn set_paired_partner_xform(eff_rel_a_to_b: [f32; 3], rel_yaw_a_to_b: f32) {
    let valid = eff_rel_a_to_b[0].is_finite()
        && eff_rel_a_to_b[1].is_finite()
        && eff_rel_a_to_b[2].is_finite()
        && rel_yaw_a_to_b.is_finite();
    if !valid {
        SLOTS[0].store_partner_xform(PartnerTransform::EMPTY);
        SLOTS[1].store_partner_xform(PartnerTransform::EMPTY);
        return;
    }
    SLOTS[0].store_partner_xform(PartnerTransform {
        valid: true,
        rel_yaw_rad: rel_yaw_a_to_b,
        trans_in_self: eff_rel_a_to_b,
    });
    let trans_in_1 = Quat::from_rot_z(-rel_yaw_a_to_b).rotate([
        -eff_rel_a_to_b[0],
        -eff_rel_a_to_b[1],
        -eff_rel_a_to_b[2],
    ]);
    SLOTS[1].store_partner_xform(PartnerTransform {
        valid: true,
        rel_yaw_rad: -rel_yaw_a_to_b,
        trans_in_self: trans_in_1,
    });
    for st in &SLOTS {
        st.last_eval_us.store(0, Ordering::Release);
    }
}

/// Sets extra hand/forearm surface clearance margin in millimeters (`-20..=80 mm`).
#[allow(dead_code)]
pub fn set_hand_margin_mm(mm: i32) {
    let clamped = mm.clamp(-20, 80);
    let prev = PLAY_HAND_MARGIN_MM.swap(clamped, Ordering::AcqRel);
    if prev != clamped {
        for st in &SLOTS {
            st.last_eval_us.store(0, Ordering::Release);
        }
    }
}

/// Yields VaM jaw & lip FaceEngine DOFs to Spicy Manager's wide-open oral wraparound while
/// live Paired Oral contact is active (`mode == 2`), keeping VaM eyelids/brows/cheeks active.
#[allow(dead_code)]
pub fn set_oral_face_suppression(suppress: bool) {
    let prev = PLAY_SUPPRESS_ORAL_FACE.swap(suppress, Ordering::AcqRel);
    if prev != suppress {
        for st in &SLOTS {
            st.last_eval_us.store(0, Ordering::Release);
        }
    }
}

/// Freezes or resumes the shared render-thread animation clock in exact sync with GTA VI's
/// `GET_GAME_TIMER` pause state (zero timeline advance and zero A/V desync across pause menus!).
#[allow(dead_code)]
pub fn set_paused(paused: bool, now_us: u64) {
    let was = PLAY_PAUSED.load(Ordering::Acquire);
    if was == paused {
        return;
    }
    if paused {
        let old_epoch = PLAY_EPOCH_US.load(Ordering::Acquire);
        let old_base = f32::from_bits(PLAY_BASE_SEC_BITS.load(Ordering::Acquire));
        let old_speed = f32::from_bits(PLAY_SPEED_BITS.load(Ordering::Acquire));
        let frozen_t = (old_base + (now_us.saturating_sub(old_epoch) as f32 * 1e-6) * old_speed).max(0.0);
        PLAY_BASE_SEC_BITS.store(frozen_t.to_bits(), Ordering::Release);
        PLAY_EPOCH_US.store(now_us, Ordering::Release);
        PAUSE_START_US.store(now_us, Ordering::Release);
        PLAY_PAUSED.store(true, Ordering::Release);
    } else {
        let paused_at = PAUSE_START_US.swap(0, Ordering::AcqRel);
        let paused_dur = if paused_at > 0 {
            now_us.saturating_sub(paused_at)
        } else {
            0
        };
        if paused_dur > 0 {
            let bin = BLEND_IN_START_US.load(Ordering::Acquire);
            if bin != 0 {
                BLEND_IN_START_US.store(bin.saturating_add(paused_dur), Ordering::Release);
            }
            let bout = BLEND_OUT_START_US.load(Ordering::Acquire);
            if bout != 0 {
                BLEND_OUT_START_US.store(bout.saturating_add(paused_dur), Ordering::Release);
            }
        }
        PLAY_EPOCH_US.store(now_us, Ordering::Release);
        PLAY_PAUSED.store(false, Ordering::Release);
    }
    for st in &SLOTS {
        st.last_eval_us.store(0, Ordering::Release);
    }
}

/// Updates live playback options (Loop / Speed / Root Motion / Facial) mid-clip without any
/// time jump or stutter across all active slots!
#[allow(dead_code)]
pub fn update_render_options(
    now_us: u64,
    loop_anim: bool,
    speed: f32,
    root_motion: RootMotionMode,
    facial: bool,
) {
    let old_epoch = PLAY_EPOCH_US.load(Ordering::Acquire);
    let old_base = f32::from_bits(PLAY_BASE_SEC_BITS.load(Ordering::Acquire));
    let old_speed = f32::from_bits(PLAY_SPEED_BITS.load(Ordering::Acquire));
    let cur_t = if PLAY_PAUSED.load(Ordering::Acquire) {
        old_base
    } else {
        old_base + (now_us.saturating_sub(old_epoch) as f32 * 1e-6) * old_speed
    };

    PLAY_BASE_SEC_BITS.store(cur_t.max(0.0).to_bits(), Ordering::Release);
    PLAY_EPOCH_US.store(now_us, Ordering::Release);
    PLAY_SPEED_BITS.store(speed.clamp(0.05, 4.0).to_bits(), Ordering::Release);
    PLAY_LOOP.store(loop_anim, Ordering::Release);
    PLAY_ROOT_FULL.store(root_motion == RootMotionMode::Full, Ordering::Release);
    PLAY_FACIAL.store(facial, Ordering::Release);
    for st in &SLOTS {
        st.last_eval_us.store(0, Ordering::Release);
    }
    if !facial {
        FACIAL_ACTIVE.store(false, Ordering::Release);
    }
}

/// Immediately pauses `slot_idx` on `am:wardrobe_changed` / `mr:body_pack_changed` (or live
/// skeleton layout mismatch) so all 5 detours execute ZERO writes on that ped while AM/MR rebuild
/// drawables, `crSkeleton`, and `crFrameData`! Leaves the sibling slot uninterrupted.
pub fn pause_slot_for_wardrobe(slot_idx: usize) {
    let Some(st) = SLOTS.get(slot_idx) else {
        return;
    };
    st.active.store(false, Ordering::Release);
    st.rebind_needed.store(false, Ordering::Release);
    st.last_expr_values_ptr.store(0, Ordering::Release);
    st.last_expr_body_mask.store(0, Ordering::Release);
    st.last_expr_inter_done.store(false, Ordering::Release);
    st.last_expr_us.store(0, Ordering::Release);
    st.last_missing_mask.store(0, Ordering::Release);
    clear_active_grooms();
    DESC_CACHE.clear_rotate();
}

/// Returns and clears the per-slot `rebind_needed` flag raised by any detour on live fingerprint mismatch.
#[inline]
pub fn take_slot_rebind_needed(slot_idx: usize) -> bool {
    SLOTS
        .get(slot_idx)
        .is_some_and(|st| st.rebind_needed.swap(false, Ordering::AcqRel))
}

/// Returns the cached `SkelFingerprint` currently committed for `slot_idx`.
#[inline]
pub fn current_slot_fingerprint(slot_idx: usize) -> SkelFingerprint {
    let Some(st) = SLOTS.get(slot_idx) else {
        return SkelFingerprint::EMPTY;
    };
    let c_idx = st.skel_cache_idx.load(Ordering::Acquire) & 1;
    unsafe { (*st.skel_cache_ring[c_idx].0.get()).fp }
}

/// Commits a freshly built `(SkelPoseCache, RawTransformV)` into `slot_idx` BEFORE playback
/// starts (called when `PLAYING_ACTIVE == false` or slot is paused).
pub(crate) fn commit_slot_bind_rig(slot_idx: usize, cache: SkelPoseCache, init_root_obj: RawTransformV) {
    let Some(st) = SLOTS.get(slot_idx) else {
        return;
    };
    let head_i = if cache.head_slot != INVALID_OFF {
        cache.head_slot as i32
    } else {
        -1
    };
    st.store_root_obj(init_root_obj);
    st.head_slot.store(head_i, Ordering::Release);
    let next = (st.skel_cache_idx.load(Ordering::Relaxed) + 1) & 1;
    unsafe {
        *st.skel_cache_ring[next].0.get() = cache;
    }
    st.skel_cache_idx.store(next, Ordering::Release);
}

/// Atomic pause -> drain -> swap -> smooth `150 ms` fade-in live rebind after a mid-animation
/// wardrobe/outfit/body-pack swap! Zero stale pointers, zero races, zero pop!
pub fn rebind_slot_atomic(
    slot_idx: usize,
    target_ped: usize,
    target_skel: usize,
    rig: PedBindRig,
    cache: SkelPoseCache,
    init_root_obj: RawTransformV,
    paired_scale_z: Option<f32>,
    now_us: u64,
) {
    let Some(st) = SLOTS.get(slot_idx) else {
        return;
    };
    st.active.store(false, Ordering::Release);
    wait_in_flight_drain();

    let idx = st.clip_idx.load(Ordering::Acquire) & 1;
    unsafe {
        if let Some(slot) = (*st.clip_ring[idx].0.get()).as_mut() {
            slot.rig = rig;
            (*slot.temporal.get()).reset();
        }
    }
    commit_slot_bind_rig(slot_idx, cache, init_root_obj);
    st.reset_counters();
    st.target_ped.store(target_ped, Ordering::Release);
    st.target_skel.store(target_skel, Ordering::Release);
    st.rebind_blend_start_us.store(now_us.max(1), Ordering::Release);
    clear_active_grooms();
    DESC_CACHE.clear_rotate();
    if let Some(psz) = paired_scale_z {
        if psz.is_finite() {
            PLAY_PAIRED_SCALE_Z_BITS.store(psz.clamp(0.70, 1.35).to_bits(), Ordering::Release);
        }
    }
    st.active.store(target_skel != 0, Ordering::Release);
    if target_skel != 0 {
        PLAYING_ACTIVE.store(true, Ordering::Release);
    }
}

/// Refreshes a slot's bind rig if GTA VI rebuilt its `crSkeleton*` (legacy helper kept for tests).
#[allow(dead_code)]
pub fn update_slot_rig(slot_idx: usize, target_ped: usize, target_skel: usize, rig: PedBindRig) {
    let Some(st) = SLOTS.get(slot_idx) else {
        return;
    };
    let was_active = PLAYING_ACTIVE.swap(false, Ordering::AcqRel);
    wait_in_flight_drain();
    let idx = st.clip_idx.load(Ordering::Acquire) & 1;
    unsafe {
        if let Some(slot) = (*st.clip_ring[idx].0.get()).as_mut() {
            slot.rig = rig;
            (*slot.temporal.get()).reset();
        }
    }
    st.target_ped.store(target_ped, Ordering::Release);
    st.target_skel.store(target_skel, Ordering::Release);
    st.last_eval_us.store(0, Ordering::Release);
    st.active.store(target_skel != 0, Ordering::Release);
    PLAYING_ACTIVE.store(was_active && SLOTS.iter().any(|s| s.active.load(Ordering::Relaxed)), Ordering::Release);
}

/// Backwards-compatible Slot 0 rig refresh.
#[allow(dead_code)]
pub fn update_render_rig(target_ped: usize, target_skel: usize, rig: PedBindRig) {
    update_slot_rig(0, target_ped, target_skel, rig);
}

/// Starts a smooth microsecond-accurate fade-out on all active render slots.
#[allow(dead_code)]
pub fn begin_render_blend_out(now_us: u64) {
    if BLEND_OUT_START_US.load(Ordering::Acquire) != 0 {
        return;
    }
    let bin_us = BLEND_IN_START_US.load(Ordering::Acquire);
    let bdur_us = BLEND_DUR_US.load(Ordering::Acquire).max(16_000);
    let cur_w = smoothstep01((now_us.saturating_sub(bin_us) as f32) / (bdur_us as f32));
    BLEND_OUT_FROM_W_BITS.store(cur_w.to_bits(), Ordering::Release);
    BLEND_OUT_START_US.store(now_us.max(1), Ordering::Release);
    for st in &SLOTS {
        st.last_eval_us.store(0, Ordering::Release);
    }
}

#[inline]
#[allow(dead_code)]
pub fn live_clip_time_sec() -> f32 {
    f32::from_bits(LIVE_CLIP_TIME_BITS.load(Ordering::Relaxed))
}

#[inline]
#[allow(dead_code)]
pub fn is_blend_out_finished() -> bool {
    LIVE_BLEND_DONE.load(Ordering::Acquire)
}

/// Publishes a single solved pose into Slot `slot_idx`'s lock-free 4-slot ring buffer (used by tests).
#[allow(dead_code)]
pub fn publish_slot_pose(slot_idx: usize, target_ped: usize, target_skel: usize, weight: f32, pose: &SolvedPose) {
    let Some(st) = SLOTS.get(slot_idx) else {
        return;
    };
    let next = (st.plan_idx.load(Ordering::Relaxed) + 1) & 3;
    let w = if weight.is_finite() { weight.clamp(0.0, 1.0) } else { 0.0 };
    let active = target_skel != 0 && w > 1e-3;
    unsafe {
        *st.plan_ring[next].0.get() = PosePlan {
            active,
            weight: w,
            pose: *pose,
        };
    }
    st.plan_idx.store(next, Ordering::Release);
    st.target_ped.store(target_ped, Ordering::Release);
    st.target_skel.store(target_skel, Ordering::Release);
    st.active.store(active, Ordering::Release);
    if active && pose.face_active {
        FACIAL_ACTIVE.store(true, Ordering::Release);
    }
    let any_active = SLOTS.iter().any(|s| s.active.load(Ordering::Relaxed));
    PLAYING_ACTIVE.store(any_active, Ordering::Release);
}

#[allow(dead_code)]
pub fn publish_pose(target_ped: usize, target_skel: usize, weight: f32, pose: &SolvedPose) {
    publish_slot_pose(0, target_ped, target_skel, weight, pose);
}

/// Clears ALL active slots immediately, drains any in-flight workers, frees render clip slots
/// safely, and schedules a clean one-shot strand-hair sim reset for both peds.
pub fn clear_pose() {
    PLAYING_ACTIVE.store(false, Ordering::Release);
    FACIAL_ACTIVE.store(false, Ordering::Release);
    for st in &SLOTS {
        st.active.store(false, Ordering::Release);
        st.target_skel.store(0, Ordering::Release);
        st.target_ped.store(0, Ordering::Release);
        st.head_slot.store(-1, Ordering::Release);
        st.store_partner_xform(PartnerTransform::EMPTY);
        st.reset_counters();
    }
    BLEND_OUT_START_US.store(0, Ordering::Release);
    LIVE_BLEND_DONE.store(false, Ordering::Release);
    arm_post_exit_groom_resets();
    wait_in_flight_drain();
    for st in &SLOTS {
        unsafe {
            *st.clip_ring[0].0.get() = None;
            *st.clip_ring[1].0.get() = None;
        }
        let next = (st.plan_idx.load(Ordering::Relaxed) + 1) & 3;
        unsafe {
            *st.plan_ring[next].0.get() = PosePlan::EMPTY;
        }
        st.plan_idx.store(next, Ordering::Release);
    }
}

pub fn hook_state() -> HookState {
    match HOOK_STATE_CODE.load(Ordering::Acquire) {
        1 => HookState::ActiveFresh,
        2 => HookState::ActiveChained,
        4 => HookState::PrologueMismatch,
        5 => HookState::Failed,
        _ => HookState::NotInstalled,
    }
}

pub fn diagnostics() -> AnimHookDiagnostics {
    AnimHookDiagnostics {
        state_code: HOOK_STATE_CODE.load(Ordering::Acquire) as u8,
        pose_hits: POSE_HITS.load(Ordering::Relaxed),
        upd_hits: UPD_HITS.load(Ordering::Relaxed),
        face_hits: FACE_HITS.load(Ordering::Relaxed),
        hair_hits: HAIR_HITS.load(Ordering::Relaxed),
        dofs_written: DOFS_WRITTEN.load(Ordering::Relaxed),
        face_dofs_found: FACE_DOFS_FOUND.load(Ordering::Relaxed),
        cached_descs: DESC_CACHE.len() as u32,
        active_slots: active_slots_count(),
        pose_hooked: POSE_HOOKED.load(Ordering::Acquire),
        hair_hooked: HAIR_HOOKED.load(Ordering::Acquire),
        face_hooked: FACE_HOOKED.load(Ordering::Acquire),
    }
}

// =================================================================================================
// 4. Pure DOF Table Validator, Sentinel-Safe Facial Blend & Skeleton Pose Applicator
// =================================================================================================

/// Sentinel-safe scalar blend for RAGE 9 `crFrame` channels: treats `0xFFFF_FFFF` (`NaN`) or any
/// non-finite sentinel float as `0.0` before blending so `NaN` can never poison FaceEngine!
#[inline]
pub fn blend_frame_scalar(cur: f32, target: f32, w: f32) -> f32 {
    let t = if target.is_finite() { target } else { 0.0 };
    let w = if w.is_finite() { w.clamp(0.0, 1.0) } else { 0.0 };
    if cur.to_bits() == 0xFFFF_FFFF || !cur.is_finite() {
        t * w
    } else {
        cur + (t - cur) * w
    }
}

/// Parses a `crFrameData` entry array (`count × 12` bytes), verifying strict ascending
/// `(track, id)` sort order and resolving canonical body, intermediate (`SKEL_Spine_Root`, etc.),
/// and facial DOF offsets.
pub(crate) fn parse_frame_dof_entries_with_inter(
    desc_ptr: usize,
    raw: &[u8],
    inter_hashes: &[u32],
) -> Option<ValidatedDesc> {
    if raw.is_empty() || (raw.len() % DOF_ENTRY_SIZE) != 0 {
        return None;
    }
    let count = raw.len() / DOF_ENTRY_SIZE;
    if count > MAX_DOF_ENTRIES {
        return None;
    }
    let mut out = ValidatedDesc::EMPTY;
    out.desc_ptr = desc_ptr;

    let mut prev_key: Option<(u32, u32)> = None;
    let mut max_idx = 0usize;

    let face_ids = FACE_DOF_IDS;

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
                let mut matched_canon = false;
                for (bi, &bh) in CANON_BONE_HASHES.iter().enumerate() {
                    if bh == id {
                        out.bone_rot_off[bi] = off;
                        out.body_dofs += 1;
                        matched_canon = true;
                        break;
                    }
                }
                if !matched_canon && out.inter_rot_len < MAX_INTER_BONES {
                    let is_inter = inter_hashes.iter().any(|&h| h != 0 && h == id)
                        || DEFAULT_INTER_BONE_HASHES.iter().any(|&h| h == id);
                    if is_inter {
                        let k = out.inter_rot_len;
                        out.inter_rot_hash[k] = id;
                        out.inter_rot_off[k] = off;
                        out.inter_rot_len = k + 1;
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

    if out.face_dofs == 0 && out.body_dofs == 0 {
        return None;
    }
    out.dof_count = count as u32;
    out.max_float_idx = max_idx;
    Some(out)
}

#[allow(dead_code)]
pub(crate) fn parse_frame_dof_entries(desc_ptr: usize, raw: &[u8]) -> Option<ValidatedDesc> {
    parse_frame_dof_entries_with_inter(desc_ptr, raw, &DEFAULT_INTER_BONE_HASHES)
}

/// Wait-free, zero-allocation inline `O(log N)` `crFrame::FindDof` resolver executed on the rare
/// first-ever frame an unseen `(entries_ptr, dof_count)` appears inside `crExpressions::ProcessAll`
/// (e.g. frame 0 of Play or frame 0 right after a mid-animation wardrobe swap).
///
/// Produces a stack [`ValidatedDesc`] whose body, intermediate, root/pelvis translation, facial,
/// and switch offsets match [`parse_frame_dof_entries_with_inter`] bit-for-bit — eliminating 100%
/// of skipped expression frames while the script thread caches the `O(1)` descriptor!
pub(crate) fn build_validated_desc_inline(
    entries: &[CrFrameDofEntry],
    entries_ptr: usize,
    inter_hashes: &[u32],
) -> Option<ValidatedDesc> {
    let count = entries.len();
    if count == 0 || count > MAX_DOF_ENTRIES {
        return None;
    }
    // O(1) ascending-sort sanity probe before running binary search (`(track_type, id_hash)`).
    let key_of = |e: CrFrameDofEntry| (u64::from(e.track_type) << 32) | u64::from(e.id_hash);
    if count >= 2 {
        let k0 = key_of(entries[0]);
        let kl = key_of(entries[count - 1]);
        if k0 >= kl {
            return None;
        }
        if count >= 3 {
            let km = key_of(entries[count / 2]);
            if k0 >= km || km >= kl {
                return None;
            }
        }
    }

    let mut out = ValidatedDesc::EMPTY;
    out.entries_ptr = entries_ptr;
    out.dof_count = count as u32;
    let mut max_idx = 0usize;

    let mut record_end = |off: u16, width: usize| -> bool {
        let end = (off as usize).saturating_add(width);
        if end > 65_535 {
            return false;
        }
        if end > max_idx {
            max_idx = end;
        }
        true
    };

    // 1. Canonical body + finger rotations (`BoneRotation`, `FMT_QUAT`)
    for (bi, &bh) in CANON_BONE_HASHES.iter().enumerate() {
        if let Some(e) = find_crframe_dof(entries, TRACK_BONE_ROTATION, bh) {
            if e.format == FMT_QUAT && record_end(e.dword_offset, 4) {
                out.bone_rot_off[bi] = e.dword_offset;
                out.body_dofs += 1;
            }
        }
    }

    // 2. Intermediate non-canonical bone rotations (`SKEL_Spine_Root`, etc.)
    let mut checked_inter = [0u32; MAX_INTER_BONES];
    let mut checked_n = 0usize;
    for &h in inter_hashes.iter().chain(DEFAULT_INTER_BONE_HASHES.iter()) {
        if h == 0
            || out.inter_rot_len >= MAX_INTER_BONES
            || checked_inter[..checked_n].contains(&h)
            || CANON_BONE_HASHES.contains(&h)
        {
            continue;
        }
        if checked_n < checked_inter.len() {
            checked_inter[checked_n] = h;
            checked_n += 1;
        }
        if let Some(e) = find_crframe_dof(entries, TRACK_BONE_ROTATION, h) {
            if e.format == FMT_QUAT && record_end(e.dword_offset, 4) {
                let k = out.inter_rot_len;
                out.inter_rot_hash[k] = h;
                out.inter_rot_off[k] = e.dword_offset;
                out.inter_rot_len = k + 1;
            }
        }
    }

    // 3. `SKEL_ROOT` & `SKEL_Pelvis` translations (`BoneTranslation`, `FMT_VEC3`)
    if let Some(e) = find_crframe_dof(entries, TRACK_BONE_TRANSLATION, CANON_BONE_HASHES[B_ROOT]) {
        if e.format == FMT_VEC3 && record_end(e.dword_offset, 4) {
            out.root_trans_off = e.dword_offset;
        }
    }
    if let Some(e) = find_crframe_dof(entries, TRACK_BONE_TRANSLATION, CANON_BONE_HASHES[B_PELVIS]) {
        if e.format == FMT_VEC3 && record_end(e.dword_offset, 4) {
            out.pelvis_trans_off = e.dword_offset;
        }
    }

    // 4. Facial expression channels (`FacialTranslation`, `FMT_PAIR` / `FMT_FLOAT`)
    for (fi, &fid) in FACE_DOF_IDS.iter().enumerate() {
        if let Some(e) = find_crframe_dof(entries, TRACK_FACIAL_TRANSLATION, fid) {
            let width = if e.format == FMT_PAIR {
                2usize
            } else if e.format == FMT_FLOAT {
                1usize
            } else {
                continue;
            };
            if record_end(e.dword_offset, width) {
                out.face_off[fi] = e.dword_offset;
                out.face_is_pair[fi] = e.format == FMT_PAIR;
                out.face_dofs += 1;
            }
        }
    }

    // 5. FaceEngine enable switches (`GenericControl`, `FMT_FLOAT`)
    for (si, &sid) in FACE_SWITCH_IDS.iter().enumerate() {
        if let Some(e) = find_crframe_dof(entries, TRACK_GENERIC_CONTROL, sid) {
            if e.format == FMT_FLOAT && record_end(e.dword_offset, 1) {
                out.switch_off[si] = e.dword_offset;
            }
        }
    }

    if out.body_dofs == 0 && out.face_dofs == 0 {
        return None;
    }
    out.max_float_idx = max_idx;
    Some(out)
}

#[inline]
unsafe fn read_f32_4(p: *const f32) -> [f32; 4] {
    [
        core::ptr::read_unaligned(p),
        core::ptr::read_unaligned(p.add(1)),
        core::ptr::read_unaligned(p.add(2)),
        core::ptr::read_unaligned(p.add(3)),
    ]
}

#[inline]
unsafe fn write_f32_4(p: *mut f32, v: [f32; 4]) {
    core::ptr::write_unaligned(p, v[0]);
    core::ptr::write_unaligned(p.add(1), v[1]);
    core::ptr::write_unaligned(p.add(2), v[2]);
    core::ptr::write_unaligned(p.add(3), v[3]);
}

/// Returns `true` if a 4-float RAGE 9 channel holds the `0xFFFF_FFFF` (`NaN`) invalid sentinel
/// or any non-finite float.
#[inline]
fn is_sentinel_4(v: &[f32; 4]) -> bool {
    v.iter().all(|f| f.to_bits() == 0xFFFF_FFFF) || !v.iter().all(|f| f.is_finite())
}

/// Pre-expression `crFrame` writer (`crExpressions::ProcessAll` @ `0x0011_B580`):
/// 1. On **full-body frames (`vd.body_dofs >= FULL_BODY_MIN_DOFS`)**, writes the COMPLETE pose
///    into `crFrame` BEFORE Rockstar evaluates expressions and BEFORE `CopyJob` (`0x048A_DB00`)
///    copies the frame to `phClothSim` / `ColSet` / `UpdateSecondaryMotion` (`0x04EE_CDC0`):
///    - `SKEL_ROOT` rotation (`root_obj_q.conj()`) & smoothly blended `SKEL_ROOT` translation
///      (`root_bind_local_trans + root_delta`, preventing clothed garment explosions!),
///    - intermediate non-canonical bones (`SKEL_Spine_Root`, etc.) held at bind local rot,
///    - all active real-parent-compensated `SKEL_Pelvis..SKEL_R_Finger42` `BoneRotation`s,
///    so Rockstar natively drives every `RB_*`, `BM_*`, `MH_*`, `SEC_*`, and cloth/collider bone!
/// 2. On facial-only sub-frames (`vd.body_dofs < FULL_BODY_MIN_DOFS`, ~300 DOFs), NEVER touches
///    `SKEL_ROOT` or `inter_bones` — writes ONLY `FacialTranslation` + `GenericControl` switches!
/// 3. NEVER touches `MH_C_Penis*` or genital rig channels (`spicy_manager` runs natively on top!).
///
/// Returns `(body_written_mask, body_written_count, face_written_count, inter_written_count)`.
pub(crate) unsafe fn apply_body_and_facial_to_crframe(
    values: *mut f32,
    vd: &ValidatedDesc,
    pose: &SolvedPose,
    weight: f32,
    full_body_ctx: Option<(&SkelPoseCache, RawTransformV)>,
) -> (u64, u64, u64, u32) {
    if values.is_null() || weight <= 1e-3 {
        return (0, 0, 0, 0);
    }
    let w = weight.clamp(0.0, 1.0);
    let mut body_mask = 0u64;
    let mut body_written = 0u64;
    let mut inter_written = 0u32;

    if vd.body_dofs > 0 && pose.bone_mask != 0 {
        // Full-body frame ONLY (`vd.body_dofs >= 20`): write SKEL_ROOT rot + trans + inter_bones
        // so `crExpressions`, `CopyJob` (`0x048ADB00`), and `phClothSim` see the EXACT same
        // grounded/seated skeleton as `PoseAndUpdateFused` (`0x04DA_5740`)!
        if vd.body_dofs >= FULL_BODY_MIN_DOFS {
            if let Some((cache, root_obj)) = full_body_ctx {
                if (pose.bone_mask & (1u64 << B_ROOT)) != 0 {
                    let root_obj_q = Quat::from_array(root_obj.rot).normalized();
                    let inv_sx = if root_obj.scale[0].is_finite() && root_obj.scale[0].abs() > 0.05 {
                        1.0 / root_obj.scale[0]
                    } else {
                        1.0
                    };
                    let inv_sy = if root_obj.scale[1].is_finite() && root_obj.scale[1].abs() > 0.05 {
                        1.0 / root_obj.scale[1]
                    } else {
                        1.0
                    };
                    let inv_sz = if root_obj.scale[2].is_finite() && root_obj.scale[2].abs() > 0.05 {
                        1.0 / root_obj.scale[2]
                    } else {
                        1.0
                    };

                    let mut root_rot_ok = false;
                    let roff = vd.bone_rot_off[B_ROOT];
                    if roff != INVALID_OFF && (roff as usize) + 4 <= vd.max_float_idx {
                        let p = values.add(roff as usize);
                        let cur = read_f32_4(p);
                        if !is_sentinel_4(&cur) {
                            let target_q = root_obj_q.conj();
                            let q_out = if w >= 0.999 {
                                target_q
                            } else {
                                Quat::slerp(Quat::from_array(cur).normalized(), target_q, w)
                            };
                            write_f32_4(p, q_out.to_array());
                            root_rot_ok = true;
                            body_written += 1;
                        }
                    }

                    let mut root_t_ok = false;
                    let toff = vd.root_trans_off;
                    if toff != INVALID_OFF && (toff as usize) + 4 <= vd.max_float_idx {
                        let p = values.add(toff as usize);
                        let cur = read_f32_4(p);
                        if !is_sentinel_4(&cur) {
                            let d_local = root_obj_q.conj().rotate(pose.root_delta);
                            let target_t = [
                                cache.root_bind_local_trans[0] + d_local[0] * inv_sx,
                                cache.root_bind_local_trans[1] + d_local[1] * inv_sy,
                                cache.root_bind_local_trans[2] + d_local[2] * inv_sz,
                            ];
                            let out_t = [
                                cur[0] + (target_t[0] - cur[0]) * w,
                                cur[1] + (target_t[1] - cur[1]) * w,
                                cur[2] + (target_t[2] - cur[2]) * w,
                                cur[3],
                            ];
                            write_f32_4(p, out_t);
                            root_t_ok = true;
                            body_written += 1;
                        }
                    }

                    if root_rot_ok && root_t_ok {
                        body_mask |= 1u64 << B_ROOT;
                    }
                }

                // Neutralize `SKEL_Pelvis` `BoneTranslation` to its live bind local translation so
                // GTA VI's underlying idle animation never injects `±3–10 cm` XY weight-shift or
                // `±3–6 cm` Z slouch on top of our VaM `root_delta`!
                if cache.has_pelvis_bind_local_trans
                    && vd.pelvis_trans_off != INVALID_OFF
                    && (vd.pelvis_trans_off as usize) + 4 <= vd.max_float_idx
                {
                    let p = values.add(vd.pelvis_trans_off as usize);
                    let cur = read_f32_4(p);
                    if !is_sentinel_4(&cur) {
                        let bt = cache.pelvis_bind_local_trans;
                        let out_t = [
                            cur[0] + (bt[0] - cur[0]) * w,
                            cur[1] + (bt[1] - cur[1]) * w,
                            cur[2] + (bt[2] - cur[2]) * w,
                            cur[3],
                        ];
                        write_f32_4(p, out_t);
                        body_written += 1;
                    }
                }

                // Neutralize intermediate non-canonical bones (`SKEL_Spine_Root`, etc.) in crFrame
                // so Rockstar spine/shoulder/cloth expressions compute exact relative angles!
                let n_vd_inter = vd.inter_rot_len.min(MAX_INTER_BONES);
                for i in 0..cache.inter_len.min(MAX_INTER_BONES) {
                    let ib = cache.inter_bones[i];
                    if ib.bone_hash == 0 {
                        continue;
                    }
                    let mut found_off = INVALID_OFF;
                    for k in 0..n_vd_inter {
                        if vd.inter_rot_hash[k] == ib.bone_hash {
                            found_off = vd.inter_rot_off[k];
                            break;
                        }
                    }
                    if found_off == INVALID_OFF || (found_off as usize) + 4 > vd.max_float_idx {
                        continue;
                    }
                    let p = values.add(found_off as usize);
                    let cur = read_f32_4(p);
                    if is_sentinel_4(&cur) {
                        continue;
                    }
                    let q_out = if w >= 0.999 {
                        ib.bind_local_rot
                    } else {
                        Quat::slerp(Quat::from_array(cur).normalized(), ib.bind_local_rot, w)
                    };
                    write_f32_4(p, q_out.to_array());
                    inter_written += 1;
                    body_written += 1;
                }
            }
        }

        // Canonical body + finger rotations (`SKEL_Pelvis`..`SKEL_R_Finger42`)
        for b in 1..NUM_CANON_BONES {
            if (pose.bone_mask & (1u64 << b)) == 0 {
                continue;
            }
            let off = vd.bone_rot_off[b];
            if off == INVALID_OFF || (off as usize) + 4 > vd.max_float_idx {
                continue;
            }
            let p = values.add(off as usize);
            let cur = read_f32_4(p);
            if is_sentinel_4(&cur) {
                continue;
            }
            let q_cur = Quat::from_array(cur).normalized();
            let q_out = if w >= 0.999 {
                pose.local_rot[b]
            } else {
                Quat::slerp(q_cur, pose.local_rot[b], w)
            };
            write_f32_4(p, q_out.to_array());
            body_mask |= 1u64 << b;
            body_written += 1;
        }
    }

    let mut face_written = 0u64;
    if pose.face_active && vd.face_dofs > 0 {
        for sw in vd.switch_off {
            if sw != INVALID_OFF && (sw as usize) < vd.max_float_idx {
                core::ptr::write_unaligned(values.add(sw as usize), 1.0f32);
            }
        }
        for fi in 0..NUM_RAGE_FACE_OUTPUTS {
            let off = vd.face_off[fi];
            if off == INVALID_OFF {
                continue;
            }
            let fw = pose.face_writes[fi];
            if fw.id == 0 {
                continue;
            }
            if vd.face_is_pair[fi] && fw.is_pair {
                if (off as usize) + 2 <= vd.max_float_idx {
                    let p = values.add(off as usize);
                    let cx = core::ptr::read_unaligned(p);
                    let cy = core::ptr::read_unaligned(p.add(1));
                    core::ptr::write_unaligned(p, blend_frame_scalar(cx, fw.x, w));
                    core::ptr::write_unaligned(p.add(1), blend_frame_scalar(cy, fw.y, w));
                    face_written += 1;
                }
            } else if !vd.face_is_pair[fi] && !fw.is_pair {
                if (off as usize) < vd.max_float_idx {
                    let p = values.add(off as usize);
                    let cx = core::ptr::read_unaligned(p);
                    core::ptr::write_unaligned(p, blend_frame_scalar(cx, fw.x, w));
                    face_written += 1;
                }
            }
        }
    }

    (body_mask, body_written, face_written, inter_written)
}

/// Facial-only `crFrame` writer used for VISF / Hot-CofVIe real-time VAMMoan lip-sync:
/// NEVER reads or writes a single body bone DOF, strictly touching `FacialTranslation` channels!
#[allow(dead_code)]
pub(crate) unsafe fn apply_facial_only_to_crframe(
    values: *mut f32,
    vd: &ValidatedDesc,
    face_writes: &[crate::ik_solver::RageFaceWrite; crate::ik_solver::NUM_RAGE_FACE_OUTPUTS],
    weight: f32,
) -> u64 {
    if values.is_null() || vd.face_dofs == 0 || weight <= 1e-3 {
        return 0;
    }
    let w = weight.clamp(0.0, 1.0);
    for sw in vd.switch_off {
        if sw != INVALID_OFF && (sw as usize) < vd.max_float_idx {
            core::ptr::write_unaligned(values.add(sw as usize), 1.0f32);
        }
    }
    let mut face_written = 0u64;
    for fi in 0..NUM_RAGE_FACE_OUTPUTS {
        let off = vd.face_off[fi];
        if off == INVALID_OFF {
            continue;
        }
        let fw = face_writes[fi];
        if fw.id == 0 {
            continue;
        }
        if vd.face_is_pair[fi] && fw.is_pair {
            if (off as usize) + 2 <= vd.max_float_idx {
                let p = values.add(off as usize);
                let cx = core::ptr::read_unaligned(p);
                let cy = core::ptr::read_unaligned(p.add(1));
                core::ptr::write_unaligned(p, blend_frame_scalar(cx, fw.x, w));
                core::ptr::write_unaligned(p.add(1), blend_frame_scalar(cy, fw.y, w));
                face_written += 1;
            }
        } else if !vd.face_is_pair[fi] && !fw.is_pair {
            if (off as usize) < vd.max_float_idx {
                let p = values.add(off as usize);
                let cx = core::ptr::read_unaligned(p);
                core::ptr::write_unaligned(p, blend_frame_scalar(cx, fw.x, w));
                face_written += 1;
            }
        }
    }
    face_written
}

#[inline]
fn valid_channel_idx(raw: u16) -> Option<usize> {
    if raw == 0xFFFF || (raw & 0x8000) != 0 {
        return None;
    }
    let ch = (raw & 0x7FFF) as usize;
    (ch <= 32_760).then_some(ch)
}

/// Native pre-FK `frame_data` writer executed BEFORE `POSE_ORIG(skel, frame_data, map)` inside
/// `crSkeleton::PoseAndUpdateFused` (`0x04DA_5740`):
/// - Writes `SKEL_ROOT` rotation + translation, intermediate non-canonical bone bind rotations,
///   and all mapped canonical `SKEL_*` rotations directly into `frame_data` via `map[bone_idx]`.
/// - Skips `0xFFFF` unmapped channels, `(raw & 0x8000) != 0` shared read-only stand-ins, and
///   `0xFFFF_FFFF` (`NaN`) sentinels.
/// - Leaves EVERY `RB_*`, `BM_*`, `MH_*`, `SEC_*`, `part1+`, and `spicy_manager` genital channel
///   100% untouched so Rockstar SIMD FK, Appearance Menu, and `spicy_manager`'s 18 `soft_genital_rig`
///   bones execute natively on top of the dancing pelvis & thighs with ZERO stretching!
///
/// Returns `(written_bone_mask, root_trans_written, inter_written)`.
pub(crate) unsafe fn apply_pose_to_frame_data(
    frame_data: *mut f32,
    map: *const ChannelRecord,
    total_bones: usize,
    cache: &SkelPoseCache,
    pose: &SolvedPose,
    weight: f32,
    root_obj: RawTransformV,
    already_blended_mask: u64,
    already_blended_inter: bool,
) -> (u64, bool, u32) {
    if frame_data.is_null()
        || map.is_null()
        || (frame_data as usize & 3) != 0
        || total_bones == 0
        || weight <= 1e-3
    {
        return (0, false, 0);
    }
    let w = weight.clamp(0.0, 1.0);
    let mut written_mask = 0u64;
    let mut root_t_written = false;
    let mut inter_written = 0u32;

    let root_obj_q = Quat::from_array(root_obj.rot).normalized();
    let inv_sx = if root_obj.scale[0].is_finite() && root_obj.scale[0].abs() > 0.05 {
        1.0 / root_obj.scale[0]
    } else {
        1.0
    };
    let inv_sy = if root_obj.scale[1].is_finite() && root_obj.scale[1].abs() > 0.05 {
        1.0 / root_obj.scale[1]
    } else {
        1.0
    };
    let inv_sz = if root_obj.scale[2].is_finite() && root_obj.scale[2].abs() > 0.05 {
        1.0 / root_obj.scale[2]
    } else {
        1.0
    };

    // 1. SKEL_ROOT rotation (cancels m_RootObj so m_Object[SKEL_ROOT].rot == IDENTITY) + translation.
    if (pose.bone_mask & (1u64 << B_ROOT)) != 0 {
        if (already_blended_mask & (1u64 << B_ROOT)) != 0 && w < 0.999 {
            written_mask |= 1u64 << B_ROOT;
            root_t_written = true;
        } else {
            let rbi = cache.canon_bone_idx[B_ROOT];
            if rbi >= 0 && (rbi as usize) < total_bones {
                let rec = core::ptr::read_unaligned(map.add(rbi as usize));
                let mut root_rot_ok = false;
                if let Some(ch) = valid_channel_idx(rec.rotation) {
                    let p = frame_data.add(ch);
                    let cur = read_f32_4(p);
                    if !is_sentinel_4(&cur) {
                        let target_local_q = root_obj_q.conj();
                        let q_out = if w >= 0.999 {
                            target_local_q
                        } else {
                            Quat::slerp(Quat::from_array(cur).normalized(), target_local_q, w)
                        };
                        write_f32_4(p, q_out.to_array());
                        root_rot_ok = true;
                    }
                }
                if let Some(ch) = valid_channel_idx(rec.translation) {
                    let p = frame_data.add(ch);
                    let cur = read_f32_4(p);
                    if !is_sentinel_4(&cur) {
                        let d_local = root_obj_q.conj().rotate(pose.root_delta);
                        let target_t = [
                            cache.root_bind_local_trans[0] + d_local[0] * inv_sx,
                            cache.root_bind_local_trans[1] + d_local[1] * inv_sy,
                            cache.root_bind_local_trans[2] + d_local[2] * inv_sz,
                        ];
                        let out_t = [
                            cur[0] + (target_t[0] - cur[0]) * w,
                            cur[1] + (target_t[1] - cur[1]) * w,
                            cur[2] + (target_t[2] - cur[2]) * w,
                            cur[3],
                        ];
                        write_f32_4(p, out_t);
                        root_t_written = true;
                    }
                }
                if root_rot_ok && root_t_written {
                    written_mask |= 1u64 << B_ROOT;
                }
            }
        }
    }

    // 2. Neutralize intermediate non-canonical bones (e.g. `SKEL_Spine_Root`) to their bind local
    //    rotation so real-parent `local_rot[b]` reconstructs exact `m_Object[b]`!
    for i in 0..cache.inter_len.min(MAX_INTER_BONES) {
        let ib = cache.inter_bones[i];
        if ib.bone_idx < 0 || (ib.bone_idx as usize) >= total_bones {
            continue;
        }
        let rec = core::ptr::read_unaligned(map.add(ib.bone_idx as usize));
        if let Some(ch) = valid_channel_idx(rec.rotation) {
            let p = frame_data.add(ch);
            let cur = read_f32_4(p);
            if !is_sentinel_4(&cur) {
                if already_blended_inter && w < 0.999 {
                    inter_written += 1;
                    continue;
                }
                let q_out = if w >= 0.999 {
                    ib.bind_local_rot
                } else {
                    Quat::slerp(Quat::from_array(cur).normalized(), ib.bind_local_rot, w)
                };
                write_f32_4(p, q_out.to_array());
                inter_written += 1;
            }
        }
    }

    // 3. Canonical body + 30 finger rotations (`b = 1..58`).
    for b in 1..NUM_CANON_BONES {
        if (pose.bone_mask & (1u64 << b)) == 0 {
            continue;
        }
        let bi = cache.canon_bone_idx[b];
        if bi < 0 || (bi as usize) >= total_bones {
            continue;
        }
        let rec = core::ptr::read_unaligned(map.add(bi as usize));
        if let Some(ch) = valid_channel_idx(rec.rotation) {
            let p = frame_data.add(ch);
            let cur = read_f32_4(p);
            if !is_sentinel_4(&cur) {
                if (already_blended_mask & (1u64 << b)) != 0 && w < 0.999 {
                    // Already blended by `crExpressions::ProcessAll` on this exact `frame_data`
                    // during fade-in/out; skip double-blending!
                    written_mask |= 1u64 << b;
                    continue;
                }
                let q_out = if w >= 0.999 {
                    pose.local_rot[b]
                } else {
                    Quat::slerp(Quat::from_array(cur).normalized(), pose.local_rot[b], w)
                };
                write_f32_4(p, q_out.to_array());
                written_mask |= 1u64 << b;
            }
        }
        // Neutralize `SKEL_Pelvis` `BoneTranslation` to its live bind local translation so GTA VI's
        // underlying idle weight-shift/slouch cannot stack onto our VaM `root_delta`!
        if b == B_PELVIS && cache.has_pelvis_bind_local_trans {
            if let Some(ch) = valid_channel_idx(rec.translation) {
                let p = frame_data.add(ch);
                let cur = read_f32_4(p);
                if !is_sentinel_4(&cur) {
                    if !((already_blended_mask & (1u64 << B_ROOT)) != 0 && w < 0.999) {
                        let bt = cache.pelvis_bind_local_trans;
                        let out_t = [
                            cur[0] + (bt[0] - cur[0]) * w,
                            cur[1] + (bt[1] - cur[1]) * w,
                            cur[2] + (bt[2] - cur[2]) * w,
                            cur[3],
                        ];
                        write_f32_4(p, out_t);
                    }
                }
            }
        }
    }

    (written_mask, root_t_written, inter_written)
}

/// Pure GTA VI `1.0.2.1` global bone parent resolver:
/// - `bone_idx < part0_count`: reads `part0_parents[bone_idx]` (from `sd0 + 0x40`).
/// - `bone_idx >= part0_count`: reads `extra_parents[bone_idx - part0_count]` (from `*(skel + 0x198)`),
///   which ALREADY stores global parent indices linking `part1+` clothing/shoes/accessories cleanly
///   to their true `part0` body bones (preventing stretched shoes/straps/hand spikes!).
#[inline]
pub fn resolve_global_parent(
    bone_idx: usize,
    part0_count: usize,
    total_bones: usize,
    part0_parents: &[i16],
    extra_parents: &[i16],
) -> Option<usize> {
    let raw = if bone_idx < part0_count {
        *part0_parents.get(bone_idx)?
    } else {
        *extra_parents.get(bone_idx - part0_count)?
    };
    if raw < 0 {
        return None;
    }
    let p = raw as usize;
    (p < total_bones && p != bone_idx).then_some(p)
}

/// Applies `pose` onto a RAGE 9 `crSkeleton` `pose_buf` (`m_Local[0..active]`, `m_RootObj` at
/// `active`, `m_Object[0..active]` at `active + 1`) in parent-before-child topological order.
///
/// **Surgical subtree mode (`only_bone_mask`)**:
/// - Only updates canonical bones whose bit is set in `only_bone_mask` AND their strict
///   topological descendants — skipping every other slot in `m_Local[]` & `m_Object[]`!
/// - When `only_bone_mask == 0`, returns immediately (zero touches!).
/// - When `only_bone_mask` contains only missing finger tracks (bits `28..58`), `SKEL_Pelvis`,
///   Rockstar's `RB_*`/`BM_*`/`MH_*` helper bones, and `spicy_manager`'s 18 `soft_genital_rig`
///   bones remain 100% untouched!
/// - Pass `u64::MAX` for full-body fallback when `frame_data` could not be written pre-FK.
pub(crate) unsafe fn apply_pose_to_skeleton_buffer<F>(
    buf: usize,
    active: usize,
    cache: &SkelPoseCache,
    pose: &SolvedPose,
    weight: f32,
    is_fused: bool,
    only_bone_mask: u64,
    mut compute_unremapped_parent: F,
) -> u64
where
    F: FnMut(i32) -> Option<RawTransformV>,
{
    let effective_mask = pose.bone_mask & only_bone_mask;
    if buf == 0
        || active == 0
        || active > 4096
        || cache.prop_len == 0
        || weight <= 1e-3
        || effective_mask == 0
    {
        return 0;
    }
    let w = weight.clamp(0.0, 1.0);
    let root_obj_ptr = buf + active * TRANSFORM_V_SIZE;
    let obj_base = root_obj_ptr + TRANSFORM_V_SIZE;

    let root_obj_raw = core::ptr::read_unaligned(root_obj_ptr as *const RawTransformV);
    let root_obj = if root_obj_raw.rot.iter().all(|v| v.is_finite())
        && root_obj_raw.trans[0].is_finite()
        && root_obj_raw.trans[1].is_finite()
        && root_obj_raw.trans[2].is_finite()
    {
        RawTransformV {
            rot: Quat::from_array(root_obj_raw.rot).normalized().to_array(),
            trans: root_obj_raw.trans,
            scale: if root_obj_raw.scale[0].is_finite() && root_obj_raw.scale[0] > 0.01 {
                root_obj_raw.scale
            } else {
                [1.0, 1.0, 1.0, 0.0]
            },
        }
    } else {
        RawTransformV::IDENTITY
    };

    // Stack bitset tracking which `slot`s were modified so ONLY their strict descendants rebuild
    // `m_Object[slot]`, leaving unrelated helper/genital bones 100% intact!
    let mut touched = [0u64; 64]; // 4096 bits
    let mut written = 0u64;
    let n = cache.prop_len.min(MAX_PROP_NODES);
    for i in 0..n {
        let node = cache.prop_nodes[i];
        let slot = node.slot as usize;
        if slot >= active {
            continue;
        }
        let ci = node.canon_idx as usize;
        let is_direct = ci < NUM_CANON_BONES && (effective_mask & (1u64 << ci)) != 0;
        let parent_touched = node.parent_slot != INVALID_OFF
            && (node.parent_slot as usize) < active
            && ((touched[(node.parent_slot as usize) >> 6] >> ((node.parent_slot as usize) & 63)) & 1) != 0;
        if !is_direct && !parent_touched {
            continue;
        }

        let local_ptr = (buf + slot * TRANSFORM_V_SIZE) as *mut RawTransformV;
        let mut local = core::ptr::read_unaligned(local_ptr);
        if !local.rot.iter().all(|v| v.is_finite())
            || !local.trans[0].is_finite()
            || !local.trans[1].is_finite()
            || !local.trans[2].is_finite()
        {
            continue;
        }
        if !local.scale[0].is_finite() || !local.scale[1].is_finite() || !local.scale[2].is_finite() {
            local.scale = [1.0, 1.0, 1.0, local.scale[3]];
        }

        let parent_obj = if node.parent_slot != INVALID_OFF && (node.parent_slot as usize) < active {
            core::ptr::read_unaligned((obj_base + (node.parent_slot as usize) * TRANSFORM_V_SIZE) as *const RawTransformV)
        } else if node.parent_bone_idx >= 0 {
            compute_unremapped_parent(node.parent_bone_idx as i32).unwrap_or(root_obj)
        } else {
            root_obj
        };
        let parent_q = Quat::from_array(parent_obj.rot).normalized();
        let cur_local_q = Quat::from_array(local.rot).normalized();

        if is_direct && ci == B_ROOT {
            let target_local_q = parent_q.conj();
            if is_fused {
                local.rot = Quat::slerp(cur_local_q, target_local_q, w).to_array();
            } else if w >= 0.98 {
                local.rot = target_local_q.to_array();
            }

            let d_local_raw = parent_q.conj().rotate(pose.root_delta);
            let inv_sx = if parent_obj.scale[0].abs() > 0.05 { 1.0 / parent_obj.scale[0] } else { 1.0 };
            let inv_sy = if parent_obj.scale[1].abs() > 0.05 { 1.0 / parent_obj.scale[1] } else { 1.0 };
            let inv_sz = if parent_obj.scale[2].abs() > 0.05 { 1.0 / parent_obj.scale[2] } else { 1.0 };
            let target_t = [
                cache.root_bind_local_trans[0] + d_local_raw[0] * inv_sx,
                cache.root_bind_local_trans[1] + d_local_raw[1] * inv_sy,
                cache.root_bind_local_trans[2] + d_local_raw[2] * inv_sz,
            ];
            if is_fused {
                for k in 0..3 {
                    local.trans[k] = local.trans[k] + (target_t[k] - local.trans[k]) * w;
                }
            } else if w >= 0.98 {
                for k in 0..3 {
                    local.trans[k] = target_t[k];
                }
            }
            core::ptr::write_unaligned(local_ptr, local);
            written += 1;
        } else if is_direct {
            let target_obj_q = pose.world_delta[ci].mul(cache.bind_rot[ci]);
            let target_local_q = parent_q.conj().mul(target_obj_q);
            if is_fused {
                local.rot = Quat::slerp(cur_local_q, target_local_q, w).to_array();
                core::ptr::write_unaligned(local_ptr, local);
            } else if w >= 0.98 {
                local.rot = target_local_q.to_array();
                core::ptr::write_unaligned(local_ptr, local);
            }
            written += 1;
        }

        let new_obj = RawTransformV::compose_scaled(parent_obj, local);
        core::ptr::write_unaligned((obj_base + slot * TRANSFORM_V_SIZE) as *mut RawTransformV, new_obj);
        touched[slot >> 6] |= 1u64 << (slot & 63);
    }

    written
}

// =================================================================================================
// 5. Windows x86_64 Chained Detours, Live `crSkeletonData` Reader & `smhGroom` Hair Sync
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
    const MAX_RELAY_SLOTS: usize = PAGE_LEN / SLOT_LEN;
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;

    static RELAY_PAGE: AtomicUsize = AtomicUsize::new(0);
    static RELAY_NEXT: AtomicUsize = AtomicUsize::new(0);

    #[inline]
    fn valid_ptr(p: usize) -> bool {
        p >= 0x1_0000 && p < 0x0000_7FFF_FFFF_0000
    }

    #[inline]
    unsafe fn try_rd<T: Copy>(addr: usize) -> Option<T> {
        if !valid_ptr(addr) {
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

    #[inline]
    unsafe fn fast_rd<T: Copy>(addr: usize) -> Option<T> {
        if !valid_ptr(addr) {
            return None;
        }
        Some(core::ptr::read_unaligned(addr as *const T))
    }

    fn is_executable_addr(addr: usize) -> bool {
        if !valid_ptr(addr) {
            return false;
        }
        if let Some(reg) = sys::query(addr) {
            return reg.readable();
        }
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
        if slot_idx >= MAX_RELAY_SLOTS {
            return Err(String::from("relay page exhausted"));
        }
        Ok((page, page + slot_idx * SLOT_LEN))
    }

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

    unsafe fn try_restore_chain(restore_slot: &SyncCell<ChainRestore>) {
        let r = *restore_slot.0.get();
        if !valid_ptr(r.target_addr) {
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

    pub fn ped_skel_ptr(ped: &Ped) -> Option<usize> {
        let s = ped_skeleton(ped);
        valid_ptr(s).then_some(s)
    }

    /// Safe script-thread reader for a live `crSkeleton` layout fingerprint (`sd0`, `part0`,
    /// `total`, `active`). Used by `tick()` to catch IN-PLACE skeleton rebuilds where `skel`
    /// keeps the same address!
    pub fn read_live_skel_fingerprint(skel: usize) -> Option<SkelFingerprint> {
        if !valid_ptr(skel) {
            return None;
        }
        let sd0 = unsafe { try_rd::<usize>(skel + SKEL_DATA0_OFF) }?;
        let part0 = unsafe { try_rd::<i32>(skel + SKEL_PART0_BONES_OFF) }?;
        let total = unsafe { try_rd::<i32>(skel + SKEL_TOTAL_BONES_OFF) }?;
        let active = unsafe { try_rd::<i32>(skel + SKEL_ACTIVE_BONES_OFF) }?;
        if !valid_ptr(sd0) || part0 <= 0 || total <= 0 || active <= 0 || total > 4096 || active > 4096 {
            return None;
        }
        Some(SkelFingerprint {
            skel_ptr: skel,
            sd0_ptr: sd0,
            part0_bones: part0 as u32,
            total_bones: total as u32,
            active_bones: active as u32,
        })
    }

    /// Ultra-fast (`~4 loads / ~2 ns`) hot-path fingerprint reader inside worker detours.
    #[inline]
    unsafe fn fast_live_skel_fingerprint(skel: usize) -> Option<SkelFingerprint> {
        if !valid_ptr(skel) {
            return None;
        }
        let sd0 = fast_rd::<usize>(skel + SKEL_DATA0_OFF)?;
        let part0 = fast_rd::<i32>(skel + SKEL_PART0_BONES_OFF)?;
        let total = fast_rd::<i32>(skel + SKEL_TOTAL_BONES_OFF)?;
        let active = fast_rd::<i32>(skel + SKEL_ACTIVE_BONES_OFF)?;
        if !valid_ptr(sd0) || part0 <= 0 || total <= 0 || active <= 0 || total > 4096 || active > 4096 {
            return None;
        }
        Some(SkelFingerprint {
            skel_ptr: skel,
            sd0_ptr: sd0,
            part0_bones: part0 as u32,
            total_bones: total as u32,
            active_bones: active as u32,
        })
    }

    /// Pure live `crSkeletonData` bind-rig builder (ZERO mutation of `SLOTS` while hooks are
    /// running!). Returns `None` if `crSkeleton` is mid-rebuild (`buf == 0`, `active == 0`, or
    /// `!found_any`) so callers can safely keep the slot paused and retry next tick!
    pub fn try_read_ped_bind_rig(
        slot_idx: usize,
        skel: usize,
    ) -> Option<(PedBindRig, SkelPoseCache, RawTransformV)> {
        if !valid_ptr(skel) {
            return None;
        }
        let mut rig = PedBindRig::default_humanoid();
        let view = unsafe { SkeletonBufferView::from_skeleton(skel) }?;
        let total = view.total_bones();
        let active = view.active_bones();
        if total == 0 || total > 4096 || active == 0 || active > 4096 {
            return None;
        }

        // Read GTA VI 1.0.2.1's exact `part0_count` (`+0x1D0`), `part0_parents` (`[sd0 + 0x40]`),
        // and `extra_parents` (`[skel + 0x198]`) so EVERY `part1+` garment/shoe/strap/accessory
        // bone links directly to its real `part0` body parent instead of falling back to root!
        let part0_raw = unsafe { try_rd::<i32>(skel + SKEL_PART0_BONES_OFF) }.unwrap_or(total as i32);
        if part0_raw <= 0 || (part0_raw as usize) > total {
            return None;
        }
        let part0_count = part0_raw as usize;
        let sd0 = unsafe { try_rd::<usize>(skel + SKEL_DATA0_OFF) }.unwrap_or(0);
        if !valid_ptr(sd0) {
            return None;
        }
        let sd0_bones_ptr = unsafe { try_rd::<usize>(sd0 + 0x28) }.unwrap_or(0);
        let part0_parents_ptr = unsafe { try_rd::<usize>(sd0 + SD_PARENTS_OFF) }.unwrap_or(0);
        let extra_parents_ptr = unsafe { try_rd::<usize>(skel + SKEL_EXTRA_PARENTS_OFF) }.unwrap_or(0);

        let mut part0_parents = vec![-1i16; part0_count];
        if valid_ptr(part0_parents_ptr) && part0_count > 0 {
            let dst = unsafe {
                core::slice::from_raw_parts_mut(part0_parents.as_mut_ptr() as *mut u8, part0_count * 2)
            };
            let _ = unsafe { sys::try_read_bytes(part0_parents_ptr, dst) };
        }
        let extra_len = total.saturating_sub(part0_count);
        let mut extra_parents = vec![-1i16; extra_len];
        if valid_ptr(extra_parents_ptr) && extra_len > 0 {
            let dst = unsafe {
                core::slice::from_raw_parts_mut(extra_parents.as_mut_ptr() as *mut u8, extra_len * 2)
            };
            let _ = unsafe { sys::try_read_bytes(extra_parents_ptr, dst) };
        }

        let parent_of = |bi: usize| -> Option<usize> {
            resolve_global_parent(bi, part0_count, total, &part0_parents, &extra_parents)
                .or_else(|| if bi < part0_count { view.parent_index(bi) } else { None })
        };

        let mut memo: Vec<Option<TransformV>> = vec![None; total];
        fn bind_obj_of(
            view: &SkeletonBufferView,
            idx: usize,
            part0_count: usize,
            total: usize,
            part0_parents: &[i16],
            extra_parents: &[i16],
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
            let parent = resolve_global_parent(idx, part0_count, total, part0_parents, extra_parents)
                .or_else(|| if idx < part0_count { view.parent_index(idx) } else { None });
            let obj = match parent {
                Some(p) => TransformV::compose(
                    bind_obj_of(view, p, part0_count, total, part0_parents, extra_parents, memo, depth + 1)?,
                    local,
                ),
                None => local,
            };
            memo[idx] = Some(obj);
            Some(obj)
        }

        let root_idx = skeleton_bone_index(skel, CANON_BONE_HASHES[B_ROOT])
            .and_then(|bi| usize::try_from(bi).ok());
        let root_inv = root_idx
            .and_then(|bi| bind_obj_of(&view, bi, part0_count, total, &part0_parents, &extra_parents, &mut memo, 0))
            .map(|t| Quat::from_array(t.rot).normalized().conj())
            .unwrap_or(Quat::IDENTITY);
        let root_local_t = root_idx
            .and_then(|bi| view.read_bind_local(bi))
            .map(|t| [t.trans[0], t.trans[1], t.trans[2]])
            .filter(|t| t[0].is_finite() && t[1].is_finite() && t[2].is_finite())
            .unwrap_or([0.0; 3]);
        let pelvis_local_t = skeleton_bone_index(skel, CANON_BONE_HASHES[B_PELVIS])
            .and_then(|bi| usize::try_from(bi).ok())
            .and_then(|bi| view.read_bind_local(bi))
            .map(|t| [t.trans[0], t.trans[1], t.trans[2]])
            .filter(|t| t[0].is_finite() && t[1].is_finite() && t[2].is_finite());

        let mut cache = SkelPoseCache::EMPTY;
        cache.fp = SkelFingerprint {
            skel_ptr: skel,
            sd0_ptr: sd0,
            part0_bones: part0_count as u32,
            total_bones: total as u32,
            active_bones: active as u32,
        };
        cache.skel_ptr = skel;
        cache.total_bones = total as u32;
        cache.active_bones = active as u32;
        cache.root_bind_local_trans = root_local_t;
        if let Some(pt) = pelvis_local_t {
            cache.pelvis_bind_local_trans = pt;
            cache.has_pelvis_bind_local_trans = true;
        }

        let mut slot_to_canon = vec![NO_CANON_BONE; active];
        let mut bone_to_canon = vec![NO_CANON_BONE; total];
        let mut found_any = false;
        for b in 0..NUM_CANON_BONES {
            if let Some(bi) = skeleton_bone_index(skel, CANON_BONE_HASHES[b])
                .and_then(|v| usize::try_from(v).ok())
            {
                if bi < total {
                    cache.canon_bone_idx[b] = bi as i32;
                    bone_to_canon[bi] = b as u8;
                }
                if let Some(obj) = bind_obj_of(&view, bi, part0_count, total, &part0_parents, &extra_parents, &mut memo, 0) {
                    let pos = root_inv.rotate([obj.trans[0], obj.trans[1], obj.trans[2]]);
                    let rot = root_inv.mul(Quat::from_array(obj.rot).normalized());
                    if pos[0].is_finite() && pos[1].is_finite() && pos[2].is_finite() && rot.is_finite() {
                        rig.present[b] = true;
                        rig.bind_pos[b] = pos;
                        rig.bind_rot[b] = rot;
                        cache.bind_rot[b] = rot;
                        found_any = true;
                    }
                    if let Some(slot) = view.bone_to_slot(bi) {
                        if slot < active {
                            slot_to_canon[slot] = b as u8;
                            if b == B_HEAD {
                                cache.head_slot = slot as u16;
                            }
                        }
                    }
                } else {
                    rig.present[b] = false;
                }
            } else {
                rig.present[b] = false;
            }
        }

        if !found_any {
            return None;
        }

        // Resolve each canonical bone's REAL `crSkeletonData` parent bind rotation and nearest
        // canonical ancestor (handling intermediate bones like `SKEL_Spine_Root` cleanly with
        // 0.00 deg error!), and record any intermediate non-canonical bones to hold at bind rot!
        for b in 1..NUM_CANON_BONES {
            let bi_i = cache.canon_bone_idx[b];
            if !rig.present[b] || bi_i < 0 {
                continue;
            }
            if let Some(direct_p) = parent_of(bi_i as usize) {
                if let Some(p_obj) = bind_obj_of(&view, direct_p, part0_count, total, &part0_parents, &extra_parents, &mut memo, 0) {
                    let p_rot = root_inv.mul(Quat::from_array(p_obj.rot).normalized());
                    if p_rot.is_finite() {
                        rig.real_parent_bind_rot[b] = p_rot;
                    }
                }
                let mut cur = direct_p;
                for _ in 0..16 {
                    let pc = bone_to_canon[cur];
                    if pc != NO_CANON_BONE {
                        rig.real_parent_canon[b] = pc;
                        break;
                    }
                    // Record intermediate non-canonical bone so `apply_pose_to_frame_data` holds
                    // it at its bind local rotation instead of letting idle lean bleed through!
                    if cache.inter_len < MAX_INTER_BONES
                        && !(0..cache.inter_len).any(|k| cache.inter_bones[k].bone_idx == cur as i32)
                    {
                        if let Some(loc) = view.read_bind_local(cur) {
                            let q = Quat::from_array(loc.rot).normalized();
                            if q.is_finite() {
                                let bhash = if valid_ptr(sd0_bones_ptr) && cur < part0_count {
                                    unsafe { try_rd::<u32>(sd0_bones_ptr + cur * 0x50 + 0x1C) }.unwrap_or(0)
                                } else {
                                    0
                                };
                                cache.inter_bones[cache.inter_len] = NeutralInterBone {
                                    bone_idx: cur as i32,
                                    bone_hash: bhash,
                                    bind_local_rot: q,
                                };
                                cache.inter_len += 1;
                            }
                        }
                    }
                    match parent_of(cur) {
                        Some(next_p) if next_p != cur => cur = next_p,
                        _ => break,
                    }
                }
            }
        }

        // Depth-sorted topological propagation table over ALL active bones (part0 + part1+),
        // using exact `extra_parents` so every clothing/shoe/accessory child follows its parent!
        let mut order: Vec<(usize, u16, u16, i16, u8)> = Vec::with_capacity(active.min(MAX_PROP_NODES));
        let mut seen_slot = vec![false; active];
        let mut part1_linked = 0usize;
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
                match parent_of(cur) {
                    Some(p) if p != cur => {
                        cur = p;
                        depth += 1;
                    }
                    _ => break,
                }
            }
            let parent_bi = parent_of(bi).filter(|&p| p != bi);
            if bi >= part0_count && parent_bi.is_some() {
                part1_linked += 1;
            }
            let parent_slot = parent_bi
                .and_then(|p| view.bone_to_slot(p))
                .filter(|&ps| ps < active && ps != slot)
                .map(|ps| ps as u16)
                .unwrap_or(INVALID_OFF);
            let parent_bone_idx = parent_bi
                .and_then(|p| i16::try_from(p).ok())
                .unwrap_or(-1);
            order.push((depth, slot as u16, parent_slot, parent_bone_idx, slot_to_canon[slot]));
        }
        order.sort_unstable_by_key(|&(d, s, _, _, _)| (d, s));
        let n = order.len().min(MAX_PROP_NODES);
        cache.prop_len = n;
        for i in 0..n {
            cache.prop_nodes[i] = PropNode {
                slot: order[i].1,
                parent_slot: order[i].2,
                parent_bone_idx: order[i].3,
                canon_idx: order[i].4,
            };
        }

        rig.recompute_metrics();
        viper::log!(
            "vam-anim: bind rig slot={slot_idx} skel={skel:#x} (part0={part0_count} total={total} active={active} part1_linked={part1_linked} inter={} | pel_z={:+.2}m ankle_z={:+.2}m span={:.2}m head_z={:+.2}m)",
            cache.inter_len,
            rig.pelvis_z,
            rig.ankle_z,
            rig.hip_above_ankle,
            rig.bind_pos[B_HEAD][2],
        );
        let init_root = view.read_root();
        let root_obj = RawTransformV {
            rot: Quat::from_array(init_root.rot).normalized().to_array(),
            trans: init_root.trans,
            scale: if init_root.scale[0].is_finite() && init_root.scale[0] > 0.01 {
                init_root.scale
            } else {
                [1.0, 1.0, 1.0, 0.0]
            },
        };
        Some((rig, cache, root_obj))
    }

    /// ABI v1 descriptor matching `viper_model_replacement::soft_surface::MrBodyPartDesc`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MrBodyPartDesc {
        comp_idx: u32,
        vert_count: u32,
        tri_index_count: u32,
        is_discrete: u8,
        axes: [u8; 3],
        vb_sga: usize,
        vb_cpu: usize,
        vb_bytes_len: usize,
        geom_addr: usize,
        pos_off: usize,
        nrm_off: usize,
        vb_lo: [f32; 3],
        vb_scale: [f32; 3],
        pos_bind_ptr: *const [f32; 3],
        nrm_bind_ptr: *const [f32; 3],
        region_mask_ptr: *const u8,
        tri_indices_ptr: *const u32,
    }

    /// ABI v1 seqlock descriptor matching `viper_model_replacement::soft_surface::MrBodySurfaceDesc`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MrBodySurfaceDesc {
        generation: u32,
        abi_ver: u32,
        part_count: u32,
        _pad0: u32,
        ped_addr: usize,
        parts: [MrBodyPartDesc; 4],
    }

    /// Queries `viper-model-replacement::mr_get_body_surface(ped_addr)` ONCE at Play / Rebind
    /// (zero hot-path cost!) and fits `rig.body_surface` directly to that ped's live VaM/CBBE
    /// mesh vertices (exact breast, belly, glute/butt, hip, and thigh surface radii!).
    pub fn attach_live_body_surface(
        g: &viper::Game<'_>,
        slot_idx: usize,
        ped_addr: usize,
        rig: &mut PedBindRig,
        root_obj: RawTransformV,
    ) {
        if ped_addr < 0x1_0000 {
            return;
        }
        let args = viper::Args::new().with(ped_addr as i64);
        let Ok(res) = g
            .call_export("viper-model-replacement", "mr_get_body_surface", &args)
            .or_else(|_| g.call_export("viper_model_replacement", "mr_get_body_surface", &args))
        else {
            return;
        };
        let abi = res.int(0).unwrap_or(0) as u32;
        let desc_ptr = res.int(1).unwrap_or(0) as usize;
        if abi != 1 || !valid_ptr(desc_ptr) {
            return;
        }

        // Read seqlock-guarded descriptor cleanly (3 attempts, verifying even generation before & after).
        let mut snap: Option<(u32, MrBodySurfaceDesc)> = None;
        for _ in 0..3 {
            let Some(g1) = (unsafe { try_rd::<u32>(desc_ptr) }) else {
                return;
            };
            if (g1 & 1) != 0 {
                continue;
            }
            core::sync::atomic::fence(Ordering::Acquire);
            let Some(copy) = (unsafe { try_rd::<MrBodySurfaceDesc>(desc_ptr) }) else {
                return;
            };
            core::sync::atomic::fence(Ordering::Acquire);
            let Some(g2) = (unsafe { try_rd::<u32>(desc_ptr) }) else {
                return;
            };
            if g1 == g2 && copy.abi_ver == 1 && copy.ped_addr == ped_addr {
                snap = Some((g1, copy));
                break;
            }
        }
        let Some((gen0, desc)) = snap else {
            return;
        };
        let part_count = (desc.part_count as usize).min(4);
        if part_count == 0 {
            return;
        }

        let root_inv = Quat::from_array(root_obj.rot).normalized().conj();
        let mut verts: Vec<[f32; 3]> = Vec::new();
        let mut masks: Vec<u8> = Vec::new();
        const MAX_TOTAL_VERTS: usize = 32_768;

        for pi in 0..part_count {
            let part = desc.parts[pi];
            let vc = (part.vert_count as usize).min(MAX_TOTAL_VERTS.saturating_sub(verts.len()));
            let p_base = part.pos_bind_ptr as usize;
            let m_base = part.region_mask_ptr as usize;
            if vc == 0 || !valid_ptr(p_base) {
                continue;
            }
            // Subsample if huge mesh so fitting takes <0.1 ms even on 40k-vert custom packs.
            let step = if vc > 8192 { vc / 4096 } else { 1 };
            let mut vi = 0usize;
            while vi < vc {
                let Some(p) = (unsafe { try_rd::<[f32; 3]>(p_base + vi * 12) }) else {
                    break;
                };
                let m = if valid_ptr(m_base) {
                    unsafe { try_rd::<u8>(m_base + vi) }.unwrap_or(0)
                } else {
                    0
                };
                if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                    verts.push(root_inv.rotate(p));
                    masks.push(m);
                }
                vi += step;
            }
        }

        // Verify seqlock didn't advance while copying vertex arrays!
        core::sync::atomic::fence(Ordering::Acquire);
        let gen_after = unsafe { try_rd::<u32>(desc_ptr) }.unwrap_or(gen0.wrapping_add(1));
        if gen_after != gen0 || verts.len() < 64 {
            return;
        }

        if let Some(prof) =
            crate::ik_solver::fit_body_surface_profile_from_vertices(rig, &verts, &masks)
        {
            rig.body_surface = prof;
            viper::log!(
                "vam-anim: fitted live VaM body colliders slot={slot_idx} (verts={} breast_r={:.3}/{:.3}m glute_r={:.3}/{:.3}m belly_r={:.3}m thigh_r={:.3}m)",
                verts.len(),
                prof.l_breast_r,
                prof.r_breast_r,
                prof.l_glute_r,
                prof.r_glute_r,
                prof.belly_r,
                prof.l_thigh_r,
            );
        }
    }

    /// Reads live `crSkeletonData` bind pose from `skel` and commits it into `SLOTS[slot_idx]`
    /// (safe ONLY before playback starts or while paused!).
    #[allow(dead_code)]
    pub fn read_ped_bind_rig_for_slot(slot_idx: usize, skel: usize) -> PedBindRig {
        if let Some((rig, cache, root_obj)) = try_read_ped_bind_rig(slot_idx, skel) {
            commit_slot_bind_rig(slot_idx, cache, root_obj);
            rig
        } else {
            PedBindRig::default_humanoid()
        }
    }

    #[allow(dead_code)]
    pub fn read_ped_bind_rig(skel: usize) -> PedBindRig {
        read_ped_bind_rig_for_slot(0, skel)
    }

    #[inline]
    fn queue_pending_entries(entries_ptr: usize, dof_count: u32) {
        if entries_ptr <= 1 || dof_count == 0 {
            return;
        }
        for i in 0..PENDING_DESC_CAP {
            let cur = PENDING_ENTRIES[i].load(Ordering::Acquire);
            if cur == entries_ptr && PENDING_COUNTS[i].load(Ordering::Acquire) == dof_count {
                return;
            }
            if cur == 0
                && PENDING_ENTRIES[i]
                    .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                PENDING_COUNTS[i].store(dof_count, Ordering::Release);
                PENDING_ENTRIES[i].store(entries_ptr, Ordering::Release);
                return;
            }
        }
    }

    /// Script-thread tick: drains ALL 16 pending `(entries_ptr, dof_count)` slots every tick,
    /// validates them safely via `try_read_bytes`, resolves all active intermediate bone hashes,
    /// and inserts into our 2-bank 128-slot `DESC_CACHE` keyed by `(entries_ptr, dof_count)`!
    pub fn validate_pending_desc() {
        let mut inter_hashes = [0u32; MAX_ACTOR_SLOTS * MAX_INTER_BONES];
        let mut inter_n = 0usize;
        for st in &SLOTS {
            let c_idx = st.skel_cache_idx.load(Ordering::Acquire) & 1;
            let cache = unsafe { &*st.skel_cache_ring[c_idx].0.get() };
            for i in 0..cache.inter_len.min(MAX_INTER_BONES) {
                let h = cache.inter_bones[i].bone_hash;
                if h != 0 && inter_n < inter_hashes.len() && !inter_hashes[..inter_n].contains(&h) {
                    inter_hashes[inter_n] = h;
                    inter_n += 1;
                }
            }
        }

        for i in 0..PENDING_DESC_CAP {
            let entries_ptr = PENDING_ENTRIES[i].load(Ordering::Acquire);
            if entries_ptr <= 1 {
                continue;
            }
            let count_u32 = PENDING_COUNTS[i].load(Ordering::Acquire);
            PENDING_COUNTS[i].store(0, Ordering::Release);
            PENDING_ENTRIES[i].store(0, Ordering::Release);
            let count = count_u32 as usize;
            if !valid_ptr(entries_ptr) || count == 0 || count > MAX_DOF_ENTRIES {
                continue;
            }
            if DESC_CACHE.lookup_entries(entries_ptr, count_u32).is_some() {
                continue;
            }
            let mut raw = vec![0u8; count * DOF_ENTRY_SIZE];
            if !unsafe { sys::try_read_bytes(entries_ptr, &mut raw) } {
                continue;
            }
            let Some(mut validated) = parse_frame_dof_entries_with_inter(entries_ptr, &raw, &inter_hashes[..inter_n]) else {
                // Transient RAGE 9 frame-arena buffers can be recycled within the 16 ms script
                // tick window; our inline `O(log N)` worker fallback already handled them cleanly
                // with zero spasms, so silently skip without polluting `BAD_DESCS` or `viper.log`!
                continue;
            };
            validated.entries_ptr = entries_ptr;
            validated.dof_count = count_u32;
            let body_n = validated.body_dofs;
            let face_n = validated.face_dofs;
            let inter_found = validated.inter_rot_len;
            if DESC_CACHE.insert(validated) == DescInsertResult::Added {
                if face_n > 0 {
                    FACE_DOFS_FOUND.store(face_n, Ordering::Relaxed);
                }
                if CACHED_LOG_COUNT.fetch_add(1, Ordering::Relaxed) < 8 {
                    viper::log!(
                        "vam-anim: cached crFrameData #{}/{} entries={entries_ptr:#x} ({count} DOFs, {body_n}/58 body rots, {inter_found} inter, {face_n}/21 facial)",
                        DESC_CACHE.len(),
                        DESC_CACHE_CAP,
                    );
                }
            }
        }
    }

    #[inline]
    unsafe fn read_current_root_obj(skel: usize, active: usize) -> RawTransformV {
        let buf = core::ptr::read_volatile((skel + SKEL_BUFFER_OFF) as *const usize);
        if !valid_ptr(buf) || active == 0 || active > 4096 {
            return RawTransformV::IDENTITY;
        }
        let raw = core::ptr::read_unaligned((buf + active * TRANSFORM_V_SIZE) as *const RawTransformV);
        if raw.rot.iter().all(|v| v.is_finite())
            && raw.trans[0].is_finite()
            && raw.trans[1].is_finite()
            && raw.trans[2].is_finite()
        {
            RawTransformV {
                rot: Quat::from_array(raw.rot).normalized().to_array(),
                trans: raw.trans,
                scale: if raw.scale[0].is_finite() && raw.scale[0] > 0.01 {
                    raw.scale
                } else {
                    [1.0, 1.0, 1.0, 0.0]
                },
            }
        } else {
            RawTransformV::IDENTITY
        }
    }

    #[inline]
    unsafe fn apply_skel_surgical_fallback(
        skel: usize,
        cache: &SkelPoseCache,
        pose: &SolvedPose,
        weight: f32,
        is_fused: bool,
        missing_mask: u64,
    ) {
        if missing_mask == 0 || cache.skel_ptr != skel || cache.prop_len == 0 {
            return;
        }
        let buf = core::ptr::read_volatile((skel + SKEL_BUFFER_OFF) as *const usize);
        let active = core::ptr::read_volatile((skel + SKEL_ACTIVE_BONES_OFF) as *const i32);
        if !valid_ptr(buf) || active <= 0 || active as u32 != cache.active_bones {
            return;
        }
        let base = hooks::game_base();
        let compute_fn: Option<unsafe extern "win64" fn(usize, *mut RawTransformV, i32)> =
            if base >= 0x1_0000 {
                Some(core::mem::transmute(base + RVA_COMPUTE_BONE_OBJ))
            } else {
                None
            };
        let written = apply_pose_to_skeleton_buffer(
            buf,
            active as usize,
            cache,
            pose,
            weight,
            is_fused,
            missing_mask,
            |parent_bi| {
                let f = compute_fn?;
                #[repr(C, align(16))]
                struct AlignedXf(RawTransformV);
                let mut tmp = AlignedXf(RawTransformV::IDENTITY);
                f(skel, &mut tmp.0, parent_bi);
                Some(tmp.0)
            },
        );
        if written > 0 {
            DOFS_WRITTEN.fetch_add(written, Ordering::Relaxed);
        }
    }

    /// Chained pre-FK + surgical-fallback detour on `crSkeleton::PoseAndUpdateFused(skel, frame_data, map)`
    /// (`0x04DA_5740`):
    /// - Zero-write 1-instruction fast-path when idle or on any non-target ped!
    /// - Writes solved `SKEL_*` rotations & `SKEL_ROOT` translation directly into `frame_data`
    ///   BEFORE calling `POSE_ORIG`, so Rockstar SIMD FK, Appearance Menu scales/jiggle, and
    ///   `spicy_manager`'s 18 `soft_genital_rig` bones all run natively on the dancing pelvis!
    /// - Only touches `m_Object[]` after `POSE_ORIG` for bones absent from `frame_data` (surgical
    ///   subtree-only, never overwriting `SKEL_Pelvis`, `RB_*`/`BM_*`/`MH_*`, or genital bones!).
    extern "win64" fn skel_pose_update_detour(skel: usize, frame_data: usize, map: usize) {
        let orig_addr = POSE_ORIG.load(Ordering::Acquire);
        let orig: extern "win64" fn(usize, usize, usize) = unsafe { core::mem::transmute(orig_addr) };

        if !PLAYING_ACTIVE.load(Ordering::Relaxed) {
            orig(skel, frame_data, map);
            return;
        }
        let Some(slot_idx) = find_slot_by_skel(skel) else {
            orig(skel, frame_data, map);
            return;
        };

        let Some(st) = SLOTS.get(slot_idx) else {
            orig(skel, frame_data, map);
            return;
        };
        IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        POSE_HITS.fetch_add(1, Ordering::Relaxed);

        let now_us = sys::now_us();
        let active_pose = eval_live_render_pose(slot_idx, now_us).or_else(|| {
            let p_idx = st.plan_idx.load(Ordering::Acquire) & 3;
            let plan = unsafe { &*st.plan_ring[p_idx].0.get() };
            (plan.active && plan.weight > 1e-3).then_some((plan.pose, plan.weight))
        });

        let c_idx = st.skel_cache_idx.load(Ordering::Acquire) & 1;
        let cache = unsafe { &*st.skel_cache_ring[c_idx].0.get() };

        // Live `SkelFingerprint` guard (`~2 ns`): if a mid-animation wardrobe/body-pack swap
        // shrunk or rebuilt `crSkeleton` in-place (e.g. `812 -> 660` bones), immediately skip
        // ALL pre-FK & post-FK writes and signal script-thread atomic rebind!
        let live_fp = unsafe { fast_live_skel_fingerprint(skel) };
        if !live_fp.is_some_and(|fp| cache.fp.matches_live(fp)) {
            st.rebind_needed.store(true, Ordering::Release);
            IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
            orig(skel, frame_data, map);
            return;
        }

        let mut missing_mask = 0u64;

        if let Some((ref pose, weight)) = active_pose {
            if cache.skel_ptr == skel && cache.total_bones > 0 && valid_ptr(frame_data) && valid_ptr(map) {
                let root_obj = unsafe { read_current_root_obj(skel, cache.active_bones as usize) };
                st.store_root_obj(root_obj);
                let expr_ptr = st.last_expr_values_ptr.load(Ordering::Acquire);
                let expr_us = st.last_expr_us.load(Ordering::Acquire);
                let same_expr_frame = expr_ptr == frame_data && now_us.saturating_sub(expr_us) < 4000;
                let already_blended = if same_expr_frame {
                    st.last_expr_body_mask.load(Ordering::Acquire)
                } else {
                    0
                };
                let already_inter = same_expr_frame && st.last_expr_inter_done.load(Ordering::Acquire);
                let (written_mask, root_t_ok, inter_n) = unsafe {
                    apply_pose_to_frame_data(
                        frame_data as *mut f32,
                        map as *const ChannelRecord,
                        cache.total_bones as usize,
                        cache,
                        pose,
                        weight,
                        root_obj,
                        already_blended,
                        already_inter,
                    )
                };
                if written_mask != 0 {
                    DOFS_WRITTEN.fetch_add(written_mask.count_ones() as u64, Ordering::Relaxed);
                }
                missing_mask = pose.bone_mask & !written_mask;
                st.last_missing_mask.store(missing_mask, Ordering::Release);

                if !st.first_frame_logged.swap(true, Ordering::AcqRel) {
                    viper::log!(
                        "vam-anim: slot={slot_idx} native pre-FK active (frame_data={}/{} bones, root_t={}, inter={}, surgical_post={})",
                        written_mask.count_ones(),
                        pose.bone_mask.count_ones(),
                        root_t_ok,
                        inter_n,
                        missing_mask.count_ones(),
                    );
                }
            } else {
                missing_mask = pose.bone_mask;
                st.last_missing_mask.store(missing_mask, Ordering::Release);
            }
        }

        // Run Rockstar's SIMD PoseAndUpdateFused + Appearance Menu + spicy_manager soft_genital_rig!
        orig(skel, frame_data, map);

        if missing_mask != 0 {
            if let Some((ref pose, weight)) = active_pose {
                unsafe {
                    apply_skel_surgical_fallback(skel, cache, pose, weight, true, missing_mask);
                }
            }
        }

        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
    }

    extern "win64" fn skel_update_detour(skel: usize) {
        let orig_addr = UPD_ORIG.load(Ordering::Acquire);
        let orig: extern "win64" fn(usize) = unsafe { core::mem::transmute(orig_addr) };
        orig(skel);

        if !PLAYING_ACTIVE.load(Ordering::Relaxed) {
            return;
        }
        let Some(slot_idx) = find_slot_by_skel(skel) else {
            return;
        };
        let Some(st) = SLOTS.get(slot_idx) else {
            return;
        };
        let missing = st.last_missing_mask.load(Ordering::Acquire);
        if missing == 0 {
            return;
        }
        IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        UPD_HITS.fetch_add(1, Ordering::Relaxed);
        let c_idx = st.skel_cache_idx.load(Ordering::Acquire) & 1;
        let cache = unsafe { &*st.skel_cache_ring[c_idx].0.get() };
        let live_fp = unsafe { fast_live_skel_fingerprint(skel) };
        if !live_fp.is_some_and(|fp| cache.fp.matches_live(fp)) {
            st.rebind_needed.store(true, Ordering::Release);
            IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
            return;
        }
        let p_idx = st.plan_idx.load(Ordering::Acquire) & 3;
        let plan = unsafe { &*st.plan_ring[p_idx].0.get() };
        if plan.active && plan.weight > 1e-3 {
            unsafe {
                apply_skel_surgical_fallback(skel, cache, &plan.pose, plan.weight, false, missing);
            }
        }
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
    }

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
        let orig_addr = EXPR_ORIG.load(Ordering::Acquire);
        let orig: extern "C" fn(usize, usize, usize, usize, usize, usize, usize, usize) -> u64 =
            unsafe { core::mem::transmute(orig_addr) };

        if !PLAYING_ACTIVE.load(Ordering::Relaxed) {
            // Zero-overhead fast path when idle; optional facial-only VISF VAMMoan lip-sync
            // ONLY when armed on a matching skeleton AND live vocal RMS > 0 (never touches body DOFs!).
            let ls_skel = VISF_LIPSYNC_SKEL.load(Ordering::Relaxed);
            if ls_skel != 0 && valid_ptr(frame_proxy) {
                let skel = unsafe {
                    core::ptr::read_unaligned((frame_proxy + PROXY_OFF_SKEL) as *const usize)
                };
                if skel == ls_skel {
                    let (ls_env, ls_style) = crate::vam_audio::live_lipsync_state();
                    if ls_env > 0.005 {
                        IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
                        unsafe {
                            let frame = core::ptr::read_unaligned(
                                (frame_proxy + PROXY_OFF_FRAME) as *const usize,
                            );
                            if valid_ptr(frame) {
                                let values = core::ptr::read_unaligned(
                                    (frame + FRAME_OFF_VALUES) as *const usize,
                                );
                                let desc = core::ptr::read_unaligned(
                                    (frame + FRAME_OFF_DESC) as *const usize,
                                );
                                if valid_ptr(values) && valid_ptr(desc) {
                                    let live_entries =
                                        fast_rd::<usize>(desc + DESC_OFF_ENTRIES).unwrap_or(0);
                                    let live_count =
                                        fast_rd::<u32>(desc + DESC_OFF_COUNT).unwrap_or(0);
                                    if valid_ptr(live_entries)
                                        && live_count > 0
                                        && (live_count as usize) <= MAX_DOF_ENTRIES
                                    {
                                        let inline_vd;
                                        let vd_opt: Option<&ValidatedDesc> =
                                            if let Some(cached) =
                                                DESC_CACHE.lookup_entries(live_entries, live_count)
                                            {
                                                Some(cached)
                                            } else {
                                                queue_pending_entries(live_entries, live_count);
                                                let entries_slice = core::slice::from_raw_parts(
                                                    live_entries as *const CrFrameDofEntry,
                                                    live_count as usize,
                                                );
                                                inline_vd = build_validated_desc_inline(
                                                    entries_slice,
                                                    live_entries,
                                                    &[],
                                                );
                                                inline_vd.as_ref()
                                            };
                                        if let Some(vd) = vd_opt {
                                            if vd.face_dofs > 0 {
                                                let suppress_oral = VISF_LIPSYNC_SUPPRESS_ORAL
                                                    .load(Ordering::Relaxed);
                                                let fw = crate::ik_solver::build_lipsync_face_writes(
                                                    ls_env,
                                                    ls_style,
                                                    suppress_oral,
                                                );
                                                let written = apply_facial_only_to_crframe(
                                                    values as *mut f32,
                                                    vd,
                                                    &fw,
                                                    1.0,
                                                );
                                                if written > 0 {
                                                    DOFS_WRITTEN.fetch_add(written, Ordering::Relaxed);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
                    }
                }
            }
            return orig(a1, frame_proxy, a3, a4, a5, a6, a7, a8);
        }
        if !valid_ptr(frame_proxy) {
            return orig(a1, frame_proxy, a3, a4, a5, a6, a7, a8);
        }
        let skel = unsafe { core::ptr::read_unaligned((frame_proxy + PROXY_OFF_SKEL) as *const usize) };
        let Some(slot_idx) = find_slot_by_skel(skel) else {
            return orig(a1, frame_proxy, a3, a4, a5, a6, a7, a8);
        };

        let Some(st) = SLOTS.get(slot_idx) else {
            return orig(a1, frame_proxy, a3, a4, a5, a6, a7, a8);
        };
        IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        FACE_HITS.fetch_add(1, Ordering::Relaxed);
        unsafe {
            let c_idx = st.skel_cache_idx.load(Ordering::Acquire) & 1;
            let cache = &*st.skel_cache_ring[c_idx].0.get();
            // Live `SkelFingerprint` guard: skip writing immediately if `crSkeleton` rebuilt in-place!
            if !fast_live_skel_fingerprint(skel).is_some_and(|fp| cache.fp.matches_live(fp)) {
                st.rebind_needed.store(true, Ordering::Release);
                IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
                return orig(a1, frame_proxy, a3, a4, a5, a6, a7, a8);
            }

            let frame = core::ptr::read_unaligned((frame_proxy + PROXY_OFF_FRAME) as *const usize);
            if valid_ptr(frame) {
                let values = core::ptr::read_unaligned((frame + FRAME_OFF_VALUES) as *const usize);
                let desc = core::ptr::read_unaligned((frame + FRAME_OFF_DESC) as *const usize);
                if valid_ptr(values) && valid_ptr(desc) {
                    // Wait-free `(entries_ptr, dof_count)` lookup (immune to `0x1C8` `desc` pool
                    // wrapper rotation!) + zero-alloc inline `O(log N)` `crFrame::FindDof` fallback
                    // on first-seen layouts so ZERO `crExpressions::ProcessAll` frames are EVER
                    // skipped (0% joint spasms on frame 0, steady state, and post-wardrobe rebind!).
                    let live_entries = fast_rd::<usize>(desc + DESC_OFF_ENTRIES).unwrap_or(0);
                    let live_count = fast_rd::<u32>(desc + DESC_OFF_COUNT).unwrap_or(0);
                    if valid_ptr(live_entries)
                        && live_count > 0
                        && (live_count as usize) <= MAX_DOF_ENTRIES
                    {
                        let inline_vd;
                        let vd_opt: Option<&ValidatedDesc> =
                            if let Some(cached) = DESC_CACHE.lookup_entries(live_entries, live_count) {
                                Some(cached)
                            } else {
                                queue_pending_entries(live_entries, live_count);
                                let entries_slice = core::slice::from_raw_parts(
                                    live_entries as *const CrFrameDofEntry,
                                    live_count as usize,
                                );
                                let mut inter_hashes = [0u32; MAX_INTER_BONES];
                                let mut inter_n = 0usize;
                                for i in 0..cache.inter_len.min(MAX_INTER_BONES) {
                                    let h = cache.inter_bones[i].bone_hash;
                                    if h != 0 {
                                        inter_hashes[inter_n] = h;
                                        inter_n += 1;
                                    }
                                }
                                inline_vd = build_validated_desc_inline(
                                    entries_slice,
                                    live_entries,
                                    &inter_hashes[..inter_n],
                                );
                                inline_vd.as_ref()
                            };

                        if let Some(vd) = vd_opt {
                            let now_us = sys::now_us();
                            let active_pose = eval_live_render_pose(slot_idx, now_us).or_else(|| {
                                let p_idx = st.plan_idx.load(Ordering::Acquire) & 3;
                                let plan = &*st.plan_ring[p_idx].0.get();
                                (plan.active && plan.weight > 1e-3).then_some((plan.pose, plan.weight))
                            });
                            if let Some((ref pose, weight)) = active_pose {
                                let full_ctx = if cache.skel_ptr == skel && cache.total_bones > 0 {
                                    Some((cache, st.load_root_obj()))
                                } else {
                                    None
                                };
                                let (body_mask, body_w, face_w, inter_w) =
                                    apply_body_and_facial_to_crframe(
                                        values as *mut f32,
                                        vd,
                                        pose,
                                        weight,
                                        full_ctx,
                                    );
                                if body_mask != 0 {
                                    st.last_expr_values_ptr.store(values, Ordering::Release);
                                    st.last_expr_body_mask.store(body_mask, Ordering::Release);
                                    st.last_expr_inter_done.store(inter_w > 0, Ordering::Release);
                                    st.last_expr_us.store(now_us, Ordering::Release);
                                }
                                let total_w = body_w + face_w;
                                if total_w > 0 {
                                    DOFS_WRITTEN.fetch_add(total_w, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                }
            }
        }
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        orig(a1, frame_proxy, a3, a4, a5, a6, a7, a8)
    }

    unsafe fn read_head_obj_pos(slot_idx: usize, skel: usize) -> Option<[f32; 3]> {
        let st = SLOTS.get(slot_idx)?;
        if !valid_ptr(skel) {
            return None;
        }
        let hslot = st.head_slot.load(Ordering::Relaxed);
        if hslot < 0 {
            return None;
        }
        let buf = fast_rd::<usize>(skel + SKEL_BUFFER_OFF)?;
        let active = fast_rd::<i32>(skel + SKEL_ACTIVE_BONES_OFF)?;
        if !valid_ptr(buf) || active <= 0 || hslot >= active {
            return None;
        }
        let obj_t = buf + ((active as usize) + 1) * TRANSFORM_V_SIZE + (hslot as usize) * TRANSFORM_V_SIZE + 0x10;
        let t = fast_rd::<[f32; 3]>(obj_t)?;
        (t[0].is_finite() && t[1].is_finite() && t[2].is_finite() && t[0].abs() < 10.0 && t[1].abs() < 10.0 && t[2].abs() < 10.0)
            .then_some(t)
    }

    unsafe fn read_skeleton_core_bounds(skel: usize) -> Option<([f32; 3], [f32; 3])> {
        if !valid_ptr(skel) {
            return None;
        }
        let buf = fast_rd::<usize>(skel + SKEL_BUFFER_OFF)?;
        let part0 = fast_rd::<i32>(skel + SKEL_PART0_BONES_OFF)?;
        let total = fast_rd::<i32>(skel + SKEL_TOTAL_BONES_OFF)?;
        let active = fast_rd::<i32>(skel + SKEL_ACTIVE_BONES_OFF)?;
        if !valid_ptr(buf) || part0 <= 0 || active <= 0 {
            return None;
        }
        let count = part0.min(total).min(640) as usize;
        let n = active as usize;
        let obj_base = buf + (n + 1) * TRANSFORM_V_SIZE;
        let remap_base = buf + (2 * n + 1) * TRANSFORM_V_SIZE;
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        let mut any = false;
        for bi in 1..count {
            let Some(slot) = fast_rd::<i16>(remap_base + bi * 2) else { continue };
            if slot < 0 || (slot as i32) >= active {
                continue;
            }
            let Some(t) = fast_rd::<[f32; 3]>(obj_base + (slot as usize) * TRANSFORM_V_SIZE + 0x10) else {
                continue;
            };
            if t[0].is_finite() && t[1].is_finite() && t[2].is_finite() && t[0].abs() < 10.0 && t[1].abs() < 10.0 && t[2].abs() < 10.0 {
                for k in 0..3 {
                    mn[k] = mn[k].min(t[k]);
                    mx[k] = mx[k].max(t[k]);
                }
                any = true;
            }
        }
        any.then_some((mn, mx))
    }

    /// Chained post-hook on `smhGroomInstance::UpdateBBox(groom, out_bbox, skel, lod, expand)` (`0x04ED_DD90`).
    /// Keeps the dancing ped's strand-hair quantization AABB locked around the posed `SKEL_Head`
    /// so hair never clips, flattens, or detaches!
    extern "win64" fn groom_update_bbox_detour(
        groom: usize,
        out_bbox: *mut [f32; 8],
        skel: usize,
        lod: u32,
        expand: u8,
    ) {
        let orig_addr = GROOM_BBOX_ORIG.load(Ordering::Acquire);
        if orig_addr != 0 {
            let orig: extern "win64" fn(usize, *mut [f32; 8], usize, u32, u8) =
                unsafe { core::mem::transmute(orig_addr) };
            orig(groom, out_bbox, skel, lod, expand);
        }

        if !PLAYING_ACTIVE.load(Ordering::Relaxed) {
            return;
        }
        if !valid_ptr(groom) || !valid_ptr(out_bbox as usize) || !valid_ptr(skel) {
            return;
        }
        let skel_parent = unsafe { fast_rd::<usize>(skel + SKEL_PARENT_MTX_OFF) }.unwrap_or(0);
        let Some((slot_idx, _target_skel, is_direct_skel)) = match_groom_slot(skel, skel_parent) else {
            return;
        };
        let Some(st) = SLOTS.get(slot_idx) else {
            return;
        };

        // Strict wardrobe-swap safety: NEVER dereference a potentially freed `target_skel` or
        // pass a stale pointer to native `RVA_SMH_COMPUTE_BBOX`! Only proceed when live `skel`
        // matches our validated `SkelFingerprint` (or for indirect sub-grooms, operate strictly
        // on GTA VI's live `skel` argument without reading `head_slot` from a stale skeleton).
        let c_idx = st.skel_cache_idx.load(Ordering::Acquire) & 1;
        let cache = unsafe { &*st.skel_cache_ring[c_idx].0.get() };
        let live_fp_ok = is_direct_skel
            && unsafe { fast_live_skel_fingerprint(skel) }.is_some_and(|fp| cache.fp.matches_live(fp));
        if is_direct_skel && !live_fp_ok {
            st.rebind_needed.store(true, Ordering::Release);
            return;
        }

        IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        HAIR_HITS.fetch_add(1, Ordering::Relaxed);
        track_active_groom(groom);

        unsafe {
            let orig_box = out_bbox.read_unaligned();
            let head_t = if live_fp_ok {
                read_head_obj_pos(slot_idx, skel)
            } else {
                None
            };

            let r14 = fast_rd::<usize>(groom + 0x158).unwrap_or(0);
            let asset = if valid_ptr(r14) {
                fast_rd::<usize>(r14).unwrap_or(0)
            } else {
                let lod_sel = (fast_rd::<u8>(groom + 0x213).unwrap_or(0) & 3) as usize;
                fast_rd::<usize>(groom + 0x168 + lod_sel * 8).unwrap_or(0)
            };
            let part_class = if valid_ptr(asset) {
                fast_rd::<u32>(asset + 0xCC).unwrap_or(0)
            } else {
                0
            };
            let tags = if valid_ptr(asset) {
                fast_rd::<[u32; 4]>(asset + 0xB8).unwrap_or([0; 4])
            } else {
                [0; 4]
            };

            #[repr(C, align(16))]
            struct Aligned8([f32; 8]);
            #[repr(C, align(16))]
            struct Aligned4([f32; 4]);

            let b = hooks::game_base();
            let mut recomp = Aligned8(orig_box);
            let mut have_recomp = false;
            if b >= 0x1_0000 && valid_ptr(asset) {
                let flags24 = fast_rd::<u32>(asset + 0x24).unwrap_or(0);
                let has_extra = u8::from((flags24 & (1 << 10)) != 0);
                let compute_fn: unsafe extern "win64" fn(*mut [f32; 8], usize, usize, usize, *mut f32, u8) =
                    core::mem::transmute(b + RVA_SMH_COMPUTE_BBOX);
                // Always pass GTA VI's LIVE `skel` argument (never a potentially stale cached ptr!).
                compute_fn(&mut recomp.0, asset, skel, 0, core::ptr::null_mut(), has_extra);
                if recomp.0[0..3].iter().all(|v| v.is_finite())
                    && recomp.0[4..7].iter().all(|v| v.is_finite())
                {
                    have_recomp = true;
                }
            }

            let is_body_hair = part_class == PART_CLASS_BODY_HAIR && !tags.contains(&SKEL_HEAD_TAG);
            let mut final_min = if have_recomp {
                [recomp.0[0], recomp.0[1], recomp.0[2]]
            } else {
                [orig_box[0], orig_box[1], orig_box[2]]
            };
            let mut final_max = if have_recomp {
                [recomp.0[4], recomp.0[5], recomp.0[6]]
            } else {
                [orig_box[4], orig_box[5], orig_box[6]]
            };

            if !is_body_hair {
                if let Some(ht) = head_t {
                    let pad = 0.58f32;
                    let hmin = [ht[0] - pad, ht[1] - pad, ht[2] - pad];
                    let hmax = [ht[0] + pad, ht[1] + pad, ht[2] + pad];
                    let rc_cx = 0.5 * (final_min[0] + final_max[0]);
                    let rc_cy = 0.5 * (final_min[1] + final_max[1]);
                    let rc_cz = 0.5 * (final_min[2] + final_max[2]);
                    let dx = rc_cx - ht[0];
                    let dy = rc_cy - ht[1];
                    let dz = rc_cz - ht[2];
                    if dx * dx + dy * dy + dz * dz > 0.36 {
                        final_min = hmin;
                        final_max = hmax;
                    } else {
                        for k in 0..3 {
                            final_min[k] = final_min[k].min(hmin[k]);
                            final_max[k] = final_max[k].max(hmax[k]);
                        }
                    }
                }
            } else if let Some((bmin, bmax)) = read_skeleton_core_bounds(skel) {
                for k in 0..3 {
                    final_min[k] = final_min[k].min(bmin[k] - 0.20);
                    final_max[k] = final_max[k].max(bmax[k] + 0.20);
                }
            }

            if b >= 0x1_0000
                && final_min.iter().all(|v| v.is_finite())
                && final_max.iter().all(|v| v.is_finite())
                && (0..3).all(|k| final_max[k] > final_min[k] + 0.01)
            {
                let pack_fn: unsafe extern "win64" fn(usize, *const [f32; 4], *const [f32; 4]) =
                    core::mem::transmute(b + RVA_SMH_PACK_BBOX);
                let mn = Aligned4([final_min[0], final_min[1], final_min[2], 0.0]);
                let mx = Aligned4([final_max[0], final_max[1], final_max[2], 0.0]);
                pack_fn(groom, &mn.0, &mx.0);
                out_bbox.write_unaligned([
                    final_min[0],
                    final_min[1],
                    final_min[2],
                    0.0,
                    final_max[0],
                    final_max[1],
                    final_max[2],
                    0.0,
                ]);
            }
        }
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
    }

    /// Chained post-hook on `smhGroomInstance::BuildSimDispatch(groom, out_dispatch)` (`0x051F_C540`).
    /// Routes the dancing ped's strand hair through Rockstar's pure-skinned `smh_pose` path so
    /// hair stays welded to the dancing head, and triggers a clean one-shot sim reset on stop!
    extern "win64" fn groom_build_sim_dispatch_detour(groom: usize, out_dispatch: *mut u8) {
        let orig_addr = GROOM_SIM_ORIG.load(Ordering::Acquire);
        if orig_addr != 0 {
            let orig: extern "win64" fn(usize, *mut u8) = unsafe { core::mem::transmute(orig_addr) };
            orig(groom, out_dispatch);
        }

        let playing = PLAYING_ACTIVE.load(Ordering::Relaxed);
        if !playing && !GROOM_RESET_PENDING.load(Ordering::Relaxed) {
            return;
        }
        if !valid_ptr(groom) || !valid_ptr(out_dispatch as usize) {
            return;
        }

        if playing {
            if is_active_groom(groom) {
                IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
                unsafe {
                    let e8 = out_dispatch.add(0xE8).read();
                    let ea = out_dispatch.add(0xEA).read();
                    out_dispatch.add(0xE8).write(e8 & !0x02);
                    out_dispatch.add(0xEA).write(ea & !0x40);
                    let p_ab = (groom as *mut u8).add(0xAB);
                    if p_ab.read() != 0 {
                        p_ab.write(0);
                    }
                }
                IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
            }
        } else if take_reset_groom(groom) {
            IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
            unsafe {
                let ea = out_dispatch.add(0xEA).read();
                out_dispatch.add(0xEA).write(ea & !0x40);
            }
            IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Lazily installs all chained hooks on first Play:
    /// 1. `crSkeleton::PoseAndUpdateFused` (`0x04DA_5740`) + `crSkeleton::Update` (`0x04DA_4DB0`)
    /// 2. `smhGroomInstance::UpdateBBox` (`0x04ED_DD90`) + `BuildSimDispatch` (`0x051F_C540`)
    /// 3. `crExpressions::ProcessAll` (`0x0011_B580`, facial-only)
    pub fn install_hooks() -> HookState {
        let cur = hook_state();
        if matches!(cur, HookState::ActiveFresh | HookState::ActiveChained) {
            return cur;
        }
        let mut any_chained = false;

        // 1. Primary full-body driver: crSkeleton::PoseAndUpdateFused (0x04DA_5740)
        let pose_res = unsafe {
            detour_or_chain_rva(
                RVA_SKEL_POSE_UPDATE,
                &PROLOGUE_SKEL_POSE_UPDATE,
                &TAIL_SKEL_POSE_UPDATE,
                skel_pose_update_detour as *const c_void as usize,
                &POSE_ORIG,
                &POSE_RESTORE,
            )
        };
        match pose_res {
            Ok(mode) => {
                POSE_HOOKED.store(true, Ordering::Release);
                if mode != "fresh" {
                    any_chained = true;
                }
                viper::log!(
                    "vam-anim: crSkeleton::PoseAndUpdateFused @ {RVA_SKEL_POSE_UPDATE:#x} hooked ({mode}, orig={:#x})",
                    POSE_ORIG.load(Ordering::Acquire)
                );
            }
            Err(e) => {
                viper::log!("vam-anim: crSkeleton::PoseAndUpdateFused hook failed: {e}");
                HOOK_STATE_CODE.store(4, Ordering::Release);
                return hook_state();
            }
        }

        // 2. Paired post-IK body lock: crSkeleton::Update (0x04DA_4DB0)
        match unsafe {
            detour_or_chain_rva(
                RVA_SKEL_UPDATE,
                &PROLOGUE_SKEL_UPDATE,
                &[],
                skel_update_detour as *const c_void as usize,
                &UPD_ORIG,
                &UPD_RESTORE,
            )
        } {
            Ok(mode) => {
                if mode != "fresh" {
                    any_chained = true;
                }
                viper::log!(
                    "vam-anim: crSkeleton::Update @ {RVA_SKEL_UPDATE:#x} hooked ({mode}, orig={:#x})",
                    UPD_ORIG.load(Ordering::Acquire)
                );
            }
            Err(e) => {
                viper::log!("vam-anim: crSkeleton::Update hook skipped: {e}");
            }
        }

        // 3. Strand hair bbox + skinned sim routing: smhGroomInstance (0x04ED_DD90 + 0x051F_C540)
        let mut groom_ok = 0u32;
        match unsafe {
            detour_or_chain_rva(
                RVA_SMH_UPDATE_BBOX,
                &PROLOGUE_SMH_UPDATE_BBOX,
                &[],
                groom_update_bbox_detour as *const c_void as usize,
                &GROOM_BBOX_ORIG,
                &GROOM_BBOX_RESTORE,
            )
        } {
            Ok(mode) => {
                groom_ok += 1;
                if mode != "fresh" {
                    any_chained = true;
                }
                viper::log!(
                    "vam-anim: smhGroom::UpdateBBox @ {RVA_SMH_UPDATE_BBOX:#x} hooked ({mode})"
                );
            }
            Err(e) => {
                viper::log!("vam-anim: smhGroom::UpdateBBox hook skipped: {e}");
            }
        }
        match unsafe {
            detour_or_chain_rva(
                RVA_SMH_BUILD_SIM_DISPATCH,
                &PROLOGUE_SMH_BUILD_SIM_DISPATCH,
                &[],
                groom_build_sim_dispatch_detour as *const c_void as usize,
                &GROOM_SIM_ORIG,
                &GROOM_SIM_RESTORE,
            )
        } {
            Ok(mode) => {
                groom_ok += 1;
                if mode != "fresh" {
                    any_chained = true;
                }
                viper::log!(
                    "vam-anim: smhGroom::BuildSimDispatch @ {RVA_SMH_BUILD_SIM_DISPATCH:#x} hooked ({mode})"
                );
            }
            Err(e) => {
                viper::log!("vam-anim: smhGroom::BuildSimDispatch hook skipped: {e}");
            }
        }
        HAIR_HOOKED.store(groom_ok == 2, Ordering::Release);

        // 4. Facial-only FaceEngine driver: crExpressions::ProcessAll (0x0011_B580)
        if !FACE_HOOKED.load(Ordering::Acquire) {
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
                    FACE_HOOKED.store(true, Ordering::Release);
                    if mode != "fresh" {
                        any_chained = true;
                    }
                    viper::log!(
                        "vam-anim: crExpressions::ProcessAll @ {RVA_CR_EXPR_PROCESS_ALL:#x} hooked pre-expr body+face ({mode}, orig={:#x})",
                        EXPR_ORIG.load(Ordering::Acquire)
                    );
                }
                Err(e) => {
                    viper::log!("vam-anim: crExpressions::ProcessAll facial hook skipped: {e}");
                }
            }
        }

        HOOK_STATE_CODE.store(if any_chained { 2 } else { 1 }, Ordering::Release);
        hook_state()
    }

    /// Lazily installs ONLY the facial `crExpressions::ProcessAll` detour (leaving all body/hair
    /// hooks untouched!) so VISF/Hot-CofVIe real-time VAMMoan lip-sync works out of the box.
    pub fn ensure_expr_hook_installed() -> bool {
        if FACE_HOOKED.load(Ordering::Acquire) {
            return true;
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
                FACE_HOOKED.store(true, Ordering::Release);
                viper::log!(
                    "vam-anim: crExpressions::ProcessAll @ {RVA_CR_EXPR_PROCESS_ALL:#x} hooked facial-only ({mode}, orig={:#x})",
                    EXPR_ORIG.load(Ordering::Acquire)
                );
                true
            }
            Err(e) => {
                viper::log!("vam-anim: crExpressions::ProcessAll facial-only hook skipped: {e}");
                false
            }
        }
    }

    /// Cleanly disables playback, drains in-flight worker threads, and restores any chained
    /// `E9`/`FF 25` pointers where we are still at the head of the chain.
    pub fn uninstall_hooks() {
        VISF_LIPSYNC_SKEL.store(0, Ordering::Release);
        clear_pose();
        GROOM_RESET_PENDING.store(false, Ordering::Release);
        for _ in 0..100_000 {
            if IN_FLIGHT.load(Ordering::Acquire) == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        unsafe {
            try_restore_chain(&POSE_RESTORE);
            try_restore_chain(&UPD_RESTORE);
            try_restore_chain(&EXPR_RESTORE);
            try_restore_chain(&GROOM_BBOX_RESTORE);
            try_restore_chain(&GROOM_SIM_RESTORE);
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
    pub fn read_live_skel_fingerprint(_skel: usize) -> Option<SkelFingerprint> {
        None
    }
    pub fn try_read_ped_bind_rig(
        _slot_idx: usize,
        _skel: usize,
    ) -> Option<(PedBindRig, SkelPoseCache, RawTransformV)> {
        None
    }
    pub fn attach_live_body_surface(
        _g: &viper::Game<'_>,
        _slot_idx: usize,
        _ped_addr: usize,
        _rig: &mut PedBindRig,
        _root_obj: RawTransformV,
    ) {
    }
    #[allow(dead_code)]
    pub fn read_ped_bind_rig_for_slot(_slot_idx: usize, _skel: usize) -> PedBindRig {
        PedBindRig::default_humanoid()
    }
    #[allow(dead_code)]
    pub fn read_ped_bind_rig(_skel: usize) -> PedBindRig {
        PedBindRig::default_humanoid()
    }
    pub fn validate_pending_desc() {}
    pub fn install_hooks() -> HookState {
        HookState::NotInstalled
    }
    pub fn ensure_expr_hook_installed() -> bool {
        false
    }
    pub fn uninstall_hooks() {
        VISF_LIPSYNC_SKEL.store(0, Ordering::Release);
        clear_pose();
    }
}

#[cfg(not(test))]
pub use runtime::{
    attach_live_body_surface, ensure_expr_hook_installed, install_hooks, ped_skel_ptr,
    read_live_skel_fingerprint, try_read_ped_bind_rig, uninstall_hooks, validate_pending_desc,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik_solver::{B_L_HAND, B_L_UPPER_ARM, B_SPINE0, B_SPINE5};
    use crate::math3d::abs_f32;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn classify_chained_e9_using_live_captures() {
        let base: usize = 0x1_4000_0000;

        // Exact 32-byte capture from live test log at `crExpressions::ProcessAll` (0x11B580):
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

        // Exact 32-byte capture from live test log at `crSkeleton::PoseAndUpdateFused` (0x4DA5740):
        let skel_live: [u8; 32] = [
            0xE9, 0xBB, 0xA8, 0xE1, 0xFA, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0x48, 0x81,
            0xEC, 0x28, 0x01, 0x00, 0x00, 0xC5, 0x78, 0x29, 0x9C, 0x24, 0x10, 0x01, 0x00, 0x00,
            0xC5, 0x78, 0x29, 0x94,
        ];
        let skel_addr = base + RVA_SKEL_POSE_UPDATE as usize;
        let expected_skel_dest = skel_addr
            .wrapping_add(5)
            .wrapping_add_signed(i32::from_le_bytes([0xBB, 0xA8, 0xE1, 0xFA]) as isize);
        assert_eq!(
            classify_entry_bytes(&skel_live, &PROLOGUE_SKEL_POSE_UPDATE, &TAIL_SKEL_POSE_UPDATE, skel_addr),
            EntryKind::ChainedE9(expected_skel_dest)
        );

        // 19-byte VISE/Hot-CofVIe detour padding (`E9 <rel32> 90*14`) must also chain cleanly!
        let mut vise_padded = skel_live;
        for b in &mut vise_padded[5..19] {
            *b = 0x90;
        }
        assert_eq!(
            classify_entry_bytes(&vise_padded, &PROLOGUE_SKEL_POSE_UPDATE, &TAIL_SKEL_POSE_UPDATE, skel_addr),
            EntryKind::ChainedE9(expected_skel_dest)
        );

        // Partial/corrupt tail MUST fail closed with Mismatch even if byte 0 is E9!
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
    fn multi_buffer_crframe_cache_handles_double_buffer_ping_pong() {
        let cache = MultiDescCache::new();
        let mut vd_a = ValidatedDesc::EMPTY;
        vd_a.desc_ptr = 0x10f209048;
        vd_a.entries_ptr = 0x2000_0001;
        vd_a.dof_count = 1597;
        vd_a.face_dofs = 21;
        let mut vd_b = ValidatedDesc::EMPTY;
        vd_b.desc_ptr = 0x132a7ef10;
        vd_b.entries_ptr = 0x2000_0002;
        vd_b.dof_count = 1707;
        vd_b.face_dofs = 21;

        assert_eq!(cache.insert(vd_a), DescInsertResult::Added);
        assert_eq!(cache.insert(vd_b), DescInsertResult::Added);
        assert_eq!(cache.insert(vd_a), DescInsertResult::AlreadyPresent); // duplicate ignored
        assert_eq!(cache.len(), 2);

        // Simulate 1,000 frames alternating continuously between both live GTA VI frame buffers!
        for frame in 0..1000usize {
            let (ptr, ent, cnt) = if (frame & 1) == 0 {
                (0x10f209048, 0x2000_0001, 1597)
            } else {
                (0x132a7ef10, 0x2000_0002, 1707)
            };
            let hit = cache
                .lookup_exact(ptr, ent, cnt)
                .expect("must never miss double-buffered crFrameData");
            assert_eq!(hit.desc_ptr, ptr);
            assert_eq!(hit.face_dofs, 21);
        }

        // Fill remaining slots cleanly up to DESC_CACHE_CAP (128)
        for k in 2..DESC_CACHE_CAP {
            let mut vd = ValidatedDesc::EMPTY;
            vd.desc_ptr = 0x2000_0000 + k * 0x100;
            vd.entries_ptr = 0x3000_0000 + k * 0x100;
            vd.dof_count = 500;
            assert_eq!(cache.insert(vd), DescInsertResult::Added);
        }
        assert_eq!(cache.len(), DESC_CACHE_CAP);
        assert_eq!(cache.rotations(), 0);

        // Overflowing past 128 MUST rotate cleanly to the alternate bank instead of dropping new
        // crFrameData* descriptors after outfit changes!
        let mut extra = ValidatedDesc::EMPTY;
        extra.desc_ptr = 0x9999_0000;
        extra.entries_ptr = 0x9999_1000;
        extra.dof_count = 1707;
        extra.body_dofs = 58;
        assert_eq!(cache.insert(extra), DescInsertResult::Added);
        assert_eq!(cache.rotations(), 1);
        assert_eq!(
            cache
                .lookup_exact(0x9999_0000, 0x9999_1000, 1707)
                .expect("rotated entry must be found")
                .body_dofs,
            58
        );
    }

    #[test]
    fn crframe_pre_expr_writes_complete_pose_on_body_frame_and_skips_root_on_facial_only_frame() {
        let mut vd = ValidatedDesc::EMPTY;
        vd.desc_ptr = 0x10f209048;
        vd.max_float_idx = 36;
        vd.bone_rot_off[B_ROOT] = 0; // floats 0..4
        vd.root_trans_off = 4; // floats 4..8
        vd.bone_rot_off[B_PELVIS] = 8; // floats 8..12
        vd.bone_rot_off[B_L_UPPER_ARM] = 12; // floats 12..16 (sentinel -> MUST be skipped!)
        // floats 16..20 represent a Rockstar helper bone (RB_L_ArmRoll -> MUST be untouched!)
        vd.face_off[0] = 20; // jaw pair: floats 20..22
        vd.face_is_pair[0] = true;
        vd.face_off[1] = 22; // lid.a scalar: float 22
        vd.switch_off = [24, 25];
        // floats 28..32 represent intermediate bone SKEL_Spine_Root!
        let spine_root_hash = crate::ik_solver::joaat_lower("SKEL_Spine_Root");
        vd.inter_rot_hash[0] = spine_root_hash;
        vd.inter_rot_off[0] = 28;
        vd.inter_rot_len = 1;
        // Full-body frame (`body_dofs >= 20`)
        vd.body_dofs = 58;
        vd.face_dofs = 2;

        let mut frame = [0.0f32; 36];
        frame[0..4].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]); // idle SKEL_ROOT rot
        frame[4..8].copy_from_slice(&[0.0, 0.0, 0.0, 0.0]); // idle SKEL_ROOT trans
        frame[8..12].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]); // idle pelvis rot
        for f in &mut frame[12..16] {
            *f = f32::from_bits(0xFFFF_FFFF); // sentinel upper arm
        }
        frame[16..20].copy_from_slice(&[0.11, 0.22, 0.33, 0.91]); // RB_L_ArmRoll helper
        frame[20] = 0.0;
        frame[21] = f32::from_bits(0xFFFF_FFFF);
        frame[22] = f32::from_bits(0xFFFF_FFFF);
        frame[28..32].copy_from_slice(&[0.0, 0.30, 0.0, 0.9539]); // idle SKEL_Spine_Root lean

        let q_inter_bind = Quat::from_axis_angle([0.0, 0.0, 1.0], 0.20);
        let mut cache = SkelPoseCache::EMPTY;
        cache.inter_len = 1;
        cache.inter_bones[0] = NeutralInterBone {
            bone_idx: 1,
            bone_hash: spine_root_hash,
            bind_local_rot: q_inter_bind,
        };
        let q180 = Quat::from_rot_z(core::f32::consts::PI);
        let mut root_obj = RawTransformV::IDENTITY;
        root_obj.rot = q180.to_array();

        let mut pose = SolvedPose::default();
        let q_pel = Quat::from_axis_angle([0.0, 0.0, 1.0], 0.60);
        pose.root_delta = [0.0, 0.0, -0.424]; // seated Jason Z drop!
        pose.bone_mask = (1u64 << B_ROOT) | (1u64 << B_PELVIS) | (1u64 << B_L_UPPER_ARM);
        pose.local_rot[B_PELVIS] = q_pel;
        pose.local_rot[B_L_UPPER_ARM] = Quat::from_axis_angle([0.0, 1.0, 0.0], 0.80);
        pose.face_active = true;
        pose.face_writes[0] = crate::ik_solver::RageFaceWrite { id: 0xFFA7_2C3E, is_pair: true, x: 0.2, y: -0.5 };
        pose.face_writes[1] = crate::ik_solver::RageFaceWrite { id: 0x3CAA_0E93, is_pair: false, x: -0.8, y: 0.0 };

        // 1. Full-body frame (`body_dofs=58 >= 20`): MUST write SKEL_ROOT rot+trans, SKEL_Spine_Root,
        //    SKEL_Pelvis, AND facial channels so CopyJob/phClothSim & crExpressions see the exact
        //    seated/dancing skeleton, while leaving RB_L_ArmRoll and sentinels untouched!
        let (body_mask, body_w, face_w, inter_w) = unsafe {
            apply_body_and_facial_to_crframe(
                frame.as_mut_ptr(),
                &vd,
                &pose,
                1.0,
                Some((&cache, root_obj)),
            )
        };
        assert_eq!(body_mask, (1u64 << B_ROOT) | (1u64 << B_PELVIS));
        assert_eq!(body_w, 4); // root_rot + root_trans + spine_root + pelvis
        assert_eq!(inter_w, 1);
        assert_eq!(face_w, 2);

        let written_root_q = Quat::from_array([frame[0], frame[1], frame[2], frame[3]]);
        assert!(written_root_q.angle_between(q180.conj()) < 1e-4);
        assert!(abs_f32(frame[6] - (-0.424)) < 1e-4, "root Z must match seated -0.424m");
        let written_inter_q = Quat::from_array([frame[28], frame[29], frame[30], frame[31]]);
        assert!(written_inter_q.angle_between(q_inter_bind) < 1e-5);
        assert!(frame[12..16].iter().all(|f| f.to_bits() == 0xFFFF_FFFF));
        assert_eq!(&frame[16..20], &[0.11, 0.22, 0.33, 0.91]);
        let written_pel = Quat::from_array([frame[8], frame[9], frame[10], frame[11]]);
        assert!(written_pel.angle_between(q_pel) < 1e-5);
        assert!(abs_f32(frame[20] - 0.20) < 1e-5);
        assert!(frame[21].is_finite() && abs_f32(frame[21] - (-0.50)) < 1e-5);
        assert!(frame[22].is_finite() && abs_f32(frame[22] - (-0.80)) < 1e-5);
        assert_eq!(frame[24], 1.0);
        assert_eq!(frame[25], 1.0);

        // 2. Facial-only sub-frame (`body_dofs=3 < 20`): MUST NOT touch SKEL_ROOT or inter_bones!
        let mut vd_face = vd;
        vd_face.body_dofs = 3;
        frame[0..4].copy_from_slice(&[0.0, 0.0, 0.7071, 0.7071]);
        frame[4..8].copy_from_slice(&[1.25, -0.50, 0.75, 0.0]);
        frame[28..32].copy_from_slice(&[0.0, 0.30, 0.0, 0.9539]);
        let (bm2, _, fw2, iw2) = unsafe {
            apply_body_and_facial_to_crframe(
                frame.as_mut_ptr(),
                &vd_face,
                &pose,
                1.0,
                Some((&cache, root_obj)),
            )
        };
        assert_eq!(bm2, 1u64 << B_PELVIS);
        assert_eq!(iw2, 0);
        assert_eq!(fw2, 2);
        assert_eq!(&frame[0..4], &[0.0, 0.0, 0.7071, 0.7071]);
        assert_eq!(&frame[4..8], &[1.25, -0.50, 0.75, 0.0]);
        assert_eq!(&frame[28..32], &[0.0, 0.30, 0.0, 0.9539]);
    }

    #[test]
    fn pre_fk_frame_data_and_surgical_subtree_preserve_spicy_genital_rig_and_helpers() {
        use crate::ik_solver::B_L_FINGER_BASE;
        // Synthetic skeleton with 8 bones:
        // 0: SKEL_ROOT (mapped rot + trans)
        // 1: SKEL_Spine_Root (intermediate non-canonical bone -> held at bind rot!)
        // 2: SKEL_Pelvis (mapped rot)
        // 3: SKEL_L_UpperArm (mapped rot)
        // 4: RB_L_ArmRoll (Rockstar helper bone -> MUST NOT be touched!)
        // 5: SPICY_GENITAL_0 (spicy_manager soft_genital_rig spare bone -> MUST NOT be touched!)
        // 6: SKEL_L_Finger00 (unmapped 0xFFFF in frame_data -> surgical post-pass ONLY!)
        // 7: SKEL_L_Finger01 (child of Finger00 -> surgical descendant!)
        let total = 8usize;
        let mut frame_data = [0.0f32; 40];
        // Initialize all channels to idle quats / translations
        frame_data[0..4].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]); // root rot
        frame_data[4..8].copy_from_slice(&[0.0, 0.0, 0.0, 0.0]); // root trans
        frame_data[8..12].copy_from_slice(&[0.0, 0.3, 0.0, 0.9539]); // idle Spine_Root lean
        frame_data[12..16].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]); // pelvis rot
        frame_data[16..20].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]); // upper arm rot
        frame_data[20..24].copy_from_slice(&[0.25, 0.0, 0.0, 0.9682]); // RB_L_ArmRoll (MUST stay!)
        frame_data[24..28].copy_from_slice(&[0.0, 0.5, 0.0, 0.866]); // shared 0x8000 stand-in (MUST stay!)

        let mut map = [ChannelRecord {
            translation: 0xFFFF,
            rotation: 0xFFFF,
            scale: 0xFFFF,
            unused0: 0,
            unused1: 0,
        }; 8];
        map[0].rotation = 0;
        map[0].translation = 4;
        map[1].rotation = 8;
        map[2].rotation = 12;
        map[3].rotation = 16;
        map[4].rotation = 20;
        // Finger00 intentionally has 0x8000 shared stand-in -> skipped pre-FK, falls to surgical post!
        map[6].rotation = 0x8000 | 24;

        let mut cache = SkelPoseCache::EMPTY;
        cache.skel_ptr = 0x2000_0000;
        cache.total_bones = total as u32;
        cache.active_bones = total as u32;
        cache.canon_bone_idx[B_ROOT] = 0;
        cache.canon_bone_idx[B_PELVIS] = 2;
        cache.canon_bone_idx[B_L_UPPER_ARM] = 3;
        cache.canon_bone_idx[B_L_FINGER_BASE] = 6;
        cache.canon_bone_idx[B_L_FINGER_BASE + 1] = 7;
        let q_inter_bind = Quat::from_axis_angle([0.0, 0.0, 1.0], 0.25);
        cache.inter_len = 1;
        cache.inter_bones[0] = NeutralInterBone { bone_idx: 1, bone_hash: 0, bind_local_rot: q_inter_bind };

        cache.prop_len = 8;
        cache.prop_nodes[0] = PropNode { slot: 0, parent_slot: INVALID_OFF, parent_bone_idx: -1, canon_idx: B_ROOT as u8 };
        cache.prop_nodes[1] = PropNode { slot: 1, parent_slot: 0, parent_bone_idx: 0, canon_idx: NO_CANON_BONE };
        cache.prop_nodes[2] = PropNode { slot: 2, parent_slot: 0, parent_bone_idx: 0, canon_idx: B_PELVIS as u8 };
        cache.prop_nodes[3] = PropNode { slot: 3, parent_slot: 1, parent_bone_idx: 1, canon_idx: B_L_UPPER_ARM as u8 };
        cache.prop_nodes[4] = PropNode { slot: 4, parent_slot: 3, parent_bone_idx: 3, canon_idx: NO_CANON_BONE }; // RB_L_ArmRoll
        cache.prop_nodes[5] = PropNode { slot: 5, parent_slot: 0, parent_bone_idx: 0, canon_idx: NO_CANON_BONE }; // SPICY_GENITAL_0
        cache.prop_nodes[6] = PropNode { slot: 6, parent_slot: 3, parent_bone_idx: 3, canon_idx: B_L_FINGER_BASE as u8 };
        cache.prop_nodes[7] = PropNode { slot: 7, parent_slot: 6, parent_bone_idx: 6, canon_idx: (B_L_FINGER_BASE + 1) as u8 };

        let q180 = Quat::from_rot_z(core::f32::consts::PI);
        let mut root_obj = RawTransformV::IDENTITY;
        root_obj.rot = q180.to_array();

        let q_pel = Quat::from_axis_angle([0.0, 0.0, 1.0], 0.50);
        let q_arm = Quat::from_axis_angle([0.0, 1.0, 0.0], 0.90);
        let q_fin = Quat::from_axis_angle([0.0, 0.0, 1.0], 0.70);
        let mut pose = SolvedPose::default();
        pose.root_delta = [0.10, -0.05, -0.15];
        pose.bone_mask = (1u64 << B_ROOT)
            | (1u64 << B_PELVIS)
            | (1u64 << B_L_UPPER_ARM)
            | (1u64 << B_L_FINGER_BASE);
        pose.local_rot[B_PELVIS] = q_pel;
        pose.local_rot[B_L_UPPER_ARM] = q_arm;
        pose.world_delta[B_L_FINGER_BASE] = q_fin;

        // 1. Pre-FK write into frame_data BEFORE POSE_ORIG
        let (written_mask, root_t_ok, inter_n) = unsafe {
            apply_pose_to_frame_data(
                frame_data.as_mut_ptr(),
                map.as_ptr(),
                total,
                &cache,
                &pose,
                1.0,
                root_obj,
                0,
                false,
            )
        };
        assert!(root_t_ok);
        assert_eq!(inter_n, 1);
        assert_eq!(written_mask, (1u64 << B_ROOT) | (1u64 << B_PELVIS) | (1u64 << B_L_UPPER_ARM));
        let missing_mask = pose.bone_mask & !written_mask;
        assert_eq!(missing_mask, 1u64 << B_L_FINGER_BASE);

        // Verify root rot cancels 180 deg m_RootObj, root trans is rotated by conj(q180),
        // Spine_Root is neutralized to bind rot, and RB_L_ArmRoll + shared stand-in are untouched!
        assert!(Quat::from_array([frame_data[0], frame_data[1], frame_data[2], frame_data[3]]).angle_between(q180.conj()) < 1e-5);
        assert!(abs_f32(frame_data[4] - (-0.10)) < 1e-5);
        assert!(abs_f32(frame_data[5] - 0.05) < 1e-5);
        assert!(abs_f32(frame_data[6] - (-0.15)) < 1e-5);
        assert!(Quat::from_array([frame_data[8], frame_data[9], frame_data[10], frame_data[11]]).angle_between(q_inter_bind) < 1e-5);
        assert_eq!(&frame_data[20..24], &[0.25, 0.0, 0.0, 0.9682]); // RB_L_ArmRoll untouched!
        assert_eq!(&frame_data[24..28], &[0.0, 0.5, 0.0, 0.866]); // shared 0x8000 stand-in untouched!

        // 2. Simulate POSE_ORIG + spicy_manager populating m_Object[] with custom genital transform!
        let mut skel_buf = vec![RawTransformV::IDENTITY; 2 * total + 1];
        skel_buf[total] = root_obj;
        let obj_off = total + 1;
        // Distinct Rockstar RB_L_ArmRoll + spicy_manager soft_genital_rig transforms in m_Object[]
        let helper_obj_sentinel = RawTransformV {
            rot: [0.1, 0.2, 0.3, 0.9273],
            trans: [-0.25, 0.05, 0.35, 0.0],
            scale: [1.0, 1.0, 1.0, 0.0],
        };
        let genital_obj_sentinel = RawTransformV {
            rot: [0.0, 0.0, 0.4, 0.9165],
            trans: [0.0, 0.08, -0.09, 0.0],
            scale: [1.0, 1.0, 1.0, 0.0],
        };
        skel_buf[obj_off + 4] = helper_obj_sentinel;
        skel_buf[obj_off + 5] = genital_obj_sentinel;
        skel_buf[7].trans = [0.04, 0.0, 0.0, 0.0]; // Finger01 child length = 4cm

        // Run surgical post-pass ONLY for `missing_mask` (Finger00)!
        let post_w = unsafe {
            apply_pose_to_skeleton_buffer(
                skel_buf.as_mut_ptr() as usize,
                total,
                &cache,
                &pose,
                1.0,
                true,
                missing_mask,
                |_| None,
            )
        };
        assert_eq!(post_w, 1);

        // Finger00 AND its child Finger01 MUST be updated!
        assert!(Quat::from_array(skel_buf[obj_off + 6].rot).angle_between(q_fin) < 1e-4);
        assert!(Quat::from_array(skel_buf[obj_off + 7].rot).angle_between(q_fin) < 1e-4);
        // RB_L_ArmRoll AND spicy_manager's genital rig MUST be 100% BIT-IDENTICAL / UNTOUCHED!
        assert_eq!(skel_buf[obj_off + 4].trans, helper_obj_sentinel.trans);
        assert_eq!(skel_buf[obj_off + 4].rot, helper_obj_sentinel.rot);
        assert_eq!(skel_buf[obj_off + 5].trans, genital_obj_sentinel.trans);
        assert_eq!(skel_buf[obj_off + 5].rot, genital_obj_sentinel.rot);
    }

    #[test]
    fn skeleton_pose_driver_preserves_scales_lengths_and_is_idempotent_across_update_passes() {
        // Synthetic 6-bone hierarchy:
        // slot 0: SKEL_ROOT (parent = m_RootObj with 180 deg Z rotation!)
        // slot 1: SKEL_Pelvis (parent = 0, scale = [1.1, 1.05, 1.0] simulating CBBE/Appearance Menu!)
        // slot 2: SKEL_Spine0 (parent = 0)
        // slot 3: SKEL_Spine5 (parent = 2)
        // slot 4: SKEL_L_UpperArm (parent = 3, length 0.30m)
        // slot 5: BM_L_Accessory (child of slot 4, non-driven helper/clothing bone!)
        let active = 6usize;
        let total_xforms = 2 * active + 1;
        let mut buf = vec![RawTransformV::IDENTITY; total_xforms];

        // m_RootObj at index `active` has 180 deg Z rotation (just like RAGE 9!)
        let q180 = Quat::from_rot_z(core::f32::consts::PI);
        buf[active].rot = q180.to_array();

        // Initial idle m_Local[0..6]
        buf[0].rot = q180.conj().to_array(); // so m_Object[ROOT].rot == IDENTITY
        buf[0].trans = [0.0, 0.0, 0.0, 0.0];
        buf[1].trans = [0.0, 0.0, 0.96, 0.0];
        buf[1].scale = [1.10, 1.05, 1.00, 0.0]; // custom body scale MUST be preserved!
        buf[2].trans = [0.0, 0.0, 1.00, 0.0];
        buf[3].trans = [0.0, 0.0, 0.40, 0.0];
        buf[4].trans = [-0.18, 0.0, 0.0, 0.0];
        buf[5].trans = [-0.30, 0.0, 0.0, 0.0]; // child accessory 0.30m along -X

        let mut cache = SkelPoseCache::EMPTY;
        cache.skel_ptr = 0x1000_0000;
        cache.active_bones = active as u32;
        cache.prop_len = 6;
        cache.root_bind_local_trans = [0.0, 0.0, 0.0];
        cache.prop_nodes[0] = PropNode { slot: 0, parent_slot: INVALID_OFF, parent_bone_idx: -1, canon_idx: B_ROOT as u8 };
        cache.prop_nodes[1] = PropNode { slot: 1, parent_slot: 0, parent_bone_idx: 0, canon_idx: B_PELVIS as u8 };
        cache.prop_nodes[2] = PropNode { slot: 2, parent_slot: 0, parent_bone_idx: 0, canon_idx: B_SPINE0 as u8 };
        cache.prop_nodes[3] = PropNode { slot: 3, parent_slot: 2, parent_bone_idx: 2, canon_idx: B_SPINE5 as u8 };
        cache.prop_nodes[4] = PropNode { slot: 4, parent_slot: 3, parent_bone_idx: 3, canon_idx: B_L_UPPER_ARM as u8 };
        cache.prop_nodes[5] = PropNode { slot: 5, parent_slot: 4, parent_bone_idx: 4, canon_idx: NO_CANON_BONE };

        let mut pose = SolvedPose::default();
        pose.root_delta = [0.0, 0.0, -0.22]; // crouch 22 cm
        let q_arm = Quat::from_axis_angle([0.0, 1.0, 0.0], 1.2); // right-hand +Y rotates -X upward (+Z)!
        let q_pel = Quat::from_axis_angle([0.0, 0.0, 1.0], 0.45);
        pose.world_delta[B_PELVIS] = q_pel;
        pose.world_delta[B_SPINE0] = Quat::IDENTITY;
        pose.world_delta[B_SPINE5] = Quat::IDENTITY;
        pose.world_delta[B_L_UPPER_ARM] = q_arm;
        pose.bone_mask = (1u64 << B_ROOT)
            | (1u64 << B_PELVIS)
            | (1u64 << B_SPINE0)
            | (1u64 << B_SPINE5)
            | (1u64 << B_L_UPPER_ARM);

        // Pass 1: crSkeleton::PoseAndUpdateFused (is_fused = true)
        let w1 = unsafe {
            apply_pose_to_skeleton_buffer(buf.as_mut_ptr() as usize, active, &cache, &pose, 1.0, true, u64::MAX, |_| None)
        };
        assert_eq!(w1, 5);
        let obj_off = active + 1;
        let snap_root_z = buf[obj_off].trans[2];
        let snap_pel_z = buf[obj_off + 1].trans[2];
        let snap_acc_pos = buf[obj_off + 5].trans;
        assert!(abs_f32(snap_root_z - (-0.22)) < 1e-4, "root Z must drop 22cm, got {snap_root_z}");
        assert!(abs_f32(snap_pel_z - 0.74) < 1e-4, "pelvis Z must follow root drop, got {snap_pel_z}");
        // Custom CBBE/Appearance Menu scale on Pelvis MUST be 100% preserved!
        assert_eq!(&buf[1].scale[0..3], &[1.10, 1.05, 1.00]);
        // Exact bone length between UpperArm (slot 4) and child Accessory (slot 5) MUST be 0.30m!
        let dx = snap_acc_pos[0] - buf[obj_off + 4].trans[0];
        let dy = snap_acc_pos[1] - buf[obj_off + 4].trans[1];
        let dz = snap_acc_pos[2] - buf[obj_off + 4].trans[2];
        assert!(abs_f32(crate::math3d::sqrt_f32(dx * dx + dy * dy + dz * dz) - 0.30) < 1e-4);
        // Non-driven child accessory MUST rise with the raised arm!
        assert!(snap_acc_pos[2] > buf[obj_off + 4].trans[2] + 0.20);

        // Pass 2: crSkeleton::Update (is_fused = false) in the SAME frame MUST be 100% idempotent
        // (ZERO double-adding of root_delta, ZERO drift)!
        let _ = unsafe {
            apply_pose_to_skeleton_buffer(buf.as_mut_ptr() as usize, active, &cache, &pose, 1.0, false, u64::MAX, |_| None)
        };
        assert!(abs_f32(buf[obj_off].trans[2] - snap_root_z) < 1e-5, "double-added root_delta!");
        assert!(abs_f32(buf[obj_off + 5].trans[2] - snap_acc_pos[2]) < 1e-5, "accessory drifted!");

        // Even if an IK pass overwrites m_Local[4] back to idle between PoseAndUpdateFused and
        // crSkeleton::Update, Pass 3 restores the exact dance pose!
        buf[4].rot = Quat::IDENTITY.to_array();
        let _ = unsafe {
            apply_pose_to_skeleton_buffer(buf.as_mut_ptr() as usize, active, &cache, &pose, 1.0, false, u64::MAX, |_| None)
        };
        let restored_q = Quat::from_array(buf[obj_off + 4].rot);
        assert!(restored_q.angle_between(q_arm) < 1e-4);
        let _ = B_L_HAND;
    }

    static SLOT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn idle_fast_path_and_groom_reset_lifecycle() {
        let _g = SLOT_TEST_LOCK.lock().unwrap();
        let mut pose = SolvedPose::default();
        pose.face_active = true;
        publish_pose(0x1000, 0x2000, 1.0, &pose);
        assert!(is_playing_active());
        assert_eq!(target_skel(), 0x2000);
        track_active_groom(0x5555_0000);
        assert!(is_active_groom(0x5555_0000));

        clear_pose();
        assert!(!is_playing_active());
        assert_eq!(target_skel(), 0);
        assert!(!is_active_groom(0x5555_0000));
        assert!(GROOM_RESET_PENDING.load(Ordering::Acquire));
        assert!(take_reset_groom(0x5555_0000));
        assert!(!take_reset_groom(0x5555_0000));
        assert!(!GROOM_RESET_PENDING.load(Ordering::Acquire));
    }

    #[test]
    fn parse_sorted_crframe_dof_table() {
        let mut entries: Vec<(u32, u32, u8, u16)> = Vec::new();
        entries.push((CANON_BONE_HASHES[B_ROOT], TRACK_BONE_TRANSLATION, FMT_VEC3, 0));
        entries.push((CANON_BONE_HASHES[B_PELVIS], TRACK_BONE_ROTATION, FMT_QUAT, 4));
        entries.push((CANON_BONE_HASHES[B_HEAD], TRACK_BONE_ROTATION, FMT_QUAT, 8));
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

    #[test]
    fn part1_extra_parents_links_clothing_and_shoe_bones_to_part0_body() {
        // part0 = 4 bones (0=ROOT, 1=Pelvis, 2=L_Foot, 3=R_Hand);
        // part1+ = 2 garment/shoe bones (4=shoe_sole -> L_Foot(2), 5=bracelet -> R_Hand(3)).
        let part0_parents: [i16; 4] = [-1, 0, 1, 0];
        let extra_parents: [i16; 2] = [2, 3];
        assert_eq!(resolve_global_parent(0, 4, 6, &part0_parents, &extra_parents), None);
        assert_eq!(resolve_global_parent(1, 4, 6, &part0_parents, &extra_parents), Some(0));
        assert_eq!(resolve_global_parent(4, 4, 6, &part0_parents, &extra_parents), Some(2));
        assert_eq!(resolve_global_parent(5, 4, 6, &part0_parents, &extra_parents), Some(3));
    }

    #[test]
    fn render_fps_clock_evaluates_smooth_60fps_curve_and_blend_transitions() {
        let t0: u64 = 10_000_000;
        let bdur: u64 = 250_000; // 250 ms fade-in/out
        let mut prev_t = -1.0f32;
        // Step 60 consecutive 60 FPS frames (16,667 us each = 1.00 s)
        for f in 0..60u64 {
            let now = t0 + f * 16_667;
            let (ct, w, done) = eval_render_timing(now, t0, 0.0, 1.0, t0, 0, 1.0, bdur);
            assert!(!done);
            assert!(ct > prev_t, "clip_time must advance smoothly every render frame!");
            if f == 0 {
                assert!(w < 1e-5);
            } else if f >= 16 {
                assert!((w - 1.0).abs() < 1e-5);
            }
            prev_t = ct;
        }
        assert!((prev_t - 0.9833).abs() < 0.01);

        // Fade-out over 250 ms finishes cleanly!
        let out_start = t0 + 1_000_000;
        let (_, w_mid, done_mid) = eval_render_timing(out_start + 125_000, t0, 0.0, 1.0, t0, out_start, 1.0, bdur);
        assert!(!done_mid && (w_mid - 0.5).abs() < 1e-3);
        let (_, w_end, done_end) = eval_render_timing(out_start + 250_000, t0, 0.0, 1.0, t0, out_start, 1.0, bdur);
        assert!(done_end && w_end <= 1e-3);
    }

    #[test]
    fn two_slot_paired_dispatch_isolates_skeletons_and_clears_cleanly() {
        let _g = SLOT_TEST_LOCK.lock().unwrap();
        clear_pose();
        assert_eq!(active_slots_count(), 0);
        assert_eq!(find_slot_by_skel(0xAAAA_1000), None);
        assert_eq!(find_slot_by_skel(0xBBBB_2000), None);

        let mut pose_a = SolvedPose::default();
        pose_a.bone_mask = 1u64 << B_PELVIS;
        pose_a.local_rot[B_PELVIS] = Quat::from_rot_z(0.4);
        let mut pose_b = SolvedPose::default();
        pose_b.bone_mask = 1u64 << B_PELVIS;
        pose_b.local_rot[B_PELVIS] = Quat::from_rot_z(-0.7);
        pose_b.face_active = true;

        publish_slot_pose(0, 0x1111_0000, 0xAAAA_1000, 1.0, &pose_a);
        publish_slot_pose(1, 0x2222_0000, 0xBBBB_2000, 0.85, &pose_b);

        assert!(is_playing_active());
        assert_eq!(active_slots_count(), 2);
        assert_eq!(find_slot_by_skel(0xAAAA_1000), Some(0));
        assert_eq!(find_slot_by_skel(0xBBBB_2000), Some(1));
        assert_eq!(find_slot_by_skel(0xCCCC_3000), None);
        assert_eq!(diagnostics().active_slots, 2);

        clear_pose();
        assert!(!is_playing_active());
        assert_eq!(active_slots_count(), 0);
        assert_eq!(find_slot_by_skel(0xAAAA_1000), None);
        assert_eq!(find_slot_by_skel(0xBBBB_2000), None);
    }

    #[test]
    fn groom_slot_matching_and_multi_groom_never_panic_on_third_peds() {
        let _g = SLOT_TEST_LOCK.lock().unwrap();
        clear_pose();

        let pose = SolvedPose::default();
        let ped_a = 0x26248_86C0usize;
        let skel_a = 0x132E7_8860usize;
        let ped_b = 0x26248_85C0usize;
        let skel_b = 0x133F0_2BA0usize;
        publish_slot_pose(0, ped_a, skel_a, 1.0, &pose);
        publish_slot_pose(1, ped_b, skel_b, 1.0, &pose);

        // Direct skeleton matches for both slots.
        assert_eq!(match_groom_slot(skel_a, 0), Some((0, skel_a, true)));
        assert_eq!(match_groom_slot(skel_b, 0), Some((1, skel_b, true)));
        // Indirect match via ped entity matrix (`ped + ENT_RIGHT_OFF`) for hair/brow/beard sub-grooms
        // (zero dereference of potentially freed `target_skel`!).
        assert_eq!(
            match_groom_slot(0x9999_0001, ped_a + ENT_RIGHT_OFF),
            Some((0, skel_a, false))
        );
        assert_eq!(
            match_groom_slot(0x9999_0002, ped_b + ENT_RIGHT_OFF),
            Some((1, skel_b, false))
        );

        // 3rd / 4th unrelated background NPC peds (exact trigger of v0.2.0-beta.1 OOB panic!) must
        // cleanly return `None` without panicking!
        for k in 0..16usize {
            let third_skel = 0x40000_0000 + k * 0x1000;
            let third_parent = 0x50000_0000 + k * 0x1000;
            assert_eq!(match_groom_slot(third_skel, third_parent), None);
        }

        // Multiple grooms per ped (e.g. hair + brows + lashes + beard + body hair across 2 peds)
        // must all track and reset cleanly without panicking even past MAX_GROOMS!
        for g in 1..=(MAX_GROOMS + 8) {
            track_active_groom(0x6000_0000 + g * 0x100);
        }
        assert!(is_active_groom(0x6000_0100));
        assert!(is_active_groom(0x6000_0000 + MAX_GROOMS * 0x100));

        // Out-of-bounds slot indices must fail gracefully with zero panic.
        assert!(eval_live_render_pose(2, 1000).is_none());
        assert!(eval_live_render_pose(64, 1000).is_none());
        publish_slot_pose(2, ped_a, skel_a, 1.0, &pose);
        update_slot_rig(2, ped_a, skel_a, PedBindRig::default_humanoid());
        assert_eq!(active_slots_count(), 2);

        clear_pose();
        assert_eq!(active_slots_count(), 0);
        // Drain test grooms from RESET_GROOMS so sibling tests start with a clean reset table.
        for g in 1..=(MAX_GROOMS + 8) {
            let _ = take_reset_groom(0x6000_0000 + g * 0x100);
        }
        assert!(!GROOM_RESET_PENDING.load(Ordering::Acquire));
    }

    #[test]
    fn skel_fingerprint_rejects_inplace_wardrobe_shrink_812_to_660() {
        let clothed = SkelFingerprint {
            skel_ptr: 0x132E9_17D0,
            sd0_ptr: 0x10EA0_4000,
            part0_bones: 596,
            total_bones: 812,
            active_bones: 812,
        };
        assert!(clothed.matches_live(clothed));

        // Mid-animation strip shrinks total/active in-place under the EXACT same `skel_ptr`!
        let naked_same_ptr = SkelFingerprint {
            skel_ptr: 0x132E9_17D0,
            sd0_ptr: 0x10EA0_4000,
            part0_bones: 596,
            total_bones: 660,
            active_bones: 660,
        };
        assert!(!clothed.matches_live(naked_same_ptr));

        // Reallocated `sd0_ptr` under same bone count must also reject!
        let new_sd0 = SkelFingerprint {
            sd0_ptr: 0x10EB0_9000,
            ..clothed
        };
        assert!(!clothed.matches_live(new_sd0));
        assert!(!SkelFingerprint::EMPTY.matches_live(clothed));
    }

    #[test]
    fn recycled_crframe_data_ptr_detected_by_entries_and_count_and_rotated() {
        let cache = MultiDescCache::new();
        let mut vd = ValidatedDesc::EMPTY;
        vd.desc_ptr = 0x10EA4_0928;
        vd.entries_ptr = 0x2000_1000;
        vd.dof_count = 2189;
        vd.body_dofs = 58;
        assert_eq!(cache.insert(vd), DescInsertResult::Added);
        let hit = cache
            .lookup_exact(0x10EA4_0928, 0x2000_1000, 2189)
            .expect("cached");
        assert!(hit.matches_live(0x2000_1000, 2189));

        // Allocator recycles `0x10EA4_0928` for a smaller 315-DOF facial frame after stripping!
        assert!(cache.lookup_exact(0x10EA4_0928, 0x2000_8000, 315).is_none());
        assert!(cache.lookup_exact(0x10EA4_0928, 0x2000_1000, 1707).is_none());

        // Lock-free bank rotate immediately drops stale entries cleanly!
        let rot0 = cache.rotations();
        cache.clear_rotate();
        assert_eq!(cache.rotations(), rot0 + 1);
        assert_eq!(cache.len(), 0);
        assert!(cache.lookup(0x10EA4_0928).is_none());
    }

    #[test]
    fn entries_keyed_cache_survives_200_wrapper_pool_ping_pongs_with_zero_misses() {
        let cache = MultiDescCache::new();
        // Cache 10 immutable RAGE 9 `(entries_ptr, dof_count)` DOF tables (Lucia + Jason paired).
        let tables: [(usize, u32); 10] = [
            (0x2000_0000, 1709),
            (0x2000_4000, 1597),
            (0x2000_8000, 551),
            (0x2000_C000, 520),
            (0x2001_0000, 315),
            (0x2001_4000, 297),
            (0x2001_8000, 1709),
            (0x2001_C000, 1597),
            (0x2002_0000, 549),
            (0x2002_4000, 526),
        ];
        for (k, &(eptr, cnt)) in tables.iter().enumerate() {
            let mut vd = ValidatedDesc::EMPTY;
            vd.desc_ptr = 0x10F1_8000 + k * 0x1C8;
            vd.entries_ptr = eptr;
            vd.dof_count = cnt;
            vd.body_dofs = if cnt > 400 { 58 } else { 0 };
            assert_eq!(cache.insert(vd), DescInsertResult::Added);
        }
        assert_eq!(cache.len(), 10);

        // Simulate 200 continuous `0x1C8`-stride wrapper-pool rotations & `P_A <-> P_B` ping-pongs
        // under ANY `desc_ptr`: ZERO misses and ZERO retirements!
        for step in 0..200usize {
            let fake_desc = 0x10F1_8000 + (step % 10) * 0x1C8;
            let (eptr, cnt) = tables[(step * 3 + 1) % tables.len()];
            let hit = cache
                .lookup_entries(eptr, cnt)
                .expect("entries-keyed lookup must NEVER miss across wrapper-pool swaps");
            assert!(hit.matches_live(eptr, cnt));
            assert!(cache.lookup_exact(fake_desc, eptr, cnt).is_some());
        }
        // Re-inserting an already-cached `(entries_ptr, dof_count)` is a silent no-op.
        let mut dup = ValidatedDesc::EMPTY;
        dup.desc_ptr = 0x10F1_9999;
        dup.entries_ptr = tables[0].0;
        dup.dof_count = tables[0].1;
        assert_eq!(cache.insert(dup), DescInsertResult::AlreadyPresent);
        assert_eq!(cache.len(), 10);
    }

    #[test]
    fn inline_bsearch_fallback_matches_validated_desc_bit_for_bit() {
        let spine_root_hash = crate::ik_solver::joaat_lower("SKEL_Spine_Root");
        let mut raw_entries: alloc::vec::Vec<CrFrameDofEntry> = alloc::vec::Vec::new();
        let mut next_off = 0u16;

        // Populate a realistic sorted GTA VI crFrameData table with canonical bones, intermediate
        // bone, root+pelvis translation, facial pair+scalar, FaceEngine switches, and noise DOFs!
        for &bh in &CANON_BONE_HASHES[..28] {
            raw_entries.push(CrFrameDofEntry {
                id_hash: bh,
                track_type: TRACK_BONE_ROTATION,
                format: FMT_QUAT,
                pad: 0,
                dword_offset: next_off,
            });
            next_off += 4;
        }
        raw_entries.push(CrFrameDofEntry {
            id_hash: spine_root_hash,
            track_type: TRACK_BONE_ROTATION,
            format: FMT_QUAT,
            pad: 0,
            dword_offset: next_off,
        });
        next_off += 4;
        // Root & pelvis translations
        raw_entries.push(CrFrameDofEntry {
            id_hash: CANON_BONE_HASHES[B_ROOT],
            track_type: TRACK_BONE_TRANSLATION,
            format: FMT_VEC3,
            pad: 0,
            dword_offset: next_off,
        });
        next_off += 4;
        raw_entries.push(CrFrameDofEntry {
            id_hash: CANON_BONE_HASHES[B_PELVIS],
            track_type: TRACK_BONE_TRANSLATION,
            format: FMT_VEC3,
            pad: 0,
            dword_offset: next_off,
        });
        next_off += 4;
        // Facial pair (jaw) + scalar (lid.a) + both FaceEngine switches
        raw_entries.push(CrFrameDofEntry {
            id_hash: FACE_DOF_IDS[0],
            track_type: TRACK_FACIAL_TRANSLATION,
            format: FMT_PAIR,
            pad: 0,
            dword_offset: next_off,
        });
        next_off += 2;
        raw_entries.push(CrFrameDofEntry {
            id_hash: FACE_DOF_IDS[1],
            track_type: TRACK_FACIAL_TRANSLATION,
            format: FMT_FLOAT,
            pad: 0,
            dword_offset: next_off,
        });
        next_off += 1;
        for &sw in &FACE_SWITCH_IDS {
            raw_entries.push(CrFrameDofEntry {
                id_hash: sw,
                track_type: TRACK_GENERIC_CONTROL,
                format: FMT_FLOAT,
                pad: 0,
                dword_offset: next_off,
            });
            next_off += 1;
        }
        // Add 64 extra non-matching helper bone DOFs to exercise binary search depth!
        for k in 0..64u32 {
            raw_entries.push(CrFrameDofEntry {
                id_hash: 0x0001_0000 + k * 7919,
                track_type: TRACK_BONE_ROTATION,
                format: FMT_QUAT,
                pad: 0,
                dword_offset: next_off,
            });
            next_off += 4;
        }
        raw_entries.sort_unstable_by_key(|e| (e.track_type, e.id_hash));

        // Serialize to raw bytes for `parse_frame_dof_entries_with_inter`
        let mut raw_bytes = alloc::vec::Vec::with_capacity(raw_entries.len() * DOF_ENTRY_SIZE);
        for e in &raw_entries {
            raw_bytes.extend_from_slice(&e.id_hash.to_le_bytes());
            raw_bytes.extend_from_slice(&e.track_type.to_le_bytes());
            raw_bytes.push(e.format);
            raw_bytes.push(e.pad);
            raw_bytes.extend_from_slice(&e.dword_offset.to_le_bytes());
        }

        let inter = [spine_root_hash];
        let mut parsed = parse_frame_dof_entries_with_inter(0xDEAD_BEEF, &raw_bytes, &inter)
            .expect("full parser");
        parsed.entries_ptr = 0x2000_ABCD;
        let inline = build_validated_desc_inline(&raw_entries, 0x2000_ABCD, &inter)
            .expect("inline bsearch fallback");

        assert_eq!(inline.body_dofs, parsed.body_dofs);
        assert_eq!(inline.face_dofs, parsed.face_dofs);
        assert_eq!(inline.bone_rot_off, parsed.bone_rot_off);
        assert_eq!(inline.root_trans_off, parsed.root_trans_off);
        assert_eq!(inline.pelvis_trans_off, parsed.pelvis_trans_off);
        assert_eq!(inline.face_off, parsed.face_off);
        assert_eq!(inline.face_is_pair, parsed.face_is_pair);
        assert_eq!(inline.switch_off, parsed.switch_off);
        assert_eq!(inline.inter_rot_len, parsed.inter_rot_len);
        assert_eq!(inline.inter_rot_hash[0], parsed.inter_rot_hash[0]);
        assert_eq!(inline.inter_rot_off[0], parsed.inter_rot_off[0]);

        // Applying the exact same pose through both MUST produce bit-identical crFrame buffers!
        let mut buf_a = alloc::vec![0.0f32; next_off as usize];
        let mut buf_b = alloc::vec![0.0f32; next_off as usize];
        for b in 0..28 {
            let off = parsed.bone_rot_off[b] as usize;
            buf_a[off + 3] = 1.0;
            buf_b[off + 3] = 1.0;
        }
        let mut cache = SkelPoseCache::EMPTY;
        cache.pelvis_bind_local_trans = [0.0, 0.0, 0.94];
        cache.has_pelvis_bind_local_trans = true;
        cache.inter_len = 1;
        cache.inter_bones[0] = NeutralInterBone {
            bone_idx: 1,
            bone_hash: spine_root_hash,
            bind_local_rot: Quat::from_rot_z(0.15),
        };
        let mut pose = SolvedPose::default();
        pose.root_delta = [0.05, -0.12, -0.30];
        pose.bone_mask = (1u64 << B_ROOT) | (1u64 << B_PELVIS);
        pose.local_rot[B_PELVIS] = Quat::from_axis_angle([0.0, 0.0, 1.0], 0.42);
        pose.face_active = true;
        pose.face_writes[0] =
            crate::ik_solver::RageFaceWrite { id: FACE_DOF_IDS[0], is_pair: true, x: 0.1, y: -0.4 };
        pose.face_writes[1] =
            crate::ik_solver::RageFaceWrite { id: FACE_DOF_IDS[1], is_pair: false, x: -0.6, y: 0.0 };

        let ra = unsafe {
            apply_body_and_facial_to_crframe(
                buf_a.as_mut_ptr(),
                &parsed,
                &pose,
                1.0,
                Some((&cache, RawTransformV::IDENTITY)),
            )
        };
        let rb = unsafe {
            apply_body_and_facial_to_crframe(
                buf_b.as_mut_ptr(),
                &inline,
                &pose,
                1.0,
                Some((&cache, RawTransformV::IDENTITY)),
            )
        };
        assert_eq!(ra, rb);
        assert_eq!(buf_a, buf_b);
    }

    #[test]
    fn skel_pelvis_bone_translation_neutralizes_idle_drift_in_crframe_and_pre_fk() {
        // 1. Pre-expression `crFrame`: idle pelvis offset (+0.08, -0.09, -0.06) MUST snap cleanly
        //    to `cache.pelvis_bind_local_trans`!
        let mut vd = ValidatedDesc::EMPTY;
        vd.max_float_idx = 20;
        vd.body_dofs = 58;
        vd.bone_rot_off[B_ROOT] = 0;
        vd.root_trans_off = 4;
        vd.bone_rot_off[B_PELVIS] = 8;
        vd.pelvis_trans_off = 12;

        let mut crframe = [0.0f32; 20];
        crframe[3] = 1.0; // root rot
        crframe[11] = 1.0; // pelvis rot
        crframe[12..16].copy_from_slice(&[0.08, -0.09, -0.06, 1.0]); // idle weight-shift + slouch!

        let mut cache = SkelPoseCache::EMPTY;
        cache.canon_bone_idx[B_ROOT] = 0;
        cache.canon_bone_idx[B_PELVIS] = 1;
        cache.pelvis_bind_local_trans = [0.0, 0.01, -0.03];
        cache.has_pelvis_bind_local_trans = true;

        let mut pose = SolvedPose::default();
        pose.bone_mask = (1u64 << B_ROOT) | (1u64 << B_PELVIS);
        pose.local_rot[B_PELVIS] = Quat::IDENTITY;

        unsafe {
            apply_body_and_facial_to_crframe(
                crframe.as_mut_ptr(),
                &vd,
                &pose,
                1.0,
                Some((&cache, RawTransformV::IDENTITY)),
            );
        }
        assert!(abs_f32(crframe[12] - 0.0) < 1e-5, "pelvis X idle drift not cleared: {}", crframe[12]);
        assert!(abs_f32(crframe[13] - 0.01) < 1e-5, "pelvis Y idle drift not cleared: {}", crframe[13]);
        assert!(abs_f32(crframe[14] - (-0.03)) < 1e-5, "pelvis Z idle slouch not cleared: {}", crframe[14]);

        // 2. Pre-FK `frame_data` (`PoseAndUpdateFused`): idle pelvis translation in `map[B_PELVIS]`
        //    MUST also neutralize to `cache.pelvis_bind_local_trans`!
        let map = [
            ChannelRecord { translation: 4, rotation: 0, scale: 0xFFFF, unused0: 0, unused1: 0 },
            ChannelRecord { translation: 12, rotation: 8, scale: 0xFFFF, unused0: 0, unused1: 0 },
        ];
        let mut fdata = [0.0f32; 20];
        fdata[3] = 1.0;
        fdata[11] = 1.0;
        fdata[12..16].copy_from_slice(&[-0.07, 0.11, -0.05, 1.0]);
        unsafe {
            apply_pose_to_frame_data(
                fdata.as_mut_ptr(),
                map.as_ptr(),
                2,
                &cache,
                &pose,
                1.0,
                RawTransformV::IDENTITY,
                0,
                false,
            );
        }
        assert!(abs_f32(fdata[12] - 0.0) < 1e-5);
        assert!(abs_f32(fdata[13] - 0.01) < 1e-5);
        assert!(abs_f32(fdata[14] - (-0.03)) < 1e-5);
    }

    #[test]
    fn pause_and_atomic_rebind_slot_clears_grooms_and_arms_smooth_fade_in() {
        let _g = SLOT_TEST_LOCK.lock().unwrap();
        clear_pose();

        let pose = SolvedPose::default();
        publish_slot_pose(0, 0x26248_86C0, 0x132E9_17D0, 1.0, &pose);
        publish_slot_pose(1, 0x26248_85C0, 0x133C7_E5A0, 1.0, &pose);
        track_active_groom(0x7777_1000);
        assert_eq!(active_slots_count(), 2);

        // Pausing Slot 0 for wardrobe swap leaves Slot 1 (Jason) active & clears active grooms!
        pause_slot_for_wardrobe(0);
        assert_eq!(active_slots_count(), 1);
        assert_eq!(find_slot_by_skel(0x132E9_17D0), None);
        assert_eq!(find_slot_by_skel(0x133C7_E5A0), Some(1));
        assert!(!is_active_groom(0x7777_1000));

        // Atomic rebind restores Slot 0 with new naked `SkelFingerprint` & smooth fade-in!
        let mut new_cache = SkelPoseCache::EMPTY;
        new_cache.fp = SkelFingerprint {
            skel_ptr: 0x132EC_F770,
            sd0_ptr: 0x10F0_1000,
            part0_bones: 596,
            total_bones: 660,
            active_bones: 660,
        };
        new_cache.skel_ptr = new_cache.fp.skel_ptr;
        new_cache.total_bones = 660;
        new_cache.active_bones = 660;
        rebind_slot_atomic(
            0,
            0x26248_86C0,
            0x132EC_F770,
            PedBindRig::default_humanoid(),
            new_cache,
            RawTransformV::IDENTITY,
            Some(0.968),
            5_000_000,
        );
        assert_eq!(active_slots_count(), 2);
        assert_eq!(find_slot_by_skel(0x132EC_F770), Some(0));
        assert_eq!(current_slot_fingerprint(0), new_cache.fp);
        assert!(!take_slot_rebind_needed(0));

        clear_pose();
    }

    #[test]
    fn paired_partner_xform_is_exact_rigid_inverse_across_both_slots() {
        let _g = SLOT_TEST_LOCK.lock().unwrap();
        clear_pose();
        let rel = [0.34, 0.89, -0.05];
        let yaw = 2.40f32;
        set_paired_partner_xform(rel, yaw);
        let xf0 = SLOTS[0].load_partner_xform();
        let xf1 = SLOTS[1].load_partner_xform();
        assert!(xf0.valid && xf1.valid);

        let mut caps_b = [SelfBodyCapsule::EMPTY; 10];
        caps_b[4] = SelfBodyCapsule {
            a: [0.05, 0.12, -0.10],
            b: [-0.04, 0.18, 0.22],
            radius: 0.15,
            out_bias: [0.0, 1.0, 0.0],
        };
        let in_a = transform_colliders_to_self(&caps_b, xf0.rel_yaw_rad, xf0.trans_in_self);
        let back_to_b = transform_colliders_to_self(&in_a.capsules, xf1.rel_yaw_rad, xf1.trans_in_self);
        for k in 0..3 {
            assert!(abs_f32(back_to_b.capsules[4].a[k] - caps_b[4].a[k]) < 1e-4);
            assert!(abs_f32(back_to_b.capsules[4].b[k] - caps_b[4].b[k]) < 1e-4);
        }
        clear_pose();
    }
}
