//! Live ped-adaptive full-body retargeter & analytical 2-bone IK solver (`#![no_std]` + `alloc`).
//!
//! Retargets sparse Virt-A-Mate `AcidBubbles.Timeline` controller tracks (11–15 IK controllers,
//! 40 finger bend/spread tracks, and 16 canonical facial morph channels) onto GTA VI's live
//! `crSkeletonData` hierarchy (`SKEL_ROOT`, `SKEL_Pelvis`, 6-bone `SKEL_Spine0..5`, 3-bone
//! `SKEL_Neck0..2`, `SKEL_Head`, bilateral clavicles/arms/legs, and 30 finger phalanges).
//!
//! Outputs exact **local-space rotations (`BoneRotation`)** and **root/pelvis translation
//! (`BoneTranslation`)** for pre-expression `crFrame` injection (`crExpressions::ProcessAll`),
//! plus **world-space deltas** for the post-IK `crSkeleton_UpdateObjects` fallback.

use core::f32::consts::PI;

use crate::math3d::{
    abs_f32, acos_f32, smoothstep01, sqrt_f32, unity_pos_to_rage, unity_quat_to_rage, v_add,
    v_cross, v_dot, v_is_finite, v_len, v_norm, v_scale, v_sub, Quat,
};
use crate::vam_parser::{
    SampledVamFrame, VamCtrl, VamaClip, FACE_BROW_L, FACE_BROW_R, FACE_CHEEK_L, FACE_CHEEK_R,
    FACE_FUNNEL, FACE_JAW_OPEN, FACE_JAW_SIDE, FACE_LID_L, FACE_LID_R, FACE_LIP_DOWN, FACE_LIP_UP,
    FACE_PUCKER, FACE_SMILE_L, FACE_SMILE_R, FACE_SQUINT_L, FACE_SQUINT_R,
};

/// Exact 32-bit lowercase JOAAT hash matching GTA VI `1.0.2.1` bone IDs and track types.
pub const fn joaat_lower(s: &str) -> u32 {
    let bytes = s.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        let lb = if b >= b'A' && b <= b'Z' { b + 32 } else { b };
        h = h.wrapping_add(lb as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

pub const NUM_CANON_BONES: usize = 58;
pub const NUM_BODY_BONES: usize = 28; // 0..28 body, 28..58 fingers

pub const B_ROOT: usize = 0;
pub const B_PELVIS: usize = 1;
pub const B_SPINE0: usize = 2;
pub const B_SPINE1: usize = 3;
pub const B_SPINE2: usize = 4;
pub const B_SPINE3: usize = 5;
pub const B_SPINE4: usize = 6;
pub const B_SPINE5: usize = 7;
pub const B_NECK0: usize = 8;
pub const B_NECK1: usize = 9;
pub const B_NECK2: usize = 10;
pub const B_HEAD: usize = 11;
pub const B_L_CLAVICLE: usize = 12;
pub const B_L_UPPER_ARM: usize = 13;
pub const B_L_FOREARM: usize = 14;
pub const B_L_HAND: usize = 15;
pub const B_R_CLAVICLE: usize = 16;
pub const B_R_UPPER_ARM: usize = 17;
pub const B_R_FOREARM: usize = 18;
pub const B_R_HAND: usize = 19;
pub const B_L_THIGH: usize = 20;
pub const B_L_CALF: usize = 21;
pub const B_L_FOOT: usize = 22;
pub const B_L_TOE0: usize = 23;
pub const B_R_THIGH: usize = 24;
pub const B_R_CALF: usize = 25;
pub const B_R_FOOT: usize = 26;
pub const B_R_TOE0: usize = 27;
pub const B_L_FINGER_BASE: usize = 28; // 15 bones: 00..02, 10..12, 20..22, 30..32, 40..42
pub const B_R_FINGER_BASE: usize = 43; // 15 bones: 00..02, 10..12, 20..22, 30..32, 40..42

/// Verified GTA VI `1.0.2.1` 32-bit lowercase JOAAT bone hashes for all 58 canonical bones.
pub const CANON_BONE_HASHES: [u32; NUM_CANON_BONES] = [
    joaat_lower("SKEL_ROOT"),        // 0
    joaat_lower("SKEL_Pelvis"),      // 1
    joaat_lower("SKEL_Spine0"),      // 2
    joaat_lower("SKEL_Spine1"),      // 3
    joaat_lower("SKEL_Spine2"),      // 4
    joaat_lower("SKEL_Spine3"),      // 5
    joaat_lower("SKEL_Spine4"),      // 6
    joaat_lower("SKEL_Spine5"),      // 7
    joaat_lower("SKEL_Neck0"),       // 8
    joaat_lower("SKEL_Neck1"),       // 9
    joaat_lower("SKEL_Neck2"),       // 10
    joaat_lower("SKEL_Head"),        // 11
    joaat_lower("SKEL_L_Clavicle"),  // 12
    joaat_lower("SKEL_L_UpperArm"),  // 13
    joaat_lower("SKEL_L_Forearm"),   // 14
    joaat_lower("SKEL_L_Hand"),      // 15
    joaat_lower("SKEL_R_Clavicle"),  // 16
    joaat_lower("SKEL_R_UpperArm"),  // 17
    joaat_lower("SKEL_R_Forearm"),   // 18
    joaat_lower("SKEL_R_Hand"),      // 19
    joaat_lower("SKEL_L_Thigh"),     // 20
    joaat_lower("SKEL_L_Calf"),      // 21
    joaat_lower("SKEL_L_Foot"),      // 22
    joaat_lower("SKEL_L_Toe0"),      // 23
    joaat_lower("SKEL_R_Thigh"),     // 24
    joaat_lower("SKEL_R_Calf"),      // 25
    joaat_lower("SKEL_R_Foot"),      // 26
    joaat_lower("SKEL_R_Toe0"),      // 27
    // Left fingers: Thumb (`00..02`), Index/Middle/Ring/Pinky (`X1..X3`, keeping rigid palm
    // metacarpals `Finger10/20/30/40` at bind local rot via `inter_bones` — GTA VI 4-bone hands!)
    joaat_lower("SKEL_L_Finger00"), joaat_lower("SKEL_L_Finger01"), joaat_lower("SKEL_L_Finger02"),
    joaat_lower("SKEL_L_Finger11"), joaat_lower("SKEL_L_Finger12"), joaat_lower("SKEL_L_Finger13"),
    joaat_lower("SKEL_L_Finger21"), joaat_lower("SKEL_L_Finger22"), joaat_lower("SKEL_L_Finger23"),
    joaat_lower("SKEL_L_Finger31"), joaat_lower("SKEL_L_Finger32"), joaat_lower("SKEL_L_Finger33"),
    joaat_lower("SKEL_L_Finger41"), joaat_lower("SKEL_L_Finger42"), joaat_lower("SKEL_L_Finger43"),
    // Right fingers
    joaat_lower("SKEL_R_Finger00"), joaat_lower("SKEL_R_Finger01"), joaat_lower("SKEL_R_Finger02"),
    joaat_lower("SKEL_R_Finger11"), joaat_lower("SKEL_R_Finger12"), joaat_lower("SKEL_R_Finger13"),
    joaat_lower("SKEL_R_Finger21"), joaat_lower("SKEL_R_Finger22"), joaat_lower("SKEL_R_Finger23"),
    joaat_lower("SKEL_R_Finger31"), joaat_lower("SKEL_R_Finger32"), joaat_lower("SKEL_R_Finger33"),
    joaat_lower("SKEL_R_Finger41"), joaat_lower("SKEL_R_Finger42"), joaat_lower("SKEL_R_Finger43"),
];

/// Topological parent index for each canonical bone (matching GTA VI RAGE 9's real hierarchy,
/// notably `SKEL_Spine0` parent = `SKEL_ROOT` (`0`), NOT `SKEL_Pelvis` (`1`)!).
pub const CANON_PARENT: [Option<usize>; NUM_CANON_BONES] = [
    None,                  // 0  ROOT
    Some(B_ROOT),          // 1  Pelvis
    Some(B_ROOT),          // 2  Spine0 (sibling of Pelvis under ROOT in RAGE 9!)
    Some(B_SPINE0),        // 3  Spine1
    Some(B_SPINE1),        // 4  Spine2
    Some(B_SPINE2),        // 5  Spine3
    Some(B_SPINE3),        // 6  Spine4
    Some(B_SPINE4),        // 7  Spine5
    Some(B_SPINE5),        // 8  Neck0
    Some(B_NECK0),         // 9  Neck1
    Some(B_NECK1),         // 10 Neck2
    Some(B_NECK2),         // 11 Head
    Some(B_SPINE5),        // 12 L_Clavicle
    Some(B_L_CLAVICLE),    // 13 L_UpperArm
    Some(B_L_UPPER_ARM),   // 14 L_Forearm
    Some(B_L_FOREARM),     // 15 L_Hand
    Some(B_SPINE5),        // 16 R_Clavicle
    Some(B_R_CLAVICLE),    // 17 R_UpperArm
    Some(B_R_UPPER_ARM),   // 18 R_Forearm
    Some(B_R_FOREARM),     // 19 R_Hand
    Some(B_PELVIS),        // 20 L_Thigh
    Some(B_L_THIGH),       // 21 L_Calf
    Some(B_L_CALF),        // 22 L_Foot
    Some(B_L_FOOT),        // 23 L_Toe0
    Some(B_PELVIS),        // 24 R_Thigh
    Some(B_R_THIGH),       // 25 R_Calf
    Some(B_R_CALF),        // 26 R_Foot
    Some(B_R_FOOT),        // 27 R_Toe0
    // Left fingers (28..43)
    Some(B_L_HAND), Some(28), Some(29),
    Some(B_L_HAND), Some(31), Some(32),
    Some(B_L_HAND), Some(34), Some(35),
    Some(B_L_HAND), Some(37), Some(38),
    Some(B_L_HAND), Some(40), Some(41),
    // Right fingers (43..58)
    Some(B_R_HAND), Some(43), Some(44),
    Some(B_R_HAND), Some(46), Some(47),
    Some(B_R_HAND), Some(49), Some(50),
    Some(B_R_HAND), Some(52), Some(53),
    Some(B_R_HAND), Some(55), Some(56),
];

/// Reference DAZ Genesis 2 Female segment dimensions (empirically measured from CuddleMocap scenes).
const VAM_REF_HIP_Z: f32 = 1.05;
const VAM_REF_ARM_LEN: f32 = 0.525; // upper arm ~0.295 + forearm ~0.230
const VAM_REF_LEG_LEN: f32 = 0.960; // thigh ~0.465 + calf ~0.495

/// Root motion playback mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootMotionMode {
    /// Keep ped anchored horizontally (strips XY stage travel, retains vertical Z bounce/crouch).
    InPlace,
    /// Apply full VaM stage-relative horizontal + vertical root displacement.
    Full,
}

/// Bind-pose geometry snapshot of a target GTA VI ped (measured live from `crSkeletonData`,
/// un-rotated by `inv(bind_root_rot)` into live `+X` Right, `+Y` Forward, `+Z` Up space).
#[derive(Clone, Copy, Debug)]
pub struct PedBindRig {
    pub present: [bool; NUM_CANON_BONES],
    /// Bind object-space positions (meters, live character Z-up, foot sole near `z = 0`).
    pub bind_pos: [[f32; 3]; NUM_CANON_BONES],
    /// Bind object-space orientations (un-rotated so `SKEL_ROOT` = identity).
    pub bind_rot: [Quat; NUM_CANON_BONES],
    /// Exact bind-local rotations (`inv(real_parent_bind_rot[b]) * bind_rot[b]`).
    pub bind_local_rot: [Quat; NUM_CANON_BONES],
    /// Nearest canonical ancestor (`0..NUM_CANON_BONES`, or `u8::MAX` if root) driving bone `b`'s
    /// real `crSkeletonData` parent (handles intermediate bones like `SKEL_Spine_Root` cleanly!).
    pub real_parent_canon: [u8; NUM_CANON_BONES],
    /// Un-rotated bind object rotation of bone `b`'s real `crSkeletonData` parent.
    pub real_parent_bind_rot: [Quat; NUM_CANON_BONES],
    /// Measured segment lengths & vertical reference planes for ped-adaptive IK scaling
    /// (works identically in GTA VI waist-origin `z_foot ≈ -0.92 m, z_pelvis ≈ -0.02 m`
    /// AND floor-origin `z_foot ≈ +0.08 m, z_pelvis ≈ +0.96 m` coordinates!).
    pub pelvis_z: f32,
    pub ankle_z: f32,
    pub hip_above_ankle: f32,
    pub l_upper_arm: f32,
    pub l_forearm: f32,
    pub r_upper_arm: f32,
    pub r_forearm: f32,
    pub l_thigh: f32,
    pub l_calf: f32,
    pub r_thigh: f32,
    pub r_calf: f32,
    /// Per-hand `(fingers_dir, palm_inward_dir)` derived geometrically from live `crSkeletonData`
    /// bind positions (`SKEL_*_Hand -> SKEL_*_Finger21 -> SKEL_*_Finger23`, `[0]=Left, [1]=Right`).
    pub hand_f0: [[f32; 3]; 2],
    pub hand_palm_n0: [[f32; 3]; 2],
    /// Live body-surface collider profile (automatically fitted from `Model Replacement`'s
    /// `mr_get_body_surface` VaM/CBBE mesh vertices when present, or shoulder-width scaled
    /// anatomical defaults on vanilla peds).
    pub body_surface: BodySurfaceProfile,
    /// Live Appearance Menu height scale factor for this ped (`1.0` vanilla, e.g. `0.942` when
    /// Lucia is scaled shorter in Appearance Menu). Used in Paired mode to divide local root
    /// travel & height by `am_scale` so world-space contact stays 1:1 with the partner!
    pub am_scale: f32,
}

/// Per-vertex anatomical region flags matching `viper_model_replacement::soft_surface` ABI v1.
pub const MR_REGION_BREAST_L: u8 = 1 << 4;
pub const MR_REGION_BREAST_R: u8 = 1 << 5;
pub const MR_REGION_GLUTE_L: u8 = 1 << 6;
pub const MR_REGION_GLUTE_R: u8 = 1 << 7;

/// Per-ped anatomical body-surface capsule parameters in `rig.bind_pos` space
/// (`+X` Right, `+Y` Front, `+Z` Up), used to build live 10-capsule self-body colliders
/// (ribcage, belly, L/R breasts, pelvis/hips, L/R glutes/butt, head, L/R thighs).
#[derive(Clone, Copy, Debug)]
pub struct BodySurfaceProfile {
    pub ribcage_r: f32,
    pub belly_off: [f32; 3], // offset from B_SPINE1
    pub belly_r: f32,
    pub l_breast_off: [f32; 3], // offset from B_SPINE4
    pub l_breast_r: f32,
    pub r_breast_off: [f32; 3], // offset from B_SPINE4
    pub r_breast_r: f32,
    pub pelvis_half_w: f32,
    pub pelvis_r: f32,
    pub l_glute_off: [f32; 3], // offset from B_PELVIS
    pub l_glute_r: f32,
    pub r_glute_off: [f32; 3], // offset from B_PELVIS
    pub r_glute_r: f32,
    pub l_thigh_r: f32,
    pub r_thigh_r: f32,
    pub from_live_mesh: bool,
}

impl BodySurfaceProfile {
    /// Shoulder-width scaled anatomical default profile (covers ribcage, belly, breasts,
    /// pelvis/hips, glutes/butt, and thighs even when `Model Replacement` is not installed).
    pub fn default_for_rig(rig: &PedBindRig) -> Self {
        let shoulder_w = v_len(v_sub(rig.bind_pos[B_R_UPPER_ARM], rig.bind_pos[B_L_UPPER_ARM]));
        let w = if shoulder_w.is_finite() && shoulder_w > 0.15 {
            (shoulder_w / 0.34).clamp(0.85, 1.35)
        } else {
            1.0
        };
        Self {
            ribcage_r: 0.114 * w,
            belly_off: [0.0, 0.035 * w, 0.025],
            belly_r: 0.112 * w,
            l_breast_off: [-0.075 * w, 0.098 * w, 0.008],
            l_breast_r: 0.096 * w,
            r_breast_off: [0.075 * w, 0.098 * w, 0.008],
            r_breast_r: 0.096 * w,
            pelvis_half_w: 0.068 * w,
            pelvis_r: 0.116 * w,
            l_glute_off: [-0.072 * w, -0.076 * w, -0.045],
            l_glute_r: 0.108 * w,
            r_glute_off: [0.072 * w, -0.076 * w, -0.045],
            r_glute_r: 0.108 * w,
            l_thigh_r: 0.084 * w,
            r_thigh_r: 0.084 * w,
            from_live_mesh: false,
        }
    }
}

/// Fits an exact [`BodySurfaceProfile`] from a ped's live bind-space mesh vertices
/// (`verts_ped_obj`, already rotated into `rig.bind_pos` space: `+X` Right, `+Y` Front, `+Z` Up)
/// and `Model Replacement` `region_mask` flags (`MR_REGION_BREAST_*` / `MR_REGION_GLUTE_*`).
/// Automatically adapts breast, belly, glute/butt, hip, and thigh collider radii to ANY VaM/CBBE
/// body preset (lean to ultra-curvy) with zero manual configuration!
pub fn fit_body_surface_profile_from_vertices(
    rig: &PedBindRig,
    verts_ped_obj: &[[f32; 3]],
    masks: &[u8],
) -> Option<BodySurfaceProfile> {
    if verts_ped_obj.len() < 64 {
        return None;
    }
    let mut prof = BodySurfaceProfile::default_for_rig(rig);
    let spine1 = rig.bind_pos[B_SPINE1];
    let spine4 = rig.bind_pos[B_SPINE4];
    let pelvis = rig.bind_pos[B_PELVIS];
    let l_thigh = rig.bind_pos[B_L_THIGH];
    let l_calf = rig.bind_pos[B_L_CALF];
    let r_thigh = rig.bind_pos[B_R_THIGH];
    let r_calf = rig.bind_pos[B_R_CALF];

    // Helper: fit a dome sphere (breast or glute) from region vertices, anchored to the true
    // anterior/posterior apex so curvy peaks never poke outside the sphere!
    let fit_dome = |flag: u8,
                    anchor: [f32; 3],
                    front_sign: f32, // +1 for breasts (+Y), -1 for glutes (-Y)
                    default_off: [f32; 3],
                    default_r: f32,
                    r_min: f32,
                    r_max: f32|
     -> ([f32; 3], f32, bool) {
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        let mut sz = 0.0f32;
        let mut cnt = 0u32;
        let mut apex_y = f32::NEG_INFINITY;
        for (i, &v) in verts_ped_obj.iter().enumerate() {
            let m = masks.get(i).copied().unwrap_or(0);
            if (m & flag) == 0 || !v_is_finite(v) {
                continue;
            }
            sx += v[0];
            sy += v[1];
            sz += v[2];
            cnt += 1;
            let py = v[1] * front_sign;
            if py > apex_y {
                apex_y = py;
            }
        }
        if cnt < 12 || !apex_y.is_finite() {
            return (default_off, default_r, false);
        }
        let inv = 1.0 / (cnt as f32);
        let mean = [sx * inv, sy * inv, sz * inv];
        // Compute RMS + max radial extent from mean (biased toward 95th percentile via mean + 1.4*std)
        let mut sum_d = 0.0f32;
        let mut sum_d2 = 0.0f32;
        let mut max_d = 0.0f32;
        for (i, &v) in verts_ped_obj.iter().enumerate() {
            let m = masks.get(i).copied().unwrap_or(0);
            if (m & flag) == 0 || !v_is_finite(v) {
                continue;
            }
            let d = v_len(v_sub(v, mean));
            sum_d += d;
            sum_d2 += d * d;
            if d > max_d {
                max_d = d;
            }
        }
        let mean_d = sum_d * inv;
        let var_d = (sum_d2 * inv - mean_d * mean_d).max(0.0);
        let p95_r = (mean_d + 1.35 * sqrt_f32(var_d)).min(max_d);
        // Place center slightly inside the dome (`apex - r*0.88`) so the outer hemisphere hugs the
        // true skin peak while overlapping smoothly into the torso/pelvis!
        let r = p95_r.clamp(r_min, r_max);
        let center_y = (apex_y - r * 0.88) * front_sign;
        let off = [
            (mean[0] - anchor[0]).clamp(-0.18, 0.18),
            (center_y - anchor[1]).clamp(-0.18, 0.20),
            (mean[2] - anchor[2]).clamp(-0.18, 0.16),
        ];
        (off, r, true)
    };

    let (lb_off, lb_r, lb_ok) = fit_dome(
        MR_REGION_BREAST_L,
        spine4,
        1.0,
        prof.l_breast_off,
        prof.l_breast_r,
        0.075,
        0.160,
    );
    let (rb_off, rb_r, rb_ok) = fit_dome(
        MR_REGION_BREAST_R,
        spine4,
        1.0,
        prof.r_breast_off,
        prof.r_breast_r,
        0.075,
        0.160,
    );
    let (lg_off, lg_r, lg_ok) = fit_dome(
        MR_REGION_GLUTE_L,
        pelvis,
        -1.0,
        prof.l_glute_off,
        prof.l_glute_r,
        0.085,
        0.165,
    );
    let (rg_off, rg_r, rg_ok) = fit_dome(
        MR_REGION_GLUTE_R,
        pelvis,
        -1.0,
        prof.r_glute_off,
        prof.r_glute_r,
        0.085,
        0.165,
    );

    if lb_ok {
        prof.l_breast_off = lb_off;
        prof.l_breast_r = lb_r;
    }
    if rb_ok {
        prof.r_breast_off = rb_off;
        prof.r_breast_r = rb_r;
    }
    if lg_ok {
        prof.l_glute_off = lg_off;
        prof.l_glute_r = lg_r;
    }
    if rg_ok {
        prof.r_glute_off = rg_off;
        prof.r_glute_r = rg_r;
    }

    // Fit Belly / Abdomen anterior protrusion & lateral waist, Ribcage width, Pelvis/Hip width,
    // and Thigh radii directly from unmasked torso/pelvis/thigh surface geometry!
    let mut belly_max_y = f32::NEG_INFINITY;
    let mut belly_max_x = 0.0f32;
    let mut belly_sum_z = 0.0f32;
    let mut belly_cnt = 0u32;
    let mut rib_max_r = 0.0f32;
    let mut pel_max_x = 0.0f32;
    let mut l_th_sum = 0.0f32;
    let mut l_th_cnt = 0u32;
    let mut r_th_sum = 0.0f32;
    let mut r_th_cnt = 0u32;

    let z_belly_lo = pelvis[2] + 0.02;
    let z_belly_hi = spine4[2] - 0.03;
    let z_rib_lo = spine1[2] + 0.04;
    let z_rib_hi = rig.bind_pos[B_SPINE5][2];
    let z_th_lo = l_calf[2].min(r_calf[2]) + 0.10;
    let z_th_hi = l_thigh[2].max(r_thigh[2]) - 0.06;

    for (i, &v) in verts_ped_obj.iter().enumerate() {
        if !v_is_finite(v) {
            continue;
        }
        let m = masks.get(i).copied().unwrap_or(0);
        let z = v[2];

        // Belly & waist: non-breast vertices between pelvis and lower chest
        if z >= z_belly_lo
            && z <= z_belly_hi
            && abs_f32(v[0] - spine1[0]) <= 0.19
            && (m & (MR_REGION_BREAST_L | MR_REGION_BREAST_R)) == 0
        {
            let ax = abs_f32(v[0] - spine1[0]);
            if ax > belly_max_x {
                belly_max_x = ax;
            }
            if v[1] > spine1[1] + 0.02 {
                if v[1] > belly_max_y {
                    belly_max_y = v[1];
                }
                belly_sum_z += z;
                belly_cnt += 1;
            }
        }

        // Ribcage lateral radius (excluding arms beyond 0.22m and breasts)
        if z >= z_rib_lo
            && z <= z_rib_hi
            && (m & (MR_REGION_BREAST_L | MR_REGION_BREAST_R)) == 0
        {
            let dx = v[0] - spine4[0];
            let dy = v[1] - spine4[1];
            let rr = sqrt_f32(dx * dx + dy * dy);
            if rr < 0.20 && rr > rib_max_r {
                rib_max_r = rr;
            }
        }

        // Pelvis/hips lateral extent
        if abs_f32(z - pelvis[2]) <= 0.08 {
            let ax = abs_f32(v[0] - pelvis[0]);
            if ax < 0.26 && ax > pel_max_x {
                pel_max_x = ax;
            }
        }

        // Thigh radial thickness around L/R thigh bone axes
        if z >= z_th_lo && z <= z_th_hi {
            if v[0] < pelvis[0] - 0.01 {
                let q = closest_point_on_seg(v, l_thigh, l_calf);
                let d = v_len(v_sub(v, q));
                if d > 0.04 && d < 0.16 {
                    l_th_sum += d;
                    l_th_cnt += 1;
                }
            } else if v[0] > pelvis[0] + 0.01 {
                let q = closest_point_on_seg(v, r_thigh, r_calf);
                let d = v_len(v_sub(v, q));
                if d > 0.04 && d < 0.16 {
                    r_th_sum += d;
                    r_th_cnt += 1;
                }
            }
        }
    }

    if belly_cnt >= 16 && belly_max_y.is_finite() {
        let belly_z = belly_sum_z / (belly_cnt as f32);
        let front_r = belly_max_y - spine1[1];
        let lat_r = belly_max_x * 0.85;
        let br = front_r.max(lat_r).clamp(0.105, 0.165);
        prof.belly_r = br;
        prof.belly_off = [
            0.0,
            ((belly_max_y - br * 0.72) - spine1[1]).clamp(0.0, 0.10),
            (belly_z - spine1[2]).clamp(-0.06, 0.10),
        ];
    }
    if rib_max_r > 0.08 {
        prof.ribcage_r = (rib_max_r * 0.94).clamp(0.10, 0.165);
    }
    if pel_max_x > 0.12 {
        prof.pelvis_r = (pel_max_x * 0.62).clamp(0.10, 0.155);
        prof.pelvis_half_w = (pel_max_x - prof.pelvis_r).clamp(0.04, 0.11);
    }
    if l_th_cnt >= 16 {
        prof.l_thigh_r = ((l_th_sum / l_th_cnt as f32) * 1.12).clamp(0.072, 0.135);
    }
    if r_th_cnt >= 16 {
        prof.r_thigh_r = ((r_th_sum / r_th_cnt as f32) * 1.12).clamp(0.072, 0.135);
    }

    prof.from_live_mesh = lb_ok || rb_ok || lg_ok || rg_ok || belly_cnt >= 16;
    prof.from_live_mesh.then_some(prof)
}

impl PedBindRig {
    /// Standard floor-origin humanoid bind rig (used as fallback and for offline unit tests).
    pub fn default_humanoid() -> Self {
        let mut rig = Self {
            present: [true; NUM_CANON_BONES],
            bind_pos: [[0.0; 3]; NUM_CANON_BONES],
            bind_rot: [Quat::IDENTITY; NUM_CANON_BONES],
            bind_local_rot: [Quat::IDENTITY; NUM_CANON_BONES],
            real_parent_canon: [u8::MAX; NUM_CANON_BONES],
            real_parent_bind_rot: [Quat::IDENTITY; NUM_CANON_BONES],
            pelvis_z: 0.96,
            ankle_z: 0.08,
            hip_above_ankle: 0.88,
            l_upper_arm: 0.29,
            l_forearm: 0.25,
            r_upper_arm: 0.29,
            r_forearm: 0.25,
            l_thigh: 0.44,
            l_calf: 0.43,
            r_thigh: 0.44,
            r_calf: 0.43,
            hand_f0: [[-0.7071, 0.0, -0.7071], [0.7071, 0.0, -0.7071]],
            hand_palm_n0: [[0.7071, 0.0, -0.7071], [-0.7071, 0.0, -0.7071]],
            body_surface: BodySurfaceProfile {
                ribcage_r: 0.114,
                belly_off: [0.0, 0.035, 0.025],
                belly_r: 0.112,
                l_breast_off: [-0.075, 0.098, 0.008],
                l_breast_r: 0.096,
                r_breast_off: [0.075, 0.098, 0.008],
                r_breast_r: 0.096,
                pelvis_half_w: 0.068,
                pelvis_r: 0.116,
                l_glute_off: [-0.072, -0.076, -0.045],
                l_glute_r: 0.108,
                r_glute_off: [0.072, -0.076, -0.045],
                r_glute_r: 0.108,
                l_thigh_r: 0.084,
                r_thigh_r: 0.084,
                from_live_mesh: false,
            },
            am_scale: 1.0,
        };
        rig.bind_pos[B_ROOT] = [0.0, 0.0, 0.0];
        rig.bind_pos[B_PELVIS] = [0.0, 0.0, 0.96];
        rig.bind_pos[B_SPINE0] = [0.0, 0.0, 1.00];
        rig.bind_pos[B_SPINE1] = [0.0, 0.0, 1.08];
        rig.bind_pos[B_SPINE2] = [0.0, 0.0, 1.16];
        rig.bind_pos[B_SPINE3] = [0.0, 0.0, 1.24];
        rig.bind_pos[B_SPINE4] = [0.0, 0.0, 1.32];
        rig.bind_pos[B_SPINE5] = [0.0, 0.0, 1.40];
        rig.bind_pos[B_NECK0] = [0.0, 0.0, 1.46];
        rig.bind_pos[B_NECK1] = [0.0, 0.0, 1.51];
        rig.bind_pos[B_NECK2] = [0.0, 0.0, 1.56];
        rig.bind_pos[B_HEAD] = [0.0, 0.0, 1.62];

        // A-pose arms (~45 deg down from horizontal)
        rig.bind_pos[B_L_CLAVICLE] = [-0.05, 0.0, 1.40];
        rig.bind_pos[B_L_UPPER_ARM] = [-0.17, 0.0, 1.39];
        rig.bind_pos[B_L_FOREARM] = [-0.37, 0.0, 1.18];
        rig.bind_pos[B_L_HAND] = [-0.55, 0.0, 1.00];

        rig.bind_pos[B_R_CLAVICLE] = [0.05, 0.0, 1.40];
        rig.bind_pos[B_R_UPPER_ARM] = [0.17, 0.0, 1.39];
        rig.bind_pos[B_R_FOREARM] = [0.37, 0.0, 1.18];
        rig.bind_pos[B_R_HAND] = [0.55, 0.0, 1.00];

        // Standing legs
        rig.bind_pos[B_L_THIGH] = [-0.095, 0.0, 0.94];
        rig.bind_pos[B_L_CALF] = [-0.095, 0.0, 0.50];
        rig.bind_pos[B_L_FOOT] = [-0.095, 0.0, 0.08];
        rig.bind_pos[B_L_TOE0] = [-0.095, 0.14, 0.02];

        rig.bind_pos[B_R_THIGH] = [0.095, 0.0, 0.94];
        rig.bind_pos[B_R_CALF] = [0.095, 0.0, 0.50];
        rig.bind_pos[B_R_FOOT] = [0.095, 0.0, 0.08];
        rig.bind_pos[B_R_TOE0] = [0.095, 0.14, 0.02];

        // Realistic A-pose finger bind positions (matching GTA VI's slightly relaxed palm-inward
        // rest curl along `f0 = [side * 0.707, 0, -0.707]` and `palm = [-side * 0.707, 0, -0.707]`)
        for hand in 0..2usize {
            let side = if hand == 0 { -1.0f32 } else { 1.0f32 };
            let h_pos = rig.bind_pos[if hand == 0 { B_L_HAND } else { B_R_HAND }];
            let base = if hand == 0 { B_L_FINGER_BASE } else { B_R_FINGER_BASE };
            let f0 = [side * 0.7071, 0.0, -0.7071];
            let p0 = [-side * 0.7071, 0.0, -0.7071];
            // Thumb (0): angled forward (+Y) and slightly inward
            rig.bind_pos[base + 0] = v_add(h_pos, [side * 0.020, 0.028, -0.020]);
            rig.bind_pos[base + 1] = v_add(rig.bind_pos[base + 0], [side * 0.018, 0.026, -0.018]);
            rig.bind_pos[base + 2] = v_add(rig.bind_pos[base + 1], [side * 0.010, 0.020, -0.016]);
            // Index (1), Middle (2), Ring (3), Pinky (4)
            let y_offs = [0.024f32, 0.000, -0.020, -0.040];
            for fi in 0..4usize {
                let b = base + (fi + 1) * 3;
                let kn = v_add(v_add(h_pos, v_scale(f0, 0.080)), [0.0, y_offs[fi], 0.0]);
                let mid = v_add(kn, v_add(v_scale(f0, 0.032), v_scale(p0, 0.006)));
                let dst = v_add(mid, v_add(v_scale(f0, 0.024), v_scale(p0, 0.012)));
                rig.bind_pos[b + 0] = kn;
                rig.bind_pos[b + 1] = mid;
                rig.bind_pos[b + 2] = dst;
            }
        }

        rig.recompute_metrics();
        rig
    }

    /// Recomputes limb lengths and bind-local rotations from `bind_pos` & `bind_rot`.
    pub fn recompute_metrics(&mut self) {
        let seg = |a: usize, b: usize, fallback: f32| -> f32 {
            if self.present[a] && self.present[b] {
                let d = v_len(v_sub(self.bind_pos[b], self.bind_pos[a]));
                if d.is_finite() && d > 0.08 && d < 0.90 {
                    return d;
                }
            }
            fallback
        };
        let min_ankle = if self.present[B_L_FOOT] && self.present[B_R_FOOT] {
            self.bind_pos[B_L_FOOT][2].min(self.bind_pos[B_R_FOOT][2])
        } else if self.present[B_L_FOOT] {
            self.bind_pos[B_L_FOOT][2]
        } else if self.present[B_R_FOOT] {
            self.bind_pos[B_R_FOOT][2]
        } else {
            -0.92
        };
        // NEVER clamp ankle_z to positive [0.02..0.20]: GTA VI's crSkeleton origin sits at waist
        // height (GROUND_LOCAL = -1.0 m), so SKEL_L/R_Foot live at z ≈ -0.92 m!
        self.ankle_z = if min_ankle.is_finite() && min_ankle > -2.5 && min_ankle < 2.5 {
            min_ankle
        } else {
            -0.92
        };
        let pel_z = if self.present[B_PELVIS] && self.bind_pos[B_PELVIS][2].is_finite() {
            self.bind_pos[B_PELVIS][2]
        } else {
            self.ankle_z + 0.90
        };
        self.pelvis_z = pel_z;
        let span = self.pelvis_z - self.ankle_z;
        self.hip_above_ankle = if span.is_finite() && span > 0.40 && span < 1.50 {
            span
        } else {
            0.88
        };
        self.l_upper_arm = seg(B_L_UPPER_ARM, B_L_FOREARM, 0.29);
        self.l_forearm = seg(B_L_FOREARM, B_L_HAND, 0.25);
        self.r_upper_arm = seg(B_R_UPPER_ARM, B_R_FOREARM, 0.29);
        self.r_forearm = seg(B_R_FOREARM, B_R_HAND, 0.25);
        self.l_thigh = seg(B_L_THIGH, B_L_CALF, 0.44);
        self.l_calf = seg(B_L_CALF, B_L_FOOT, 0.43);
        self.r_thigh = seg(B_R_THIGH, B_R_CALF, 0.44);
        self.r_calf = seg(B_R_CALF, B_R_FOOT, 0.43);

        for b in 0..NUM_CANON_BONES {
            if self.real_parent_canon[b] == u8::MAX {
                if let Some(p) = CANON_PARENT[b] {
                    self.real_parent_canon[b] = p as u8;
                    self.real_parent_bind_rot[b] = self.bind_rot[p];
                }
            }
            self.bind_local_rot[b] = self.real_parent_bind_rot[b].conj().mul(self.bind_rot[b]);
        }

        // Derive exact per-hand `(fingers_dir, palm_inward_dir)` from live `crSkeletonData`
        // (`SKEL_*_Hand -> SKEL_*_Finger21 -> SKEL_*_Finger23`, matching GTA VI's `hand_rest`!),
        // cross-checked against the Index->Pinky knuckle vector so `palm_n0` ALWAYS points
        // strictly inward toward the palm on BOTH Left and Right hands!
        for hand in 0..2usize {
            let side = if hand == 0 { -1.0f32 } else { 1.0f32 };
            let (b_farm, b_hand, fbase) = if hand == 0 {
                (B_L_FOREARM, B_L_HAND, B_L_FINGER_BASE)
            } else {
                (B_R_FOREARM, B_R_HAND, B_R_FINGER_BASE)
            };
            let b_idx0 = fbase + 3;  // Finger11 (Index proximal knuckle)
            let b_mid0 = fbase + 6;  // Finger21 (Middle proximal knuckle)
            let b_mid2 = fbase + 8;  // Finger23 (Middle distal tip)
            let b_pnk0 = fbase + 12; // Finger41 (Pinky proximal knuckle)

            let f0 = self.bind_dir(
                b_hand,
                b_mid0,
                self.bind_dir(b_farm, b_hand, [side * 0.7071, 0.0, -0.7071]),
            );

            // Knuckle-plane palm normal (`across = Index - Pinky`, forward `+Y` in A-pose):
            // Left: cross(f0, across) points down-inward; Right: cross(across, f0) points down-inward!
            let palm_knuckle = if self.present[b_idx0] && self.present[b_pnk0] {
                let across = v_sub(self.bind_pos[b_idx0], self.bind_pos[b_pnk0]);
                if v_len(across) > 0.015 {
                    let raw = if hand == 0 {
                        v_cross(f0, across)
                    } else {
                        v_cross(across, f0)
                    };
                    let ortho = v_sub(raw, v_scale(f0, v_dot(raw, f0)));
                    v_norm(ortho)
                } else {
                    None
                }
            } else {
                None
            };

            // Rest finger curl direction (`Finger23 - Finger21` orthogonalized against `f0`):
            let palm_curl = if self.present[b_mid0] && self.present[b_mid2] {
                let curl = v_sub(self.bind_pos[b_mid2], self.bind_pos[b_mid0]);
                let ortho = v_sub(curl, v_scale(f0, v_dot(curl, f0)));
                if v_len(ortho) > 0.008 {
                    v_norm(ortho)
                } else {
                    None
                }
            } else {
                None
            };

            let palm_n0 = match (palm_knuckle, palm_curl) {
                (Some(pk), _) => pk,
                (None, Some(pc)) => pc,
                (None, None) => {
                    let def = [-side * 0.7071, 0.0, -0.7071];
                    v_norm(v_sub(def, v_scale(f0, v_dot(def, f0))))
                        .unwrap_or([0.0, 0.0, -1.0])
                }
            };
            self.hand_f0[hand] = f0;
            self.hand_palm_n0[hand] = palm_n0;
        }

        if !self.body_surface.from_live_mesh {
            self.body_surface = BodySurfaceProfile::default_for_rig(self);
        }
    }

    #[inline]
    fn bind_dir(&self, a: usize, b: usize, fallback: [f32; 3]) -> [f32; 3] {
        if self.present[a] && self.present[b] {
            if let Some(u) = v_norm(v_sub(self.bind_pos[b], self.bind_pos[a])) {
                return u;
            }
        }
        fallback
    }
}

/// Verified GTA VI `FacialTranslation` channel outputs (21 channels driven from VaM `Face` layer).
pub const NUM_RAGE_FACE_OUTPUTS: usize = 21;

/// `(joaat_id, is_pair, channel_value_x, channel_value_y)` ready for `crFrame` write.
#[derive(Clone, Copy, Debug, Default)]
pub struct RageFaceWrite {
    #[allow(dead_code)]
    pub id: u32,
    pub is_pair: bool,
    pub x: f32,
    pub y: f32,
}

/// Solved single-frame pose ready to publish into `rage_anim`'s lock-free ring buffer.
#[derive(Clone, Copy, Debug)]
pub struct SolvedPose {
    /// Bitmask of valid bones (`bit b` for `0..58`, stored as `u64`).
    pub bone_mask: u64,
    /// Exact RAGE 9 local bone rotations (`BoneRotation` track in `crFrame`).
    pub local_rot: [Quat; NUM_CANON_BONES],
    /// Character-space world rotation deltas (`target_obj = world_delta[b] * bind_rot[b]`),
    /// used by the `crSkeleton_UpdateObjects` fallback and diagnostics.
    pub world_delta: [Quat; NUM_CANON_BONES],
    /// Root / pelvis translation delta in RAGE 9 character Z-up meters.
    pub root_delta: [f32; 3],
    /// Whether `face_writes` should be applied to `FacialTranslation` + switches.
    pub face_active: bool,
    pub face_writes: [RageFaceWrite; NUM_RAGE_FACE_OUTPUTS],
    /// Live posed 10-capsule self-body colliders (published cross-slot in Paired mode so Partner
    /// hands, forearms & riding thighs avoid slicing through this ped's body!).
    pub self_colliders: SelfBodyColliders,
    pub has_self_colliders: bool,
}

impl Default for SolvedPose {
    fn default() -> Self {
        Self {
            bone_mask: 0,
            local_rot: [Quat::IDENTITY; NUM_CANON_BONES],
            world_delta: [Quat::IDENTITY; NUM_CANON_BONES],
            root_delta: [0.0; 3],
            face_active: false,
            face_writes: [RageFaceWrite::default(); NUM_RAGE_FACE_OUTPUTS],
            self_colliders: [SelfBodyCapsule::EMPTY; 10],
            has_self_colliders: false,
        }
    }
}

/// Analytical Law-of-Cosines 2-bone IK solver with soft-reach compression (`0.985 * (l1 + l2)`).
///
/// Returns `(mid_joint_pos, clamped_end_pos, plane_normal)` — guaranteed finite, zero NaNs,
/// zero hyperextension popping even when a VaM target exceeds the ped's reach.
pub fn solve_two_bone_ik(
    p0: [f32; 3],
    pt: [f32; 3],
    pole_hint: [f32; 3],
    l1: f32,
    l2: f32,
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let l1 = l1.max(0.05);
    let l2 = l2.max(0.05);
    let raw_vec = v_sub(pt, p0);
    let raw_dist = v_len(raw_vec);
    let max_reach = 0.985 * (l1 + l2);
    let min_reach = (abs_f32(l1 - l2) + 0.06).min(max_reach * 0.45);

    let dir = v_norm(raw_vec).unwrap_or([0.0, 0.0, -1.0]);
    // Smooth soft-reach saturation above 93% extension so elbows/knees never snap straight.
    let soft_start = 0.93 * (l1 + l2);
    let d = if raw_dist <= min_reach {
        min_reach
    } else if raw_dist > soft_start {
        let excess = raw_dist - soft_start;
        let span = max_reach - soft_start;
        soft_start + span * (excess / (excess + span))
    } else {
        raw_dist
    };

    let p_end = v_add(p0, v_scale(dir, d));

    // Law of cosines for angle at p0 between `dir` and upper segment `l1`.
    let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-0.9995, 0.9995);
    let sin_a = sqrt_f32((1.0 - cos_a * cos_a).max(0.0));

    // Project pole hint orthogonal to `dir`.
    let pole_raw = v_sub(pole_hint, p0);
    let pole_proj = v_sub(pole_raw, v_scale(dir, v_dot(pole_raw, dir)));
    let bend_dir = v_norm(pole_proj).unwrap_or_else(|| {
        let fallback = if abs_f32(dir[1]) < 0.85 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        v_norm(v_cross(dir, fallback)).unwrap_or([1.0, 0.0, 0.0])
    });

    let p_mid = v_add(p0, v_add(v_scale(dir, l1 * cos_a), v_scale(bend_dir, l1 * sin_a)));
    let plane_normal = v_norm(v_cross(dir, bend_dir)).unwrap_or([1.0, 0.0, 0.0]);
    (p_mid, p_end, plane_normal)
}

/// Lightweight stateful temporal filter for the 4 limb IK bend-plane poles (`L_Arm`, `R_Arm`,
/// `L_Leg`, `R_Leg`), stored in parent-body local space (chest-local for arms, pelvis-local for
/// legs) using exact `shortest_arc(prev_dir, dir)` parallel transport so `|pp| == 1.0` always —
/// zero lag during fast spins, zero collinearity dropouts, zero 1-frame elbow/knee snaps!
#[derive(Clone, Copy, Debug)]
pub struct LimbIkTemporalState {
    pub prev_dir_local: [[f32; 3]; 4],
    pub prev_pole_local: [[f32; 3]; 4],
    /// Smoothly filtered wrist clearance push-out displacement (`L`, `R`) in chest-local space so
    /// hands glide effortlessly over skin boundaries without snagging or popping!
    pub prev_hand_push_local: [[f32; 3]; 2],
    pub valid_mask: u8,
    pub hand_push_mask: u8,
    pub last_time_sec: f32,
}

impl LimbIkTemporalState {
    pub const EMPTY: Self = Self {
        prev_dir_local: [[0.0; 3]; 4],
        prev_pole_local: [[0.0; 3]; 4],
        prev_hand_push_local: [[0.0; 3]; 2],
        valid_mask: 0,
        hand_push_mask: 0,
        last_time_sec: -1.0,
    };

    #[inline]
    pub fn reset(&mut self) {
        self.valid_mask = 0;
        self.hand_push_mask = 0;
        self.last_time_sec = -1.0;
    }

    /// Computes clean `dt_sec` from `clip_time_sec`, preserving continuity across smooth loop wraps
    /// and resetting stale history on seeks (`|dt| > 0.25 s`).
    #[inline]
    fn begin_step(&mut self, clip_time_sec: f32, duration_sec: f32) -> f32 {
        if self.last_time_sec < 0.0 || !clip_time_sec.is_finite() {
            self.valid_mask = 0;
            self.hand_push_mask = 0;
            self.last_time_sec = clip_time_sec;
            return 1.0 / 30.0;
        }
        let raw_dt = clip_time_sec - self.last_time_sec;
        self.last_time_sec = clip_time_sec;
        if raw_dt >= 0.0 && raw_dt <= 0.25 {
            return raw_dt.clamp(0.002, 0.06);
        }
        // Smooth loop wrap from `duration_sec -> 0.0`
        if raw_dt < 0.0 && duration_sec > 0.2 {
            let wrap_dt = raw_dt + duration_sec;
            if wrap_dt >= 0.0 && wrap_dt <= 0.25 {
                return wrap_dt.clamp(0.002, 0.06);
            }
        }
        // Seek or clip jump: clear stale history so there is zero ghost interpolation.
        self.valid_mask = 0;
        self.hand_push_mask = 0;
        1.0 / 30.0
    }
}

/// Exact singularity-free orthonormal hinge-plane orientation mapping bind segment `(d0, h0)`
/// onto posed segment `(d, h)` (zero `shortest_arc` antipodal twist, zero `±180 deg` clamp cliff!).
#[inline]
fn align_hinge_segment(d0: [f32; 3], h0: [f32; 3], d: [f32; 3], h: [f32; 3]) -> Quat {
    let Some(d0_u) = v_norm(d0) else { return Quat::IDENTITY; };
    let Some(d_u) = v_norm(d) else { return Quat::IDENTITY; };
    let Some(h0_u) = v_norm(v_sub(h0, v_scale(d0_u, v_dot(h0, d0_u)))) else {
        return Quat::shortest_arc(d0_u, d_u);
    };
    let Some(h_u) = v_norm(v_sub(h, v_scale(d_u, v_dot(h, d_u)))) else {
        return Quat::shortest_arc(d0_u, d_u);
    };
    let b0 = v_cross(h0_u, d0_u);
    let b1 = v_cross(h_u, d_u);
    Quat::from_basis_to_basis([d0_u, b0, h0_u], [d_u, b1, h_u])
}

/// C1 singularity-free anatomical pole resolver with parallel-transport temporal smoothing:
/// - Smoothly blends `raw_pole_hint` toward anatomical `ref_dir` via C1 soft hemisphere &
///   collinearity weights (ZERO 180-deg flip cliff behind `-ref_u`!).
/// - When `limb_dir` passes through `ref_dir` (collinear reference), parallel-transported
///   `prev_pole` glides cleanly across the singularity with 0-deg jump.
/// - Rate-limits the bend-plane normal angular velocity in parent-body local space so whole-body
///   spins have zero lag while noisy pole jitter cannot snap elbows or knees!
pub fn resolve_smooth_pole(
    p0: [f32; 3],
    limb_dir: [f32; 3],
    raw_pole_hint: Option<[f32; 3]>,
    ref_dir: [f32; 3],
    parent_rot: Quat,
    is_knee: bool,
    limb_idx: usize,
    temporal: Option<(&mut LimbIkTemporalState, f32)>,
) -> [f32; 3] {
    let dir = v_norm(limb_dir).unwrap_or([0.0, 0.0, -1.0]);

    // 1. Exact Riemannian parallel transport of previous frame's body-local `(dir, pole)` onto
    //    the current `dir` tangent plane via `shortest_arc(prev_dir, dir)` — guarantees `|pp| == 1`
    //    with ZERO dropout even when `dir` passes straight through the old pole direction!
    let prev_world_perp = temporal.as_ref().and_then(|(st, _)| {
        if (st.valid_mask & (1u8 << limb_idx)) == 0 {
            return None;
        }
        let prev_dir_w = v_norm(parent_rot.rotate(st.prev_dir_local[limb_idx]))?;
        let prev_pole_w = v_norm(parent_rot.rotate(st.prev_pole_local[limb_idx]))?;
        let transported = Quat::shortest_arc(prev_dir_w, dir).rotate(prev_pole_w);
        let pp = v_sub(transported, v_scale(dir, v_dot(transported, dir)));
        v_norm(pp)
    });

    // 2. Singularity-free anatomical reference orthogonal to `dir`.
    let ref_proj = v_sub(ref_dir, v_scale(dir, v_dot(ref_dir, dir)));
    let ref_len = v_len(ref_proj);
    let ref_u = if ref_len > 0.18 {
        v_scale(ref_proj, 1.0 / ref_len)
    } else if let Some(pp) = prev_world_perp {
        if ref_len > 0.02 {
            let ru = v_scale(ref_proj, 1.0 / ref_len);
            let a = smoothstep01((ref_len - 0.02) / 0.16);
            // Only pull toward ru if it agrees with pp, avoiding a 180-deg flip at collinearity.
            let ru_aligned = if v_dot(ru, pp) >= 0.0 || is_knee { ru } else { v_scale(ru, -1.0) };
            v_norm(v_add(v_scale(pp, 1.0 - a), v_scale(ru_aligned, a))).unwrap_or(pp)
        } else {
            pp
        }
    } else if ref_len > 1e-4 {
        v_scale(ref_proj, 1.0 / ref_len)
    } else {
        let fb = if abs_f32(dir[1]) < 0.85 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        v_norm(v_sub(fb, v_scale(dir, v_dot(fb, dir)))).unwrap_or([0.0, 1.0, 0.0])
    };

    // 3. C1 soft projection of raw VaM pole (NEVER discontinuous behind `-ref_u`!).
    let target_u = if let Some(ph) = raw_pole_hint.filter(|p| v_is_finite(*p)) {
        let raw_v = v_sub(ph, p0);
        let raw_p = v_sub(raw_v, v_scale(dir, v_dot(raw_v, dir)));
        let raw_len = v_len(raw_p);
        if raw_len > 0.02 {
            let raw_u = v_scale(raw_p, 1.0 / raw_len);
            let len_w = smoothstep01((raw_len - 0.02) / 0.10);
            let d = v_dot(raw_u, ref_u);
            let hemi_w = if is_knee {
                // Knees: smoothly zero out any raw pole behind `d <= 0.05` so knee ALWAYS stays anterior!
                smoothstep01((d - 0.05) / 0.55)
            } else {
                // Elbows: trust VaM's explicit elbow controller across the full physiological
                // forward/down/outward arc (crucial for kneeling oral/handjob poses like Seg 3!)
                // while still smoothly rejecting completely inverted poles (`d <= -0.75`).
                smoothstep01((d + 0.75) / 0.85)
            };
            let w = (len_w * hemi_w).clamp(0.0, 1.0);
            v_norm(v_add(v_scale(ref_u, 1.0 - w), v_scale(raw_u, w))).unwrap_or(ref_u)
        } else {
            ref_u
        }
    } else {
        ref_u
    };

    // 4. Temporal angular-velocity filter on the circle orthogonal to `dir`.
    let mut final_u = if let (Some(pp), Some((_, dt))) = (prev_world_perp, temporal.as_ref()) {
        let d = v_dot(pp, target_u).clamp(-1.0, 1.0);
        let ang = acos_f32(d);
        if ang > 1e-4 {
            let alpha = *dt / (*dt + 0.045);
            let max_step = 5.5 * (*dt); // ~10.5 deg/frame @ 30Hz (~315 deg/s in body-local space!)
            let step = (ang * alpha).min(max_step);
            let sin_sign = v_dot(v_cross(pp, target_u), dir);
            let signed_step = if sin_sign < 0.0 { -step } else { step };
            let q_step = Quat::from_axis_angle(dir, signed_step);
            v_norm(q_step.rotate(pp)).unwrap_or(target_u)
        } else {
            target_u
        }
    } else {
        target_u
    };

    // 5. Hard anterior guarantee for knees: a human knee MUST NEVER bend backward even during fast transitions.
    if is_knee {
        let d_ant = v_dot(final_u, ref_u);
        if d_ant < 0.25 {
            let pull = (0.30 - d_ant).clamp(0.0, 1.0);
            final_u = v_norm(v_add(v_scale(final_u, 1.0 - pull), v_scale(ref_u, pull))).unwrap_or(ref_u);
        }
    }

    if let Some((st, _)) = temporal {
        let p_inv = parent_rot.conj();
        st.prev_dir_local[limb_idx] = p_inv.rotate(dir);
        st.prev_pole_local[limb_idx] = p_inv.rotate(final_u);
        st.valid_mask |= 1u8 << limb_idx;
    }
    final_u
}

/// Rest-pose orientation of a VaM foot controller in RAGE 9 Z-up:
/// - DAZ G2F standing/high-heel foot controllers (`Girl` in CuddleMocap `012`/`049`) are pitched
///   ~72 deg forward (`+65..75 deg` Unity X -> `-1.25 rad` RAGE X, so raw `+Y` points downward `z < -0.55`).
/// - Flat/seated foot controllers (`TheDUDE` in `012`/`049` with `rot_x = 1..18 deg`) are ALREADY
///   horizontal (`z > -0.45`) — applying `-1.25 rad` to them would pitch the character's shoes
///   72 deg straight down into the pavement!
/// Auto-detects the clip's convention directly from frame 0's un-yawed `LFoot`/`RFoot` rotation.
#[inline]
fn clip_foot_rest_quat(clip: &VamaClip) -> Quat {
    let Some(f0) = clip.frames.first() else {
        return Quat::from_axis_angle([1.0, 0.0, 0.0], -1.25);
    };
    let q_unyaw = Quat::from_rot_z(-clip.anchor_yaw_rad);
    let mut sum_z = 0.0f32;
    let mut n = 0u32;
    for ctrl in [VamCtrl::LFoot, VamCtrl::RFoot] {
        if let Some(slot) = clip.ctrl_slot(ctrl) {
            if let Some(p) = f0.ctrls.get(slot) {
                let rq = q_unyaw.mul(unity_quat_to_rage(Quat::unpack_i16(p.rot_q16).to_array()));
                let fwd = rq.rotate([0.0, 1.0, 0.0]);
                if fwd[2].is_finite() {
                    sum_z += fwd[2];
                    n += 1;
                }
            }
        }
    }
    if n > 0 && (sum_z / (n as f32)) < -0.55 {
        Quat::from_axis_angle([1.0, 0.0, 0.0], -1.25)
    } else {
        Quat::IDENTITY
    }
}

/// Orthonormal alignment quaternion mapping this ped's live GTA VI bind hand frame
/// `(rig.hand_f0, rig.hand_palm_n0)` onto VaM DAZ Genesis 2 Female's A-pose hand rest frame
/// (empirically measured ~42 deg down from horizontal on `lHandControl`/`rHandControl`,
/// eliminating the bogus 45-deg backward wrist bend!).
#[inline]
fn gta_to_vam_hand_rest_quat(side_sign: f32, gta_f0: [f32; 3], gta_palm_n0: [f32; 3]) -> Quat {
    let vam_f0 = v_norm([side_sign * 0.743, 0.0, -0.669]).unwrap_or([side_sign * 0.7071, 0.0, -0.7071]);
    let vam_p0 = v_norm([-side_sign * 0.669, 0.0, -0.743]).unwrap_or([-side_sign * 0.7071, 0.0, -0.7071]);
    let vam_t0 = v_norm(v_cross(vam_f0, vam_p0)).unwrap_or([0.0, 1.0, 0.0]);
    let gta_t0 = v_norm(v_cross(gta_f0, gta_palm_n0)).unwrap_or([0.0, 1.0, 0.0]);
    Quat::from_basis_to_basis([gta_f0, gta_palm_n0, gta_t0], [vam_f0, vam_p0, vam_t0])
}

/// Maps the 16 canonical VaM facial channels onto GTA VI's 21 verified `FacialTranslation` IDs.
fn build_face_writes(face: &[f32; 16]) -> [RageFaceWrite; NUM_RAGE_FACE_OUTPUTS] {
    let jaw_open = face[FACE_JAW_OPEN].clamp(0.0, 1.0);
    let jaw_side = face[FACE_JAW_SIDE].clamp(-0.6, 0.6);
    // In GTA VI FaceEngine: jaw.y < 0 opens the mouth (`-0.67..1.00`); lid < 0 shuts eyelids (`-1..1`).
    let lid_l = -(face[FACE_LID_L].clamp(0.0, 1.0));
    let lid_r = -(face[FACE_LID_R].clamp(0.0, 1.0));
    let squint_l = face[FACE_SQUINT_L].clamp(0.0, 1.0);
    let squint_r = face[FACE_SQUINT_R].clamp(0.0, 1.0);
    let brow_l = face[FACE_BROW_L].clamp(-1.0, 1.0);
    let brow_r = face[FACE_BROW_R].clamp(-1.0, 1.0);
    let cheek_l = face[FACE_CHEEK_L].clamp(0.0, 1.0);
    let cheek_r = face[FACE_CHEEK_R].clamp(0.0, 1.0);
    let smile_l = face[FACE_SMILE_L].clamp(0.0, 0.94);
    let smile_r = face[FACE_SMILE_R].clamp(0.0, 0.86);
    let funnel = face[FACE_FUNNEL].clamp(0.0, 0.93);
    let pucker = face[FACE_PUCKER].clamp(0.0, 1.0);
    let lip_up = face[FACE_LIP_UP].clamp(0.0, 0.99);
    let lip_dn = face[FACE_LIP_DOWN].clamp(0.0, 0.90);

    let one = |id: u32, v: f32| RageFaceWrite { id, is_pair: false, x: v, y: 0.0 };
    [
        RageFaceWrite { id: 0xFFA7_2C3E, is_pair: true, x: jaw_side, y: -jaw_open * 0.65 }, // jaw
        one(0x3CAA_0E93, lid_l),    // lid.a
        one(0xA2DB_6D0A, lid_r),    // lid.b
        one(0x91D2_9CB2, squint_l), // squint.a
        one(0x9DEF_BF9B, squint_r), // squint.b
        one(0x0F6B_4EC1, brow_l),   // brow.a
        one(0x5992_383A, brow_r),   // brow.b
        one(0xD280_E051, cheek_l),  // cheek.a
        one(0xD94D_3CAD, cheek_r),  // cheek.b
        one(0x922D_157A, smile_l),  // smile.a
        one(0xDAA5_FD3F, smile_r),  // smile.b
        one(0xEC20_33EF, funnel),   // funnel.1
        one(0x8004_659D, funnel),   // funnel.2
        one(0xC560_CD5A, funnel),   // funnel.3
        one(0x3CCC_960B, funnel),   // funnel.4
        one(0xEA1A_CBAF, pucker),   // pucker.1
        one(0xC20A_6996, pucker),   // pucker.2
        one(0xBC11_FCBE, pucker),   // pucker.3
        one(0x19D6_49D2, pucker),   // pucker.4
        one(0x69C8_6D97, lip_up),   // lipup.a
        one(0x3F1E_068A, lip_dn),   // lipdown.a
    ]
}

/// Builds real-time VAMMoan PCM RMS lip-sync `FacialTranslation` channel writes (`env` in `0..=1`,
/// `style`: `0=moan, 1=breath, 2=orgasm, 3=kiss, 4=oneliner`).
/// Cleanly skips jaw (`0`) and lip channels (`9..21`) whenever `suppress_oral == true` so Spicy
/// Manager's wide-open oral wraparound ALWAYS wins!
pub fn build_lipsync_face_writes(
    env: f32,
    style: u8,
    suppress_oral: bool,
) -> [RageFaceWrite; NUM_RAGE_FACE_OUTPUTS] {
    let e = if env.is_finite() { env.clamp(0.0, 1.0) } else { 0.0 };
    let mut face = [0.0f32; 16];
    if e > 0.005 {
        match style {
            // Breathing: gentle parted lips & soft jaw drop
            1 => {
                face[FACE_JAW_OPEN] = (e * 0.36).clamp(0.0, 0.45);
                face[FACE_FUNNEL] = (e * 0.30).clamp(0.0, 0.40);
                face[FACE_LIP_UP] = (e * 0.14).clamp(0.0, 0.25);
                face[FACE_LIP_DOWN] = (e * 0.18).clamp(0.0, 0.30);
            }
            // Orgasm: expressive open mouth + eyes slightly squint/shut + brow lift
            2 => {
                face[FACE_JAW_OPEN] = (e * 0.84).clamp(0.0, 0.92);
                face[FACE_FUNNEL] = (e * 0.58).clamp(0.0, 0.72);
                face[FACE_LIP_UP] = (e * 0.46).clamp(0.0, 0.62);
                face[FACE_LIP_DOWN] = (e * 0.54).clamp(0.0, 0.68);
                face[FACE_LID_L] = (e * 0.55).clamp(0.0, 0.68);
                face[FACE_LID_R] = (e * 0.55).clamp(0.0, 0.68);
                face[FACE_SQUINT_L] = (e * 0.48).clamp(0.0, 0.60);
                face[FACE_SQUINT_R] = (e * 0.48).clamp(0.0, 0.60);
                face[FACE_BROW_L] = (e * 0.35).clamp(0.0, 0.45);
                face[FACE_BROW_R] = (e * 0.35).clamp(0.0, 0.45);
            }
            // Kissing: pursed/puckered lips, minimal jaw drop
            3 => {
                face[FACE_JAW_OPEN] = (e * 0.18).clamp(0.0, 0.24);
                face[FACE_PUCKER] = (e * 0.72).clamp(0.0, 0.82);
                face[FACE_FUNNEL] = (e * 0.24).clamp(0.0, 0.35);
                face[FACE_LID_L] = (e * 0.40).clamp(0.0, 0.52);
                face[FACE_LID_R] = (e * 0.40).clamp(0.0, 0.52);
            }
            // One-liners / speech: dynamic jaw + lip separation
            4 => {
                face[FACE_JAW_OPEN] = (e * 0.60).clamp(0.0, 0.72);
                face[FACE_FUNNEL] = (e * 0.42).clamp(0.0, 0.55);
                face[FACE_LIP_UP] = (e * 0.36).clamp(0.0, 0.50);
                face[FACE_LIP_DOWN] = (e * 0.44).clamp(0.0, 0.56);
                face[FACE_BROW_L] = (e * 0.22).clamp(0.0, 0.32);
                face[FACE_BROW_R] = (e * 0.22).clamp(0.0, 0.32);
            }
            // Default: vocal pleasure moans (`Intensity0..4`)
            _ => {
                face[FACE_JAW_OPEN] = (e * 0.66).clamp(0.0, 0.78);
                face[FACE_FUNNEL] = (e * 0.50).clamp(0.0, 0.64);
                face[FACE_PUCKER] = (e * 0.22).clamp(0.0, 0.32);
                face[FACE_LIP_UP] = (e * 0.32).clamp(0.0, 0.48);
                face[FACE_LIP_DOWN] = (e * 0.38).clamp(0.0, 0.52);
                face[FACE_SQUINT_L] = (e * 0.24).clamp(0.0, 0.35);
                face[FACE_SQUINT_R] = (e * 0.24).clamp(0.0, 0.35);
                face[FACE_BROW_L] = (e * 0.20).clamp(0.0, 0.30);
                face[FACE_BROW_R] = (e * 0.20).clamp(0.0, 0.30);
            }
        }
    }
    let mut fw = build_face_writes(&face);
    if suppress_oral {
        fw[0].id = 0;
        for item in &mut fw[9..NUM_RAGE_FACE_OUTPUTS] {
            item.id = 0;
        }
    }
    fw
}

/// Blends live VAMMoan vocal RMS lip-sync cleanly into an existing `SolvedPose::face_writes`
/// array (either replacing an inactive VaM face layer or taking the stronger expression magnitude
/// per DOF so VaM's own Face layer and real-time audio lip-sync harmonize smoothly!).
/// Returns `true` if `face_writes` now contains active DOFs.
pub fn merge_lipsync_into_face_writes(
    face_writes: &mut [RageFaceWrite; NUM_RAGE_FACE_OUTPUTS],
    has_face: bool,
    env: f32,
    style: u8,
    suppress_oral: bool,
) -> bool {
    if !env.is_finite() || env <= 0.005 {
        return has_face;
    }
    let ls = build_lipsync_face_writes(env, style, suppress_oral);
    if !has_face {
        *face_writes = ls;
        return true;
    }
    for i in 0..NUM_RAGE_FACE_OUTPUTS {
        let lw = ls[i];
        if lw.id == 0 {
            continue;
        }
        let cur = &mut face_writes[i];
        if cur.id == 0 {
            *cur = lw;
        } else if cur.is_pair && lw.is_pair {
            // Jaw.y is negative when opening: keep the wider mouth opening!
            if lw.y < cur.y {
                cur.y = lw.y;
            }
        } else {
            // Positive lip/brow/squint weights or negative lid weights: keep stronger magnitude!
            if lw.x < 0.0 && cur.x <= 0.0 {
                if lw.x < cur.x {
                    cur.x = lw.x;
                }
            } else if lw.x > cur.x {
                cur.x = lw.x;
            }
        }
    }
    true
}

/// Computes the unified vertical scale factor shared by BOTH actors during Paired 2-Person
/// playback. Anchors to the taller ped's natural standing leg span against `0.96 m` (standard
/// standing hip-above-ankle — giving `1.000x` exact 1:1 VaM meters for Lucia 0.89m + Jason 0.96m
/// with ZERO vertical compression on seated/standing partners!).
pub fn compute_paired_scale_z(rig_a: &PedBindRig, rig_b: &PedBindRig) -> f32 {
    let max_span = rig_a.hip_above_ankle.max(rig_b.hip_above_ankle);
    (max_span / 0.96).clamp(0.92, 1.15)
}

/// Detects excess standing high-heel lift baked into a VaM clip (e.g. `012 Cyber Striptease`
/// Segment 1 where `Girl` starts standing in 4.1 cm platform boots: `hip_z - min_foot_z = 1.016 m`
/// vs barefoot `0.973..0.976 m` in Segment 2/3!). Subtracting this excess lift keeps barefoot
/// GTA VI peds at true anatomical height during Segment 1 cowgirl (`-4.1 cm` onto Jason's shaft!)
/// while leaving barefoot Segment 2/3 (`0.0..0.1 cm`) and seated/kneeling clips (`0.0 cm`) intact!
pub fn compute_clip_heel_lift_m(clip: &VamaClip) -> f32 {
    if clip.frames.is_empty() {
        return 0.0;
    }
    let sf0 = clip.sample(0.0, Some(false));
    let hip = sf0.ctrls[VamCtrl::Hip as usize];
    let lf = sf0.ctrls[VamCtrl::LFoot as usize];
    let rf = sf0.ctrls[VamCtrl::RFoot as usize];
    if !hip.present || !lf.present || !rf.present {
        return 0.0;
    }
    let hip_z = unity_pos_to_rage(hip.pos_u)[2];
    let lf_z = unity_pos_to_rage(lf.pos_u)[2];
    let rf_z = unity_pos_to_rage(rf.pos_u)[2];
    if !hip_z.is_finite() || !lf_z.is_finite() || !rf_z.is_finite() {
        return 0.0;
    }
    let min_foot_t0 = lf_z.min(rf_z);
    // Require feet near floor at t=0 (rules out seated/jumping starts) and upright standing span.
    if min_foot_t0 - clip.min_foot_z > 0.12 {
        return 0.0;
    }
    let standing_span = hip_z - min_foot_t0;
    if standing_span <= 0.980 {
        return 0.0;
    }
    (standing_span - 0.975).clamp(0.0, 0.065)
}

/// One posed body self-collision capsule (`segment [a, b]`, `radius`, and anatomical outward bias
/// `out_bias`) used for zero-trap body-proportion-aware hand, palm & forearm surface clearance!
#[derive(Clone, Copy, Debug)]
pub struct SelfBodyCapsule {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub radius: f32,
    /// Unit outward normal bias in ped space so points deep inside a capsule ALWAYS exit cleanly
    /// toward the exterior skin surface (anterior+outward on breasts/belly, POSTERIOR+outward on
    /// glutes/butt — NEVER trapping hands inside the pelvis or ribcage!).
    pub out_bias: [f32; 3],
}

impl SelfBodyCapsule {
    pub const EMPTY: Self = Self {
        a: [0.0; 3],
        b: [0.0; 3],
        radius: 0.0,
        out_bias: [0.0, 1.0, 0.0],
    };
}

/// 10-capsule live posed body collider set:
/// `[0]` ribcage/chest, `[1]` belly/abdomen, `[2]` left breast, `[3]` right breast,
/// `[4]` pelvis/hips, `[5]` left glute/butt, `[6]` right glute/butt, `[7]` head,
/// `[8]` left thigh, `[9]` right thigh.
pub type SelfBodyColliders = [SelfBodyCapsule; 10];

/// Partner's live posed 10-capsule body colliders already transformed into THIS actor's skeleton
/// space (`+X` Right, `+Y` Front, `+Z` Up), enabling paired hand/forearm-vs-partner AND
/// cowgirl riding thigh-vs-partner-hip clearance!
#[derive(Clone, Copy, Debug)]
pub struct PartnerBodyColliders {
    pub capsules: SelfBodyColliders,
}

/// Transforms a partner's `SelfBodyColliders` from partner-skeleton space into self-skeleton space
/// given `rel_yaw_rad` (`partner_heading - self_heading`, CCW around `+Z`) and `trans_in_self`
/// (`rot_z(-self_heading) * (partner_world_pos - self_world_pos)`).
pub fn transform_colliders_to_self(
    partner_caps: &SelfBodyColliders,
    rel_yaw_rad: f32,
    trans_in_self: [f32; 3],
) -> PartnerBodyColliders {
    let q = Quat::from_rot_z(rel_yaw_rad);
    let mut out = [SelfBodyCapsule::EMPTY; 10];
    for i in 0..10 {
        let c = partner_caps[i];
        out[i] = SelfBodyCapsule {
            a: v_add(trans_in_self, q.rotate(c.a)),
            b: v_add(trans_in_self, q.rotate(c.b)),
            radius: c.radius,
            out_bias: v_norm(q.rotate(c.out_bias)).unwrap_or([0.0, 1.0, 0.0]),
        };
    }
    PartnerBodyColliders { capsules: out }
}

/// Builds live 10-capsule self-body colliders directly from the posed skeleton (`posed_pos` + `wd`)
/// and `rig.body_surface` (fitted live from `Model Replacement`'s VaM/CBBE body mesh when active,
/// or shoulder-width scaled anatomical defaults on vanilla peds).
pub fn build_self_body_colliders(
    rig: &PedBindRig,
    posed_pos: &[[f32; 3]; NUM_BODY_BONES],
    wd: &[Quat; NUM_CANON_BONES],
) -> SelfBodyColliders {
    let bp = &rig.body_surface;
    let delta_chest = wd[B_SPINE5];
    let delta_belly = wd[B_SPINE1];
    let hip_rot = wd[B_PELVIS];
    let delta_head = wd[B_HEAD];

    let chest_fwd = v_norm(delta_chest.rotate([0.0, 1.0, 0.0])).unwrap_or([0.0, 1.0, 0.0]);
    let chest_left = v_norm(delta_chest.rotate([-1.0, 0.0, 0.0])).unwrap_or([-1.0, 0.0, 0.0]);
    let chest_right = v_scale(chest_left, -1.0);
    let belly_fwd = v_norm(delta_belly.rotate([0.0, 1.0, 0.0])).unwrap_or(chest_fwd);
    let hip_fwd = v_norm(hip_rot.rotate([0.0, 1.0, 0.0])).unwrap_or([0.0, 1.0, 0.0]);
    let hip_back = v_scale(hip_fwd, -1.0);
    let hip_left = v_norm(hip_rot.rotate([-1.0, 0.0, 0.0])).unwrap_or([-1.0, 0.0, 0.0]);
    let hip_right = v_scale(hip_left, -1.0);
    let head_out = v_norm(delta_head.rotate([0.0, 0.65, 0.76])).unwrap_or([0.0, 0.65, 0.76]);

    let chest_ref = posed_pos[B_SPINE4];
    let l_breast = v_add(chest_ref, delta_chest.rotate(bp.l_breast_off));
    let r_breast = v_add(chest_ref, delta_chest.rotate(bp.r_breast_off));

    let belly_a = v_add(posed_pos[B_SPINE1], delta_belly.rotate(bp.belly_off));
    let belly_b = v_add(
        posed_pos[B_SPINE2],
        delta_belly.rotate([bp.belly_off[0], bp.belly_off[1], 0.0]),
    );

    let pel_c = posed_pos[B_PELVIS];
    let pel_l = v_add(pel_c, hip_rot.rotate([-bp.pelvis_half_w, 0.0, -0.020]));
    let pel_r = v_add(pel_c, hip_rot.rotate([bp.pelvis_half_w, 0.0, -0.020]));
    let l_glute = v_add(pel_c, hip_rot.rotate(bp.l_glute_off));
    let r_glute = v_add(pel_c, hip_rot.rotate(bp.r_glute_off));

    let head_c = v_add(posed_pos[B_HEAD], delta_head.rotate([0.0, 0.015, 0.065]));

    let l_th_a = v_add(
        posed_pos[B_L_THIGH],
        v_scale(v_sub(posed_pos[B_L_CALF], posed_pos[B_L_THIGH]), 0.14),
    );
    let l_th_b = v_add(
        posed_pos[B_L_THIGH],
        v_scale(v_sub(posed_pos[B_L_CALF], posed_pos[B_L_THIGH]), 0.86),
    );
    let r_th_a = v_add(
        posed_pos[B_R_THIGH],
        v_scale(v_sub(posed_pos[B_R_CALF], posed_pos[B_R_THIGH]), 0.14),
    );
    let r_th_b = v_add(
        posed_pos[B_R_THIGH],
        v_scale(v_sub(posed_pos[B_R_CALF], posed_pos[B_R_THIGH]), 0.86),
    );

    [
        // [0] Ribcage / Chest
        SelfBodyCapsule {
            a: posed_pos[B_SPINE2],
            b: posed_pos[B_SPINE5],
            radius: bp.ribcage_r,
            out_bias: chest_fwd,
        },
        // [1] Belly / Abdomen
        SelfBodyCapsule {
            a: belly_a,
            b: belly_b,
            radius: bp.belly_r,
            out_bias: belly_fwd,
        },
        // [2] Left Breast (anterior + left outward)
        SelfBodyCapsule {
            a: l_breast,
            b: l_breast,
            radius: bp.l_breast_r,
            out_bias: v_norm(v_add(chest_fwd, v_scale(chest_left, 0.55))).unwrap_or(chest_fwd),
        },
        // [3] Right Breast (anterior + right outward)
        SelfBodyCapsule {
            a: r_breast,
            b: r_breast,
            radius: bp.r_breast_r,
            out_bias: v_norm(v_add(chest_fwd, v_scale(chest_right, 0.55))).unwrap_or(chest_fwd),
        },
        // [4] Pelvis / Hips
        SelfBodyCapsule {
            a: pel_l,
            b: pel_r,
            radius: bp.pelvis_r,
            out_bias: hip_fwd,
        },
        // [5] Left Glute / Butt (POSTERIOR + left outward — NEVER traps hands into pelvis!)
        SelfBodyCapsule {
            a: l_glute,
            b: l_glute,
            radius: bp.l_glute_r,
            out_bias: v_norm(v_add(hip_back, v_scale(hip_left, 0.48))).unwrap_or(hip_back),
        },
        // [6] Right Glute / Butt (POSTERIOR + right outward)
        SelfBodyCapsule {
            a: r_glute,
            b: r_glute,
            radius: bp.r_glute_r,
            out_bias: v_norm(v_add(hip_back, v_scale(hip_right, 0.48))).unwrap_or(hip_back),
        },
        // [7] Head
        SelfBodyCapsule {
            a: head_c,
            b: head_c,
            radius: 0.106,
            out_bias: head_out,
        },
        // [8] Left Thigh (outer left + slight anterior)
        SelfBodyCapsule {
            a: l_th_a,
            b: l_th_b,
            radius: bp.l_thigh_r,
            out_bias: v_norm(v_add(hip_left, v_scale(hip_fwd, 0.35))).unwrap_or(hip_left),
        },
        // [9] Right Thigh (outer right + slight anterior)
        SelfBodyCapsule {
            a: r_th_a,
            b: r_th_b,
            radius: bp.r_thigh_r,
            out_bias: v_norm(v_add(hip_right, v_scale(hip_fwd, 0.35))).unwrap_or(hip_right),
        },
    ]
}

/// Closest point on finite segment `[a, b]` to `p`.
#[inline]
fn closest_point_on_seg(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    let ab = v_sub(b, a);
    let len2 = v_dot(ab, ab);
    if len2 < 1e-10 {
        return a;
    }
    let t = (v_dot(v_sub(p, a), ab) / len2).clamp(0.0, 1.0);
    v_add(a, v_scale(ab, t))
}

/// Computes a zero-trap, `C¹`-smooth outward projection pushing `p` cleanly clear of all
/// overlapping `capsules` by `margin` meters using 4-pass Gauss-Seidel sequential projection:
/// - Each capsule uses its own anatomical `cap.out_bias` (anterior on breasts/belly/chest,
///   **posterior on glutes/butt**, outward on hips/thighs) blended gently with `approach_bias`
///   only when congruent (`dot > -0.2`) so hands on the butt NEVER get pulled forward into the
///   pelvis and hands crossing a breast centerline NEVER hit an antipodal normal flip!
pub fn push_point_outside_capsules(
    p: [f32; 3],
    capsules: &[SelfBodyCapsule],
    margin: f32,
    approach_bias: [f32; 3],
    max_push: f32,
) -> [f32; 3] {
    const BUF: f32 = 0.025;
    let mut cur = p;
    for _iter in 0..4 {
        let mut iter_moved = 0.0f32;
        for cap in capsules {
            let q = closest_point_on_seg(cur, cap.a, cap.b);
            let d = v_sub(cur, q);
            let dist = v_len(d);
            let r_eff = cap.radius + margin;
            if dist >= r_eff + BUF {
                continue;
            }
            let push_mag = if dist <= r_eff - BUF {
                r_eff - dist
            } else {
                let u = (r_eff + BUF - dist) / (2.0 * BUF);
                u * u * BUF
            };
            // Combine capsule's own exterior bias with congruent approach_bias so points deep
            // inside breasts/belly exit forward+outward and points inside glutes exit backward+outward!
            let app_w = if v_dot(approach_bias, cap.out_bias) > -0.15 { 0.30 } else { 0.0 };
            let ext_dir = v_norm(v_add(cap.out_bias, v_scale(approach_bias, app_w)))
                .unwrap_or(cap.out_bias);
            // Smoothly bias near the capsule centerline (`0.055 m` cushion) to prevent 180° flips.
            let biased = v_add(d, v_scale(ext_dir, 0.055));
            let n = v_norm(biased).unwrap_or(ext_dir);
            cur = v_add(cur, v_scale(n, push_mag));
            iter_moved += push_mag;
        }
        if iter_moved < 1e-4 {
            break;
        }
    }
    let net = v_sub(cur, p);
    let net_len = v_len(net);
    if net_len > max_push && net_len > 1e-6 {
        v_add(p, v_scale(net, max_push / net_len))
    } else {
        cur
    }
}

/// Solves a full-body GTA VI pose (`SolvedPose`) statelessly from a sampled VaM Timeline frame.
#[allow(dead_code)]
pub fn solve_vam_frame(
    clip: &VamaClip,
    frame: &SampledVamFrame,
    rig: &PedBindRig,
    root_motion: RootMotionMode,
    enable_facial: bool,
) -> SolvedPose {
    solve_vam_frame_opts(
        clip,
        frame,
        rig,
        root_motion,
        enable_facial,
        None,
        0.0,
        None,
        true,
        0.015,
        None,
        false,
    )
}

/// Solves a full-body GTA VI pose (`SolvedPose`) with optional temporal pole-plane smoothing
/// (`LimbIkTemporalState`) eliminating 100% of elbow & knee snap-rotations across straight limbs,
/// collinear references, and noisy VaM mocap poles!
#[allow(dead_code)]
pub fn solve_vam_frame_with_state(
    clip: &VamaClip,
    frame: &SampledVamFrame,
    rig: &PedBindRig,
    root_motion: RootMotionMode,
    enable_facial: bool,
    temporal: Option<&mut LimbIkTemporalState>,
    clip_time_sec: f32,
) -> SolvedPose {
    solve_vam_frame_opts(
        clip,
        frame,
        rig,
        root_motion,
        enable_facial,
        temporal,
        clip_time_sec,
        None,
        true,
        0.015,
        None,
        false,
    )
}

/// Full-featured solver supporting both Solo (`paired_scale_z = None`, full per-ped ground
/// pinning) and Paired 2-Person (`paired_scale_z = Some(sz)`, shared 1:1 vertical metric space
/// with asymmetric `ground_pin_dz` disabled so Actor A & Partner B keep `< 1.5 cm` vertical
/// contact alignment!).
#[allow(dead_code)]
pub fn solve_vam_frame_full(
    clip: &VamaClip,
    frame: &SampledVamFrame,
    rig: &PedBindRig,
    root_motion: RootMotionMode,
    enable_facial: bool,
    temporal: Option<&mut LimbIkTemporalState>,
    clip_time_sec: f32,
    paired_scale_z: Option<f32>,
) -> SolvedPose {
    solve_vam_frame_opts(
        clip,
        frame,
        rig,
        root_motion,
        enable_facial,
        temporal,
        clip_time_sec,
        paired_scale_z,
        true,
        0.015,
        None,
        false,
    )
}

/// Clamps excessive thoracolumbar backward hyperextension (`+X` pitch in RAGE 9 Z-up) between
/// `hip_rot` and `delta_chest` while preserving full forward flexion (`<= 68 deg`), lateral bend,
/// and axial twist — prevents supine male rigs (e.g. `TheDUDE` lying on his back) from bowing
/// upward into a gymnast bridge!
pub fn clamp_spine_back_extension(hip_rot: Quat, delta_chest: Quat) -> Quat {
    let rel = hip_rot.conj().mul(delta_chest).normalized();
    let (swing, twist) = rel.swing_twist([0.0, 0.0, 1.0]);
    let up = swing.rotate([0.0, 0.0, 1.0]);
    // In RAGE 9 Z-up (`+Y` Forward, `+Z` Up): `up[1] < 0` is BACKWARD spine extension (arching!).
    // Limit backward pitch smoothly to `<= 18 deg` (`sin(18 deg) ≈ 0.309`), preserving lateral
    // lean `up[0]` and full forward flexion (`up[1] >= 0`).
    const MAX_BACK_SIN: f32 = 0.309;
    if up[1] < -MAX_BACK_SIN {
        let clamped_y = -MAX_BACK_SIN;
        let rem_sq = (1.0 - clamped_y * clamped_y).max(1e-4);
        let xz_sq = up[0] * up[0] + up[2] * up[2];
        let clamped_up = if xz_sq > 1e-6 {
            let s = sqrt_f32(rem_sq / xz_sq);
            [up[0] * s, clamped_y, up[2] * s]
        } else {
            [0.0, clamped_y, sqrt_f32(rem_sq)]
        };
        let swing_clamped = Quat::shortest_arc([0.0, 0.0, 1.0], clamped_up);
        hip_rot.mul(swing_clamped.mul(twist)).normalized()
    } else {
        delta_chest
    }
}

/// Retargets a VaM hand target smoothly onto THIS ped's live anatomical skin surface when the VaM
/// animation approaches any of the 5 self-contact zones (L/R breasts, L/R glutes/butt, or
/// pelvic/genital region), eliminating miss-aim and capsule snagging caused by body-size /
/// VaM-CBBE proportion differences!
fn retarget_self_contact_hand(
    hand_adj_vam: [f32; 3],
    chest_rel_target: [f32; 3],
    vam_hip_pos: [f32; 3],
    hip_rot: Quat,
    vam_chest_pos: [f32; 3],
    delta_chest: Quat,
    rig: &PedBindRig,
    posed_pos: &[[f32; 3]; NUM_BODY_BONES],
    self_caps: &SelfBodyColliders,
    extra_margin: f32,
) -> [f32; 3] {
    let bp = &rig.body_surface;
    let live_genital = v_add(
        posed_pos[B_PELVIS],
        hip_rot.rotate([0.0, 0.088 * (bp.pelvis_r / 0.125).clamp(0.85, 1.35), -0.112]),
    );
    let gen_out = v_norm(hip_rot.rotate([0.0, 0.88, 0.22])).unwrap_or([0.0, 1.0, 0.0]);

    // 5 canonical VaM DAZ G2F self-contact zones paired with THIS ped's live mesh-fitted surfaces:
    // `(vam_anchor, vam_r, live_anchor, live_r, live_out_dir)`
    let zones: [([f32; 3], f32, [f32; 3], f32, [f32; 3]); 5] = [
        // 0: Left Breast
        (
            v_add(vam_chest_pos, delta_chest.rotate([-0.082, 0.096, 0.010])),
            0.082,
            self_caps[2].a,
            bp.l_breast_r,
            self_caps[2].out_bias,
        ),
        // 1: Right Breast
        (
            v_add(vam_chest_pos, delta_chest.rotate([0.082, 0.096, 0.010])),
            0.082,
            self_caps[3].a,
            bp.r_breast_r,
            self_caps[3].out_bias,
        ),
        // 2: Left Glute / Butt
        (
            v_add(vam_hip_pos, hip_rot.rotate([-0.078, -0.085, -0.042])),
            0.095,
            self_caps[5].a,
            bp.l_glute_r,
            self_caps[5].out_bias,
        ),
        // 3: Right Glute / Butt
        (
            v_add(vam_hip_pos, hip_rot.rotate([0.078, -0.085, -0.042])),
            0.095,
            self_caps[6].a,
            bp.r_glute_r,
            self_caps[6].out_bias,
        ),
        // 4: Genital / Pubic Zone
        (
            v_add(vam_hip_pos, hip_rot.rotate([0.0, 0.080, -0.108])),
            0.072,
            live_genital,
            0.075 * (bp.pelvis_r / 0.120).clamp(0.85, 1.30),
            gen_out,
        ),
    ];

    let mut best_w = 0.0f32;
    let mut best_target = chest_rel_target;
    let skin_pad = (0.024 + extra_margin * 0.65).clamp(0.014, 0.055);

    for (vam_c, vam_r, live_c, live_r, out_dir) in zones {
        let rel = v_sub(hand_adj_vam, vam_c);
        let d = v_len(rel);
        // Activate smoothly within 22 cm of the canonical zone center!
        let w = smoothstep01((0.22 - d) / 0.13);
        if w <= best_w {
            continue;
        }
        // Preserve the hand's exact stroking direction around the zone while gently biasing
        // near-center points outward so hands NEVER dive through the core of a curvy breast/glute!
        let dir = v_norm(v_add(rel, v_scale(out_dir, 0.040))).unwrap_or(out_dir);
        let target_r = if d <= vam_r {
            // Inside or touching the canonical zone surface -> place right on LIVE outer skin!
            live_r + skin_pad
        } else {
            // Hovering just outside -> map smoothly onto live surface + excess radial clearance
            (live_r + skin_pad) + (d - vam_r) * (live_r / vam_r).clamp(0.85, 1.35)
        };
        best_w = w;
        best_target = v_add(live_c, v_scale(dir, target_r));
    }

    if best_w > 1e-4 {
        [
            chest_rel_target[0] + (best_target[0] - chest_rel_target[0]) * best_w,
            chest_rel_target[1] + (best_target[1] - chest_rel_target[1]) * best_w,
            chest_rel_target[2] + (best_target[2] - chest_rel_target[2]) * best_w,
        ]
    } else {
        chest_rel_target
    }
}

/// Extended full-featured solver with live-mesh body-proportion-aware 10-capsule self + partner
/// hand/palm/forearm/elbow & riding-thigh clearance (`hand_clearance`, `hand_margin_m`,
/// `partner_colliders`), standing high-heel lift compensation, and live oral-face DOF yield!
pub fn solve_vam_frame_opts(
    clip: &VamaClip,
    frame: &SampledVamFrame,
    rig: &PedBindRig,
    root_motion: RootMotionMode,
    enable_facial: bool,
    mut temporal: Option<&mut LimbIkTemporalState>,
    clip_time_sec: f32,
    paired_scale_z: Option<f32>,
    hand_clearance: bool,
    hand_margin_m: f32,
    partner_colliders: Option<&PartnerBodyColliders>,
    suppress_oral_face_dofs: bool,
) -> SolvedPose {
    let dt_sec = if let Some(st) = temporal.as_deref_mut() {
        st.begin_step(clip_time_sec, clip.duration_sec)
    } else {
        1.0 / 30.0
    };
    let mut out = SolvedPose::default();
    let heel_lift_m = compute_clip_heel_lift_m(clip);
    let extra_margin = if hand_margin_m.is_finite() {
        hand_margin_m.clamp(-0.02, 0.08)
    } else {
        0.015
    };

    // Un-yaw rotation aligning frame-0 VaM facing direction onto GTA VI +Y forward.
    let q_unyaw = Quat::from_rot_z(-clip.anchor_yaw_rad);
    // Scale vertically using either the shared paired vertical scale (1:1 between Actor A &
    // Partner B, compensated by any live Appearance Menu height scale `rig.am_scale` so world-space
    // contact stays 1:1 even when Lucia is scaled shorter e.g. 0.942x!) or this ped's natural
    // hip-above-ankle height in Solo mode.
    let vam_hip_above_foot = (VAM_REF_HIP_Z - 0.044).max(0.50);
    let am_s = if paired_scale_z.is_some()
        && rig.am_scale.is_finite()
        && (0.55..=1.80).contains(&rig.am_scale)
    {
        rig.am_scale
    } else {
        1.0
    };
    let inv_am = 1.0 / am_s;
    let scale_z = paired_scale_z
        .map(|s| {
            let base = if s.is_finite() { s.clamp(0.70, 1.35) } else { 1.0 };
            (base * inv_am).clamp(0.70, 1.50)
        })
        .unwrap_or_else(|| (rig.hip_above_ankle / vam_hip_above_foot).clamp(0.70, 1.35));

    // Helper: convert a VaM controller into anchored RAGE 9 Z-up coordinates in the ped's
    // live skeleton Z frame (stripping any standing high-heel lift so barefoot peds land cleanly
    // at true anatomical height in Segment 1 cowgirl while preserving barefoot Segment 3!).
    let ctrl_r = |c: VamCtrl| -> Option<([f32; 3], Quat)> {
        let sc = frame.ctrls[c as usize];
        if !sc.present || !v_is_finite(sc.pos_u) || !sc.rot_u.is_finite() {
            return None;
        }
        let p_raw = unity_pos_to_rage(sc.pos_u);
        // Strip frame-0 horizontal offset and rotate by -anchor_yaw; map floor height to rig.ankle_z.
        let p_rel = [
            p_raw[0] - clip.anchor_hip_r[0],
            p_raw[1] - clip.anchor_hip_r[1],
            (p_raw[2] - clip.min_foot_z - heel_lift_m) * scale_z + rig.ankle_z,
        ];
        let p_rot = q_unyaw.rotate([p_rel[0], p_rel[1], 0.0]);
        let pos = [p_rot[0], p_rot[1], p_rel[2]];
        let rot = q_unyaw.mul(unity_quat_to_rage(sc.rot_u.to_array()));
        Some((pos, rot))
    };

    // 1. Root & Pelvis
    let (hip_pos, hip_rot) = ctrl_r(VamCtrl::Hip)
        .or_else(|| ctrl_r(VamCtrl::Pelvis))
        .unwrap_or(([0.0, 0.0, rig.pelvis_z], Quat::IDENTITY));

    // In-place strips ongoing XY travel so the ped dances on the spot; Full preserves travel
    // (compensated by `inv_am` in Paired mode so Appearance Menu height scaling never pulls a
    // shorter ped short of their partner's world XY contact!).
    let root_xy = match root_motion {
        RootMotionMode::InPlace => [0.0, 0.0],
        RootMotionMode::Full => [hip_pos[0] * inv_am, hip_pos[1] * inv_am],
    };
    let shift_xy = [hip_pos[0] - root_xy[0], hip_pos[1] - root_xy[1]];
    let adj = |p: [f32; 3]| -> [f32; 3] { [p[0] - shift_xy[0], p[1] - shift_xy[1], p[2]] };

    // Clamp pelvis Z relative to this ped's real ankle plane: smoothly relax floor clearance down
    // to 5.5 cm when lying supine/prone (`|hip_up.z| < 0.45`) so a ped lying flat on his back
    // rests cleanly ON TOP of the asphalt (zero back/arm sinking into the road, zero 10 cm bridge!)
    // while keeping cowgirl pelvis contact aligned!
    let hip_up_z = abs_f32(hip_rot.rotate([0.0, 0.0, 1.0])[2]);
    let lying_w = 1.0 - smoothstep01((hip_up_z - 0.25) / 0.45);
    let upright_min_hip = if paired_scale_z.is_some() { 0.10 } else { 0.14 };
    let min_hip_above_ankle = upright_min_hip * (1.0 - lying_w) + 0.055 * lying_w;
    let hip_z_clamped = hip_pos[2].clamp(rig.ankle_z + min_hip_above_ankle, rig.pelvis_z + 0.65);
    out.root_delta = [root_xy[0], root_xy[1], hip_z_clamped - rig.pelvis_z];

    let mut wd = [Quat::IDENTITY; NUM_CANON_BONES];
    let mut mask = 0u64;
    macro_rules! set_bone {
        ($b:expr, $delta:expr) => {{
            let b: usize = $b;
            let d: Quat = $delta;
            if rig.present[b] && d.is_finite() {
                wd[b] = d.normalized();
                mask |= 1u64 << b;
            }
        }};
    }

    set_bone!(B_ROOT, Quat::IDENTITY);
    set_bone!(B_PELVIS, hip_rot);

    // 2. Smooth 6-bone Spine (`SKEL_Spine0..SKEL_Spine5`) with gentle `hip -> chest` lean aim
    //    + anatomical thoracolumbar backward-extension guard (prevents supine arched back while
    //    keeping neutral upright poses at exact 0.000 deg identity!)
    let chest_ctrl = ctrl_r(VamCtrl::Chest);
    let raw_delta_chest = if let Some((c_pos, c_rot)) = chest_ctrl {
        let spine_vec = v_sub(c_pos, hip_pos);
        let lean_q = if let Some(u) = v_norm(spine_vec) {
            let expected = c_rot.rotate([0.0, 0.0, 1.0]);
            Quat::slerp(Quat::IDENTITY, Quat::shortest_arc(expected, u), 0.38).clamp_angle(0.32)
        } else {
            Quat::IDENTITY
        };
        lean_q.mul(c_rot)
    } else {
        hip_rot
    };
    let delta_chest = clamp_spine_back_extension(hip_rot, raw_delta_chest);

    // Distribute hip -> chest delta smoothly across SKEL_Spine0..5.
    const SPINE_CUM_WEIGHTS: [f32; 6] = [0.10, 0.26, 0.46, 0.68, 0.86, 1.00];
    for (i, &w) in SPINE_CUM_WEIGHTS.iter().enumerate() {
        set_bone!(B_SPINE0 + i, Quat::slerp(hip_rot, delta_chest, w));
    }

    // 3. 3-bone Neck + Head (`SKEL_Neck0..2`, `SKEL_Head`) with positional `chest -> head` reach!
    //    Ensures kneeling/leaning/oral poses (e.g. Segment 3) place `SKEL_Head` cleanly on VaM's
    //    3D `headControl` position instead of floating upright along the spine!
    let head_ctrl = ctrl_r(VamCtrl::Head);
    let delta_head = head_ctrl.map(|(_, r)| r).unwrap_or(delta_chest);
    let vam_chest_pos = chest_ctrl
        .map(|(p, _)| adj(p))
        .unwrap_or([root_xy[0], root_xy[1], hip_z_clamped + 0.21 * scale_z]);
    let neck_aim_delta = if let Some((h_pos, _)) = head_ctrl {
        let vam_neck_vec = v_sub(adj(h_pos), vam_chest_pos);
        if let Some(target_dir) = v_norm(vam_neck_vec) {
            let bind_neck_dir = rig.bind_dir(B_SPINE5, B_HEAD, [0.0, 0.0, 1.0]);
            let base_dir = delta_chest.rotate(bind_neck_dir);
            let aim_q = Quat::shortest_arc(base_dir, target_dir).clamp_angle(0.48);
            aim_q.mul(delta_chest)
        } else {
            delta_chest
        }
    } else {
        delta_chest
    };
    set_bone!(B_NECK0, Quat::slerp(delta_chest, neck_aim_delta, 0.45));
    set_bone!(B_NECK1, Quat::slerp(neck_aim_delta, delta_head, 0.25));
    set_bone!(B_NECK2, Quat::slerp(neck_aim_delta, delta_head, 0.55));
    set_bone!(B_HEAD, delta_head);

    // Helper: compute live FK position of all body bones using solved `wd` so limb sockets and
    // self-body clearance capsules sit at exact posed positions (zero detachment!).
    let mut posed_pos = [[0.0f32; 3]; NUM_BODY_BONES];
    posed_pos[B_ROOT] = v_add(rig.bind_pos[B_ROOT], out.root_delta);
    for b in 1..NUM_BODY_BONES {
        if let Some(p) = CANON_PARENT[b] {
            let bind_off = v_sub(rig.bind_pos[b], rig.bind_pos[p]);
            posed_pos[b] = v_add(posed_pos[p], wd[p].rotate(bind_off));
        }
    }

    // 4. Bilateral Legs FIRST (Socket-Anchored 2-Bone IK + Anatomical Anterior Knee Guard + Ground Pinning)
    //    Solving legs before arms populates exact live thigh capsules for hand body clearance!
    let mut solved_min_foot_z = f32::INFINITY;
    let mut vam_min_foot_z = f32::INFINITY;
    let mut any_foot_solved = false;
    let foot_rest_q_conj = clip_foot_rest_quat(clip).conj();

    for is_left in [true, false] {
        let (b_thigh, b_calf, b_foot, b_toe) = if is_left {
            (B_L_THIGH, B_L_CALF, B_L_FOOT, B_L_TOE0)
        } else {
            (B_R_THIGH, B_R_CALF, B_R_FOOT, B_R_TOE0)
        };
        let (c_foot, c_knee, c_thigh) = if is_left {
            (VamCtrl::LFoot, VamCtrl::LKnee, VamCtrl::LThigh)
        } else {
            (VamCtrl::RFoot, VamCtrl::RKnee, VamCtrl::RThigh)
        };
        let (l1, l2) = if is_left {
            (rig.l_thigh, rig.l_calf)
        } else {
            (rig.r_thigh, rig.r_calf)
        };
        let side_sign = if is_left { -1.0f32 } else { 1.0f32 };
        let hip_socket = posed_pos[b_thigh];

        if let Some((foot_pos_raw, foot_rot_raw)) = ctrl_r(c_foot) {
            let leg_scale = ((l1 + l2) / VAM_REF_LEG_LEN).clamp(0.75, 1.35);
            let foot_adj = adj(foot_pos_raw);
            vam_min_foot_z = vam_min_foot_z.min(foot_adj[2]);

            let vam_hip_socket = ctrl_r(c_thigh)
                .map(|(tp, _)| adj(tp))
                .unwrap_or_else(|| {
                    v_add(
                        [root_xy[0], root_xy[1], hip_z_clamped],
                        hip_rot.rotate([side_sign * 0.095, 0.0, -0.04]),
                    )
                });
            let foot_rel_socket = v_sub(foot_adj, vam_hip_socket);
            let mut foot_target = [
                hip_socket[0] + foot_rel_socket[0] * leg_scale,
                hip_socket[1] + foot_rel_socket[1] * leg_scale,
                (foot_adj[2]).max(rig.ankle_z),
            ];
            if !v_is_finite(foot_target) {
                foot_target = [hip_socket[0], hip_socket[1], rig.ankle_z];
            }

            let foot_delta_raw = foot_rot_raw.mul(foot_rest_q_conj);
            let foot_toes_dir = foot_delta_raw.rotate([0.0, 1.0, 0.0]);
            let hip_fwd = hip_rot.rotate([0.0, 1.0, 0.0]);
            let knee_anterior = v_norm(v_add(v_scale(foot_toes_dir, 0.55), v_scale(hip_fwd, 0.45)))
                .unwrap_or(hip_fwd);

            let raw_knee_pos = ctrl_r(c_knee).map(|(kp, _)| {
                let kp_adj = adj(kp);
                let k_rel = v_sub(kp_adj, vam_hip_socket);
                [
                    hip_socket[0] + k_rel[0] * leg_scale,
                    hip_socket[1] + k_rel[1] * leg_scale,
                    kp_adj[2].max(rig.ankle_z + 0.05),
                ]
            });
            let leg_dir = v_norm(v_sub(foot_target, hip_socket)).unwrap_or([0.0, 0.0, -1.0]);
            let limb_idx = if is_left { 2usize } else { 3usize };
            let knee_pole_dir = resolve_smooth_pole(
                hip_socket,
                leg_dir,
                raw_knee_pos,
                knee_anterior,
                hip_rot,
                true,
                limb_idx,
                temporal.as_deref_mut().map(|st| (st, dt_sec)),
            );
            let pole_hint = v_add(hip_socket, knee_pole_dir);

            let (mut knee_pos, mut foot_solved, mut plane_n) =
                solve_two_bone_ik(hip_socket, foot_target, pole_hint, l1, l2);

            // Partner Riding Thigh / Knee Clearance (Paired mode!): when straddling/riding a
            // partner (e.g. cowgirl), gently abduct any knee or mid-thigh penetrating partner's
            // pelvis/glute/thigh capsules (`[4, 5, 6, 8, 9]`) outward along `side_sign` away from
            // the partner's hip centerline so riding thighs wrap cleanly OUTSIDE partner's hips!
            if let Some(pc) = partner_colliders {
                let p_hip_caps = [
                    pc.capsules[4],
                    pc.capsules[5],
                    pc.capsules[6],
                    pc.capsules[8],
                    pc.capsules[9],
                ];
                let leg_out_bias = v_norm(hip_rot.rotate([side_sign, 0.25, 0.0]))
                    .unwrap_or([side_sign, 0.0, 0.0]);
                let thigh_r = if is_left {
                    rig.body_surface.l_thigh_r
                } else {
                    rig.body_surface.r_thigh_r
                };
                let leg_margin = (thigh_r * 0.72 + extra_margin * 0.35).clamp(0.055, 0.115);
                let mid_thigh = v_scale(v_add(hip_socket, knee_pos), 0.5);
                let pushed_mt =
                    push_point_outside_capsules(mid_thigh, &p_hip_caps, leg_margin, leg_out_bias, 0.14);
                let pushed_kn = push_point_outside_capsules(
                    knee_pos,
                    &p_hip_caps,
                    leg_margin * 0.80,
                    leg_out_bias,
                    0.14,
                );
                let d_mt = v_sub(pushed_mt, mid_thigh);
                let d_kn = v_sub(pushed_kn, knee_pos);
                let raw_push = v_add(v_scale(d_mt, 0.75), v_scale(d_kn, 0.55));
                // Project strictly outward along this leg's lateral abduction axis so riding knees
                // open smoothly around partner's hips without ever pulling backward or flipping!
                let out_dot = v_dot(raw_push, leg_out_bias);
                if out_dot > 0.004 {
                    let lat_push = v_scale(leg_out_bias, out_dot.min(0.14));
                    let new_pole = v_add(pole_hint, v_scale(lat_push, 1.4));
                    let new_foot = [
                        foot_target[0] + lat_push[0] * 0.65,
                        foot_target[1] + lat_push[1] * 0.65,
                        foot_target[2],
                    ];
                    let (kp2, fs2, pn2) =
                        solve_two_bone_ik(hip_socket, new_foot, new_pole, l1, l2);
                    if v_dot(pn2, plane_n) >= 0.82 {
                        knee_pos = kp2;
                        foot_solved = fs2;
                        plane_n = pn2;
                    }
                }
            }

            posed_pos[b_calf] = knee_pos;
            posed_pos[b_foot] = foot_solved;
            solved_min_foot_z = solved_min_foot_z.min(foot_solved[2]);
            any_foot_solved = true;

            let bind_thigh_dir = rig.bind_dir(b_thigh, b_calf, [0.0, 0.0, -1.0]);
            let bind_calf_dir = rig.bind_dir(b_calf, b_foot, [0.0, 0.0, -1.0]);
            let target_thigh_dir = v_sub(knee_pos, hip_socket);
            let target_calf_dir = v_sub(foot_solved, knee_pos);

            let h0_leg = v_norm(v_cross(bind_thigh_dir, [0.0, 1.0, 0.0]))
                .unwrap_or([1.0, 0.0, 0.0]);
            let delta_thigh = align_hinge_segment(bind_thigh_dir, h0_leg, target_thigh_dir, plane_n);
            let delta_calf = align_hinge_segment(bind_calf_dir, h0_leg, target_calf_dir, plane_n);
            set_bone!(b_thigh, delta_thigh);
            set_bone!(b_calf, delta_calf);

            let ankle_rel = delta_calf.conj().mul(foot_delta_raw).clamp_angle(1.30);
            let delta_foot = delta_calf.mul(ankle_rel);
            set_bone!(b_foot, delta_foot);
            set_bone!(b_toe, delta_foot);
        } else {
            set_bone!(b_thigh, hip_rot);
            set_bone!(b_calf, hip_rot);
            set_bone!(b_foot, hip_rot);
            set_bone!(b_toe, hip_rot);
        }
    }

    // Always build 10-capsule live posed body colliders (ribcage, belly, L/R breasts, pelvis/hips,
    // L/R glutes/butt, head, L/R thighs) so Paired mode can publish them cross-slot to the partner!
    let posed_self_caps = build_self_body_colliders(rig, &posed_pos, &wd);
    out.self_colliders = posed_self_caps;
    out.has_self_colliders = true;
    let self_caps = hand_clearance.then_some(posed_self_caps);
    let partner_caps = partner_colliders.map(|pc| &pc.capsules);
    let partner_margin = (0.018 + extra_margin * 0.45).clamp(0.010, 0.050);

    // 5. Bilateral Arms (Clavicle reach-assist + C¹ Self & Partner 4-Point Clearance + 2-Bone IK)
    let chest_origin = posed_pos[B_SPINE5];
    let chest_fwd_out = v_norm(delta_chest.rotate([0.0, 1.0, 0.0])).unwrap_or([0.0, 1.0, 0.0]);

    for is_left in [true, false] {
        let (b_clav, b_uarm, b_farm, b_hand) = if is_left {
            (B_L_CLAVICLE, B_L_UPPER_ARM, B_L_FOREARM, B_L_HAND)
        } else {
            (B_R_CLAVICLE, B_R_UPPER_ARM, B_R_FOREARM, B_R_HAND)
        };
        let (c_hand, c_elbow, c_arm) = if is_left {
            (VamCtrl::LHand, VamCtrl::LElbow, VamCtrl::LArm)
        } else {
            (VamCtrl::RHand, VamCtrl::RElbow, VamCtrl::RArm)
        };
        let (l1, l2) = if is_left {
            (rig.l_upper_arm, rig.l_forearm)
        } else {
            (rig.r_upper_arm, rig.r_forearm)
        };
        let side_sign = if is_left { -1.0f32 } else { 1.0f32 };
        let hand_slot = if is_left { 0usize } else { 1usize };

        if let Some((hand_pos_raw, hand_rot_raw)) = ctrl_r(c_hand) {
            let arm_scale = ((l1 + l2) / VAM_REF_ARM_LEN).clamp(0.75, 1.35);
            let hand_adj_vam = adj(hand_pos_raw);
            let hand_rel_chest = v_sub(hand_adj_vam, vam_chest_pos);
            let chest_rel_target = v_add(chest_origin, v_scale(hand_rel_chest, arm_scale));
            // 5-Zone Self-Contact Hand Retargeting: when VaM aims a hand near the breasts,
            // glutes/butt, or pelvic/genital zone, smoothly remap onto THIS ped's live mesh-fitted
            // surface anchors so hands land on Lucia's true proportions without diving inside and snagging!
            let raw_hand_target = if let Some(ref caps) = self_caps {
                retarget_self_contact_hand(
                    hand_adj_vam,
                    chest_rel_target,
                    adj(hip_pos),
                    hip_rot,
                    vam_chest_pos,
                    delta_chest,
                    rig,
                    &posed_pos,
                    caps,
                    extra_margin,
                )
            } else {
                chest_rel_target
            };
            // Approach direction from the arm's shoulder side so lateral/anterior/posterior hands
            // resolve cleanly toward their natural exterior!
            let side_out = v_norm(delta_chest.rotate([side_sign, 0.0, 0.0]))
                .unwrap_or([side_sign, 0.0, 0.0]);
            let chest_side_out = v_norm(v_add(
                v_scale(chest_fwd_out, 0.55),
                v_scale(side_out, 0.85),
            ))
            .unwrap_or(side_out);
            let wrist_margin = (0.028 + extra_margin).max(0.010);
            let mut cleared_hand = raw_hand_target;
            // Run PARTNER clearance FIRST (lateral-outward + slight upward bias, capped at 0.085 m)
            // so hands resting on partner's pelvis/thighs/groin glide smoothly AROUND partner's
            // silhouette instead of getting shoved backward into THIS actor's own breasts/shoulder!
            if let Some(pcaps) = partner_caps {
                let toward_self = v_norm(v_sub(chest_origin, cleared_hand)).unwrap_or(chest_side_out);
                let partner_bias = v_norm(v_add(
                    v_scale(side_out, 0.75),
                    v_add(v_scale(toward_self, 0.35), [0.0, 0.0, 0.25]),
                ))
                .unwrap_or(chest_side_out);
                cleared_hand = push_point_outside_capsules(
                    cleared_hand,
                    pcaps,
                    partner_margin,
                    partner_bias,
                    0.085,
                );
            }
            // Run SELF clearance LAST so this actor's own breasts, belly & ribcage ALWAYS win!
            if let Some(ref caps) = self_caps {
                cleared_hand =
                    push_point_outside_capsules(cleared_hand, caps, wrist_margin, chest_side_out, 0.22);
            }
            // Shoulder-collapse guard: if the raw hand was >= 24 cm from the shoulder socket,
            // never let combined clearance crush the wrist closer than 22 cm into the shoulder!
            let approx_shoulder = posed_pos[b_uarm];
            let raw_sh_dist = v_len(v_sub(raw_hand_target, approx_shoulder));
            if raw_sh_dist >= 0.24 {
                let cleared_sh_vec = v_sub(cleared_hand, approx_shoulder);
                let cleared_sh_dist = v_len(cleared_sh_vec);
                if cleared_sh_dist < 0.22 {
                    let push_dir = v_norm(cleared_sh_vec)
                        .or_else(|| v_norm(v_sub(raw_hand_target, approx_shoulder)))
                        .unwrap_or(chest_side_out);
                    cleared_hand = v_add(approx_shoulder, v_scale(push_dir, 0.22));
                }
            }
            // Smooth temporal glide filter on the net wrist push-out (`tau ≈ 45 ms` in chest-local
            // space with velocity cap `<= 1.2 m/s`) so hands glide effortlessly across curved
            // breasts/glutes/genitals/partner skin with zero snag or snap!
            let raw_push = v_sub(cleared_hand, raw_hand_target);
            let smooth_push = if let Some(st) = temporal.as_deref_mut() {
                let push_loc = delta_chest.conj().rotate(raw_push);
                let bit = 1u8 << hand_slot;
                let filt_loc = if (st.hand_push_mask & bit) != 0 {
                    let alpha = (dt_sec / (0.045 + dt_sec)).clamp(0.12, 0.75);
                    let prev = st.prev_hand_push_local[hand_slot];
                    let mut step = [
                        (push_loc[0] - prev[0]) * alpha,
                        (push_loc[1] - prev[1]) * alpha,
                        (push_loc[2] - prev[2]) * alpha,
                    ];
                    let max_step = (1.2 * dt_sec).max(0.015);
                    let sl = v_len(step);
                    if sl > max_step && sl > 1e-6 {
                        let s = max_step / sl;
                        step = [step[0] * s, step[1] * s, step[2] * s];
                    }
                    [prev[0] + step[0], prev[1] + step[1], prev[2] + step[2]]
                } else {
                    push_loc
                };
                st.prev_hand_push_local[hand_slot] = filt_loc;
                st.hand_push_mask |= bit;
                delta_chest.rotate(filt_loc)
            } else {
                raw_push
            };
            let mut hand_target = v_add(raw_hand_target, smooth_push);
            // Ground-plane floor guard for hands: keeps hands >= 2.5 cm above floor when upright
            // and >= 5.0 cm above asphalt when lying supine so forearms/wrists never sink into pavement!
            let hand_floor_z = rig.ankle_z + (0.025 + 0.025 * lying_w);
            if hand_target[2] < hand_floor_z {
                hand_target[2] = hand_floor_z;
            }

            // Clavicle reach assist (20% elevation/protraction toward hand target or explicit ArmCtrl).
            let clav_origin = posed_pos[b_clav];
            let bind_clav_dir = rig.bind_dir(b_clav, b_uarm, [side_sign, 0.0, 0.0]);
            let base_clav_dir = delta_chest.rotate(bind_clav_dir);
            let clav_aim_target = if let Some((arm_p, _)) = ctrl_r(c_arm) {
                v_add(chest_origin, v_scale(v_sub(adj(arm_p), vam_chest_pos), arm_scale))
            } else {
                hand_target
            };
            let clav_goal_dir = v_norm(v_sub(clav_aim_target, clav_origin)).unwrap_or(base_clav_dir);
            let clav_assist = Quat::shortest_arc(base_clav_dir, clav_goal_dir)
                .clamp_angle(0.32); // max ~18 deg clavicle shrug/protraction
            let delta_clav = Quat::slerp(Quat::IDENTITY, clav_assist, 0.30).mul(delta_chest);
            set_bone!(b_clav, delta_clav);

            // Recompute live shoulder position after clavicle shift.
            let shoulder_pos = v_add(
                clav_origin,
                delta_clav.rotate(v_sub(rig.bind_pos[b_uarm], rig.bind_pos[b_clav])),
            );
            posed_pos[b_uarm] = shoulder_pos;

            let raw_arm_vec = v_sub(hand_target, shoulder_pos);
            let raw_arm_dist = v_len(raw_arm_vec);
            let limb_idx = if is_left { 0usize } else { 1usize };
            let prev_arm_dir = temporal
                .as_deref()
                .filter(|st| (st.valid_mask & (1u8 << limb_idx)) != 0)
                .and_then(|st| v_norm(delta_chest.rotate(st.prev_dir_local[limb_idx])));
            let fallback_arm_dir = prev_arm_dir.unwrap_or_else(|| {
                v_norm(delta_chest.rotate([side_sign * 0.45, 0.75, -0.45]))
                    .unwrap_or([side_sign * 0.707, 0.0, -0.707])
            });
            let raw_arm_u = if raw_arm_dist > 1e-4 {
                v_scale(raw_arm_vec, 1.0 / raw_arm_dist)
            } else {
                fallback_arm_dir
            };
            let arm_dir = if let Some(prev_d) = prev_arm_dir {
                if raw_arm_dist < 0.18 {
                    let ang = acos_f32(v_dot(prev_d, raw_arm_u).clamp(-1.0, 1.0));
                    let proximity = 1.0 - smoothstep01((raw_arm_dist - 0.04) / 0.14);
                    let max_step = (6.5 * dt_sec) / (1.0 - 0.75 * proximity).max(0.25);
                    let cap = if proximity > 0.05 {
                        (5.5 * dt_sec) + (1.0 - proximity) * (12.0 * dt_sec)
                    } else {
                        max_step
                    };
                    if ang > cap && ang > 1e-4 {
                        let q = Quat::slerp(Quat::IDENTITY, Quat::shortest_arc(prev_d, raw_arm_u), cap / ang);
                        v_norm(q.rotate(prev_d)).unwrap_or(raw_arm_u)
                    } else {
                        raw_arm_u
                    }
                } else {
                    raw_arm_u
                }
            } else {
                raw_arm_u
            };
            let safe_hand_target = if raw_arm_dist < 0.18 {
                v_add(shoulder_pos, v_scale(arm_dir, raw_arm_dist.max(0.11)))
            } else {
                hand_target
            };

            // Forward-aware anatomical elbow reference & C¹ posterior-fold prevention:
            // When the hand reaches in front of the shoulder (`hand_fwd > 0.04 m` in chest-local +Y,
            // e.g. kneeling oral/handjob in Seg 3), projecting a strong `-Z` reference orthogonal to
            // a downward-forward arm (`arm_dir_z < 0`) flips `-Z` into `-Y` (folding the upper arm
            // behind the scapula!). Instead, shift `ref_z` neutral when reaching down (`up_reach=0`)
            // and downward when reaching up (`up_reach=1`), keep strong outward `+side_x`, and
            // clamp the *post-projection* `raw_elbow` bend direction `y >= -0.05` BEFORE
            // `resolve_smooth_pole`'s temporal filter so every frame stays C¹-smooth (ZERO snaps!).
            let hand_rel_sh_chest = delta_chest.conj().rotate(v_sub(safe_hand_target, shoulder_pos));
            let arm_dir_chest = delta_chest.conj().rotate(arm_dir);
            let fwd_reach = smoothstep01((hand_rel_sh_chest[1] - 0.04) / 0.14);
            let up_reach = smoothstep01((arm_dir_chest[2] + 0.15) / 0.65);
            // When leaning forward & reaching DOWNWARD toward partner (`arm_dir_chest[2] < -0.15`,
            // e.g. hands on Jason's chest/hips), keep `ref_y` slightly posterior (`-0.14`) and
            // strongly lateral (`0.92`) so elbows bow naturally OUTWARD around breasts instead of
            // pinching inward across the chest!
            let down_fwd = fwd_reach * smoothstep01((-arm_dir_chest[2] - 0.10) / 0.45);
            let ref_x = side_sign * (0.62 * (1.0 - fwd_reach) + 0.92 * fwd_reach);
            let ref_y = -0.50 * (1.0 - fwd_reach) + 0.28 * (fwd_reach - down_fwd) - 0.14 * down_fwd;
            let ref_z = (-0.44 * (1.0 - fwd_reach) - 0.16 * fwd_reach) * (1.0 - up_reach)
                - 0.55 * up_reach;
            let mut elbow_ref = delta_chest.rotate([ref_x, ref_y, ref_z]);
            if lying_w > 0.15 {
                // Keep supine elbows gently biased above the asphalt surface!
                elbow_ref[2] += 0.35 * lying_w;
            }

            let raw_elbow_pos = ctrl_r(c_elbow).map(|(ep, _)| {
                let mut p = v_add(chest_origin, v_scale(v_sub(adj(ep), vam_chest_pos), arm_scale));
                if lying_w > 0.15 {
                    p[2] = p[2].max(rig.ankle_z + 0.055);
                }
                let loc = delta_chest.conj().rotate(v_sub(p, shoulder_pos));
                let perp = v_sub(loc, v_scale(arm_dir_chest, v_dot(loc, arm_dir_chest)));
                if let Some(mut pu) = v_norm(perp) {
                    let mut modified = false;
                    // 1. Posterior-fold prevention on forward reaches
                    if fwd_reach > 0.01 {
                        let min_py = -0.45 * (1.0 - fwd_reach) - 0.04 * fwd_reach;
                        if pu[1] < min_py {
                            let deficit = min_py - pu[1];
                            pu[1] = min_py;
                            pu[0] += side_sign * deficit;
                            modified = true;
                        }
                    }
                    // 2. Ribcage/back medial-jam guard: prevent the elbow from tucking medially
                    //    across the spine/ribs when the hand reaches near the torso/hip!
                    let near_torso = 1.0 - smoothstep01((hand_rel_sh_chest[0] * side_sign - 0.04) / 0.18);
                    let min_lat = 0.18 * near_torso * (1.0 - 0.5 * up_reach);
                    if pu[0] * side_sign < min_lat {
                        pu[0] = side_sign * min_lat;
                        modified = true;
                    }
                    // 3. Chicken-wing elbow-height cap: when the hand is below shoulder height,
                    //    prevent the elbow pole from flying straight up/sideways above shoulder!
                    if hand_rel_sh_chest[2] < 0.12 && pu[2] > 0.35 {
                        pu[2] = 0.35;
                        modified = true;
                    }
                    if modified {
                        let re_perp = v_sub(pu, v_scale(arm_dir_chest, v_dot(pu, arm_dir_chest)));
                        if let Some(u2) = v_norm(re_perp) {
                            return v_add(shoulder_pos, delta_chest.rotate(v_scale(u2, 0.35)));
                        }
                    }
                }
                p
            });
            let elbow_pole_dir = resolve_smooth_pole(
                shoulder_pos,
                arm_dir,
                raw_elbow_pos,
                elbow_ref,
                delta_chest,
                false,
                limb_idx,
                temporal.as_deref_mut().map(|st| (st, dt_sec)),
            );
            let pole_hint = v_add(shoulder_pos, elbow_pole_dir);

            let (mut elbow_pos, mut hand_solved, mut plane_n) =
                solve_two_bone_ik(shoulder_pos, safe_hand_target, pole_hint, l1, l2);

            // 4-Point Full-Arm (Elbow + Mid-Forearm + Palm/Fingertip) Self + Partner Clearance:
            // runs Partner clearance first (lateral+upward bias, gentle cap) and Self clearance
            // last so hands/elbows never get pushed backward into self breasts/shoulder. Guarded
            // by `dot(pn2, plane_n) >= 0.96` so clearance re-solves NEVER snap the elbow plane!
            if self_caps.is_some() || partner_caps.is_some() {
                let mut elbow_disp = [0.0f32; 3];
                let mut mid_disp = [0.0f32; 3];
                let mut palm_disp = [0.0f32; 3];
                let farm_dir = v_norm(v_sub(hand_solved, elbow_pos)).unwrap_or(chest_side_out);
                let mid_forearm = v_scale(v_add(elbow_pos, hand_solved), 0.5);
                let palm_tip = v_add(hand_solved, v_scale(farm_dir, 0.085));

                if let Some(pcaps) = partner_caps {
                    let toward_self = v_norm(v_sub(chest_origin, hand_solved)).unwrap_or(chest_side_out);
                    let p_bias = v_norm(v_add(
                        v_scale(side_out, 0.75),
                        v_add(v_scale(toward_self, 0.35), [0.0, 0.0, 0.25]),
                    ))
                    .unwrap_or(chest_side_out);
                    let pe = push_point_outside_capsules(elbow_pos, pcaps, partner_margin, p_bias, 0.065);
                    elbow_disp = v_add(elbow_disp, v_sub(pe, elbow_pos));
                    let pm = push_point_outside_capsules(mid_forearm, pcaps, partner_margin, p_bias, 0.075);
                    mid_disp = v_add(mid_disp, v_sub(pm, mid_forearm));
                    let pp = push_point_outside_capsules(palm_tip, pcaps, partner_margin, p_bias, 0.085);
                    palm_disp = v_add(palm_disp, v_sub(pp, palm_tip));
                }
                if let Some(ref caps) = self_caps {
                    let farm_margin = (0.026 + extra_margin).max(0.010);
                    let palm_margin = (0.026 + extra_margin).max(0.010);
                    let pe = push_point_outside_capsules(elbow_pos, &caps[0..7], 0.024, side_out, 0.09);
                    elbow_disp = v_add(elbow_disp, v_sub(pe, elbow_pos));
                    let pm = push_point_outside_capsules(mid_forearm, caps, farm_margin, chest_side_out, 0.12);
                    mid_disp = v_add(mid_disp, v_sub(pm, mid_forearm));
                    // Extra distal-forearm check against seated/spread thighs (`caps[8..10]`) so
                    // groin/pubic reaches glide cleanly OVER the thigh instead of cutting through it!
                    let distal_farm = v_add(v_scale(elbow_pos, 0.25), v_scale(hand_solved, 0.75));
                    let thigh_up_bias = v_norm(v_add(chest_fwd_out, [0.0, 0.0, 0.65])).unwrap_or(chest_side_out);
                    let pd = push_point_outside_capsules(distal_farm, &caps[8..10], farm_margin, thigh_up_bias, 0.12);
                    mid_disp = v_add(mid_disp, v_scale(v_sub(pd, distal_farm), 0.85));
                    let pp = push_point_outside_capsules(palm_tip, caps, palm_margin, chest_side_out, 0.15);
                    palm_disp = v_add(palm_disp, v_sub(pp, palm_tip));
                }

                let hand_adj = v_add(v_scale(mid_disp, 0.55), v_scale(palm_disp, 0.72));
                let pole_adj = v_add(pole_hint, v_scale(elbow_disp, 0.75));
                if v_len(hand_adj) > 1e-4 || v_len(elbow_disp) > 1e-4 {
                    let mut cand_target = v_add(safe_hand_target, hand_adj);
                    if cand_target[2] < hand_floor_z {
                        cand_target[2] = hand_floor_z;
                    }
                    if v_len(v_sub(cand_target, shoulder_pos)) >= 0.18 {
                        let (ep2, hs2, pn2) =
                            solve_two_bone_ik(shoulder_pos, cand_target, pole_adj, l1, l2);
                        if v_dot(pn2, plane_n) >= 0.92 {
                            elbow_pos = ep2;
                            hand_solved = hs2;
                            plane_n = pn2;
                        }
                    }
                }
            }

            posed_pos[b_farm] = elbow_pos;
            posed_pos[b_hand] = hand_solved;

            let bind_uarm_dir = rig.bind_dir(b_uarm, b_farm, [side_sign * 0.707, 0.0, -0.707]);
            let bind_farm_dir = rig.bind_dir(b_farm, b_hand, [side_sign * 0.707, 0.0, -0.707]);
            let target_uarm_dir = v_sub(elbow_pos, shoulder_pos);
            let target_farm_dir = v_sub(hand_solved, elbow_pos);

            let bind_elbow_k0 = [side_sign * 0.35, -0.85, -0.35];
            let h0_arm = v_norm(v_cross(bind_uarm_dir, bind_elbow_k0))
                .unwrap_or([0.0, 0.0, 1.0]);
            let delta_uarm = align_hinge_segment(bind_uarm_dir, h0_arm, target_uarm_dir, plane_n);
            let delta_farm = align_hinge_segment(bind_farm_dir, h0_arm, target_farm_dir, plane_n);
            set_bone!(b_uarm, delta_uarm);
            set_bone!(b_farm, delta_farm);

            let hand_i = if is_left { 0usize } else { 1usize };
            let q_hand_rest =
                gta_to_vam_hand_rest_quat(side_sign, rig.hand_f0[hand_i], rig.hand_palm_n0[hand_i]);
            let raw_hand_delta = hand_rot_raw.mul(q_hand_rest);
            let wrist_rel = delta_farm.conj().mul(raw_hand_delta);
            let (w_swing, w_twist) = wrist_rel.swing_twist(bind_farm_dir);
            // Supine ground-resting hand relaxation: when lying on the back with arms resting on
            // the asphalt (`hand_solved.z` within 6 cm of ground), tighten wrist extension clamp
            // smoothly (`0.92 -> 0.30` rad) so hands relax flat instead of curling 90° upward!
            let supine_ground_w = lying_w
                * (1.0 - smoothstep01((hand_solved[2] - (hand_floor_z + 0.02)) / 0.06));
            let max_w_swing = 0.92 * (1.0 - supine_ground_w) + 0.30 * supine_ground_w;
            let max_w_twist = 1.25 * (1.0 - supine_ground_w) + 0.55 * supine_ground_w;
            let clamped_wrist = w_swing.clamp_angle(max_w_swing).mul(w_twist.clamp_angle(max_w_twist));
            set_bone!(b_hand, delta_farm.mul(clamped_wrist));
        } else {
            set_bone!(b_clav, delta_chest);
            set_bone!(b_uarm, delta_chest);
            set_bone!(b_farm, delta_chest);
            set_bone!(b_hand, delta_chest);
        }
    }

    // Exact ground-plane foot pinning (Solo mode ONLY!): eliminates floating caused by soft-reach
    // leg saturation or scale_z vs leg_scale mismatch. In Paired 2-Person mode, BOTH actors share
    // an identical `(shared_floor_z, paired_scale_z)` metric space and ankle-plane-aligned entity
    // Z, so we disable asymmetric per-actor `ground_pin_dz` (which otherwise pulled kneeling/
    // leaning Actor A -44..-89 mm away from seated Partner B!).
    if paired_scale_z.is_none()
        && any_foot_solved
        && solved_min_foot_z.is_finite()
        && vam_min_foot_z.is_finite()
    {
        let above_floor = (vam_min_foot_z - rig.ankle_z).max(0.0);
        let jump_lift = if above_floor <= 0.05 {
            0.0
        } else if above_floor >= 0.14 {
            above_floor - 0.05
        } else {
            let u = (above_floor - 0.05) / 0.09;
            u * u * (3.0 - 2.0 * u) * (above_floor - 0.05)
        };
        let expected_min_foot_z = rig.ankle_z + jump_lift;
        let ground_pin_dz = expected_min_foot_z - solved_min_foot_z;
        out.root_delta[2] = (out.root_delta[2] + ground_pin_dz).clamp(-0.85, 0.65);
    }

    // 6. Convert Body World Deltas -> Exact RAGE 9 Local Rotations using each bone's REAL
    //    `crSkeletonData` parent (`real_parent_canon` + `real_parent_bind_rot`), guaranteeing
    //    0.00 deg rest error even across intermediate bones like `SKEL_Spine_Root`!
    let mut world_obj = [Quat::IDENTITY; NUM_CANON_BONES];
    for b in 0..NUM_BODY_BONES {
        world_obj[b] = wd[b].mul(rig.bind_rot[b]);
        out.world_delta[b] = wd[b];
        if b == B_ROOT {
            out.local_rot[b] = world_obj[b];
        } else {
            let pc = rig.real_parent_canon[b] as usize;
            let parent_obj = if pc < NUM_CANON_BONES {
                wd[pc].mul(rig.real_parent_bind_rot[b])
            } else {
                rig.real_parent_bind_rot[b]
            };
            out.local_rot[b] = parent_obj.conj().mul(world_obj[b]);
        }
    }

    // 7. 30 Finger Bones (`SKEL_{L,R}_Finger00..02`, `Finger11..13`..`Finger41..43`):
    //    Derive exact per-finger palm-inward flexion axis geometrically from `rig.hand_palm_n0`
    //    (`cross(f_dir, palm_n0)` -> positive bend ALWAYS curls fingertips STRICTLY INWARD toward
    //    the palm on both Left & Right hands, invariant to GTA VI local bone axis flips!).
    if frame.has_fingers {
        const DEG2RAD: f32 = PI / 180.0;
        for hand in 0..2usize {
            let base = if hand == 0 { B_L_FINGER_BASE } else { B_R_FINGER_BASE };
            let hand_b = if hand == 0 { B_L_HAND } else { B_R_HAND };
            let hand_f0 = rig.hand_f0[hand];
            let palm_n0 = rig.hand_palm_n0[hand];
            // Spread sign so positive spread fans fingers gently outward around palm_n0.
            let spread_sign = if hand == 0 { 1.0f32 } else { -1.0f32 };
            let b_pinky0 = base + 12;

            for finger in 0..5usize {
                let b0 = base + finger * 3;
                let f_dir = rig.bind_dir(b0, b0 + 1, hand_f0);
                // Thumb curls across the palm toward the pinky knuckle; fingers 1..4 curl directly
                // toward `palm_n0`!
                let curl_target = if finger == 0 && rig.present[b0] && rig.present[b_pinky0] {
                    let to_pinky = v_norm(v_sub(rig.bind_pos[b_pinky0], rig.bind_pos[b0]))
                        .unwrap_or(palm_n0);
                    let mix = v_add(v_scale(to_pinky, 0.65), v_scale(palm_n0, 0.35));
                    v_norm(v_sub(mix, v_scale(f_dir, v_dot(mix, f_dir)))).unwrap_or(palm_n0)
                } else {
                    v_norm(v_sub(palm_n0, v_scale(f_dir, v_dot(palm_n0, f_dir)))).unwrap_or(palm_n0)
                };
                // Right-hand rule: cross(cross(f_dir, curl_target), f_dir) == +curl_target, so
                // positive `bend_deg > 0` ALWAYS curls the finger strictly toward the palm!
                let flex_axis = v_norm(v_cross(f_dir, curl_target))
                    .unwrap_or_else(|| if hand == 0 { [0.0, -1.0, 0.0] } else { [0.0, 1.0, 0.0] });

                let spread_deg = frame.fingers_deg[30 + hand * 5 + finger].clamp(-20.0, 20.0);
                let mut wd_cur = wd[hand_b];
                for phalanx in 0..3usize {
                    let b = b0 + phalanx;
                    if !rig.present[b] {
                        continue;
                    }
                    let bend_deg = frame.fingers_deg[hand * 15 + finger * 3 + phalanx].clamp(-10.0, 95.0);
                    let q_flex = Quat::from_axis_angle(flex_axis, bend_deg * DEG2RAD);
                    let q_spread = if phalanx == 0 && abs_f32(spread_deg) > 0.1 {
                        Quat::from_axis_angle(palm_n0, spread_deg * DEG2RAD * spread_sign)
                    } else {
                        Quat::IDENTITY
                    };
                    wd_cur = wd_cur.mul(q_spread).mul(q_flex);
                    wd[b] = wd_cur;
                    out.world_delta[b] = wd_cur;
                    world_obj[b] = wd_cur.mul(rig.bind_rot[b]);
                    let pc = rig.real_parent_canon[b] as usize;
                    let parent_obj = if pc < NUM_CANON_BONES {
                        wd[pc].mul(rig.real_parent_bind_rot[b])
                    } else {
                        rig.real_parent_bind_rot[b]
                    };
                    out.local_rot[b] = parent_obj.conj().mul(world_obj[b]);
                    mask |= 1u64 << b;
                }
            }
        }
    }

    out.bone_mask = mask;
    out.face_active = enable_facial && frame.has_face;
    if out.face_active {
        let mut fw = build_face_writes(&frame.face);
        if suppress_oral_face_dofs {
            // Yield jaw (`0`) + lips/smile/funnel/pucker/lipup/lipdown (`9..21`) to Spicy
            // Manager's wide-open FaceEngine oral wraparound while keeping VaM eyelids, squints,
            // brows, and cheeks active!
            fw[0].id = 0;
            for item in &mut fw[9..NUM_RAGE_FACE_OUTPUTS] {
                item.id = 0;
            }
        }
        out.face_writes = fw;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vam_parser::{parse_vam_scene_json, VamaArchive};

    #[test]
    fn two_bone_ik_exact_reach_and_soft_clamp() {
        let l1 = 0.30;
        let l2 = 0.25;
        let p0 = [0.0, 0.0, 1.40];
        let pt = [0.25, 0.20, 1.15];
        let pole = [0.35, -0.30, 1.10];
        let (mid, end, _) = solve_two_bone_ik(p0, pt, pole, l1, l2);
        assert!((v_len(v_sub(mid, p0)) - l1).abs() < 1e-4);
        assert!((v_len(v_sub(end, mid)) - l2).abs() < 1e-4);
        assert!(v_len(v_sub(end, pt)) < 1e-4);

        // Over-extended target must remain finite and softly damped (< l1 + l2).
        let (mid2, end2, _) = solve_two_bone_ik(p0, [5.0, 0.0, 1.40], pole, l1, l2);
        assert!(v_is_finite(mid2) && v_is_finite(end2));
        assert!(v_len(v_sub(end2, p0)) < l1 + l2);
    }

    #[test]
    fn rest_pose_yields_identity_deltas() {
        let rig = PedBindRig::default_humanoid();
        let json = br#"{"Animation":{"Clips":[{"AnimationName":"Rest","AnimationLength":"0.5","Loop":"0","Controllers":[
            {"Controller":"hipControl","X":["D000000000000000003"],"Y":["D000000006666863F03"],"Z":["D000000000000000003"],"RotX":["D000000000000000003"],"RotY":["D000000000000000003"],"RotZ":["D000000000000000003"],"RotW":["D000000000000803F03"]},
            {"Controller":"chestControl","X":["D000000000000000003"],"Y":["D00000000A4709D3F03"],"Z":["D000000000000000003"],"RotX":["D000000000000000003"],"RotY":["D000000000000000003"],"RotZ":["D000000000000000003"],"RotW":["D000000000000803F03"]},
            {"Controller":"headControl","X":["D000000000000000003"],"Y":["D00000000A470CD3F03"],"Z":["D000000000000000003"],"RotX":["D000000000000000003"],"RotY":["D000000000000000003"],"RotZ":["D000000000000000003"],"RotW":["D000000000000803F03"]}
        ]}]}}"#;
        let arch = parse_vam_scene_json(json, "Rest", 0, 0).expect("parse");
        let clip = &arch.clips[0];
        let frame = clip.sample(0.0, None);
        let pose = solve_vam_frame(clip, &frame, &rig, RootMotionMode::InPlace, false);
        assert!(pose.world_delta[B_PELVIS].angle_between(Quat::IDENTITY) < 1e-3);
        assert!(pose.world_delta[B_SPINE5].angle_between(Quat::IDENTITY) < 1e-2);
        assert!(pose.world_delta[B_HEAD].angle_between(Quat::IDENTITY) < 1e-3);
    }

    /// Builds a realistic GTA VI RAGE 9 waist-origin bind rig (`GROUND_LOCAL = -1.0 m`,
    /// `SKEL_ROOT = 0.0`, `SKEL_Pelvis = -0.02`, `SKEL_L/R_Foot = -0.92`, `SKEL_Head = +0.66`)
    /// with non-identity L/R flipped bone bind rotations (matching GTA VI `crSkeletonData`).
    fn gta6_waist_origin_rig() -> PedBindRig {
        let mut rig = PedBindRig::default_humanoid();
        for b in 0..NUM_CANON_BONES {
            if b != B_ROOT {
                rig.bind_pos[b][2] -= 1.00;
            }
        }
        // Real GTA VI limbs have non-identity local axes (+X along bone, flipped signs on L vs R)!
        rig.bind_rot[B_PELVIS] = Quat::from_axis_angle([0.0, 0.0, 1.0], 1.5708);
        rig.bind_rot[B_L_THIGH] = Quat::from_axis_angle([0.0, 1.0, 0.0], 1.5708);
        rig.bind_rot[B_L_CALF] = Quat::from_axis_angle([0.0, 1.0, 0.0], 1.5708);
        rig.bind_rot[B_L_FOOT] = Quat::from_axis_angle([1.0, 0.0, 0.0], -0.45);
        rig.bind_rot[B_R_THIGH] = Quat::from_axis_angle([0.0, 1.0, 0.0], -1.5708)
            .mul(Quat::from_axis_angle([0.0, 0.0, 1.0], core::f32::consts::PI));
        rig.bind_rot[B_R_CALF] = rig.bind_rot[B_R_THIGH];
        rig.bind_rot[B_R_FOOT] = Quat::from_axis_angle([1.0, 0.0, 0.0], 0.45);
        rig.bind_rot[B_L_UPPER_ARM] = Quat::from_axis_angle([0.0, 1.0, 0.0], 0.785);
        rig.bind_rot[B_R_UPPER_ARM] = Quat::from_axis_angle([0.0, 1.0, 0.0], -0.785)
            .mul(Quat::from_axis_angle([1.0, 0.0, 0.0], core::f32::consts::PI));
        rig.recompute_metrics();
        rig
    }

    #[test]
    fn gta6_waist_origin_rig_keeps_pelvis_upright_and_legs_pointing_down() {
        let rig = gta6_waist_origin_rig();
        assert!(rig.ankle_z < -0.80 && rig.ankle_z > -1.00, "ankle_z={}", rig.ankle_z);
        assert!(rig.pelvis_z < 0.05 && rig.pelvis_z > -0.10, "pelvis_z={}", rig.pelvis_z);
        assert!(rig.hip_above_ankle > 0.80 && rig.hip_above_ankle < 1.00);

        // Standing VaM rest pose (hip Y=1.05, l/rFoot Y=0.044, knees forward at Y=0.53)
        let json = br#"{"Animation":{"Clips":[{"AnimationName":"Stand","AnimationLength":"0.5","Loop":"0","Controllers":[
            {"Controller":"hipControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.05","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"chestControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.26","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"headControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.62","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"lFootControl","X":[{"t":"0","v":"-0.095","c":"2"}],"Y":[{"t":"0","v":"0.044","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0.585","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"0.811","c":"2"}]},
            {"Controller":"rFootControl","X":[{"t":"0","v":"0.095","c":"2"}],"Y":[{"t":"0","v":"0.044","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0.585","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"0.811","c":"2"}]},
            {"Controller":"lKneeControl","X":[{"t":"0","v":"-0.095","c":"2"}],"Y":[{"t":"0","v":"0.53","c":"2"}],"Z":[{"t":"0","v":"0.08","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"rKneeControl","X":[{"t":"0","v":"0.095","c":"2"}],"Y":[{"t":"0","v":"0.53","c":"2"}],"Z":[{"t":"0","v":"0.08","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]}
        ]}]}}"#;
        let arch = parse_vam_scene_json(json, "Stand", 0, 0).expect("parse");
        let clip = &arch.clips[0];
        let sf = clip.sample(0.0, None);
        let pose = solve_vam_frame(clip, &sf, &rig, RootMotionMode::InPlace, false);

        // Pelvis must stay upright at standing height (root_delta.z ≈ 0, NEVER sinking to pavement!)
        assert!(abs_f32(pose.root_delta[2]) < 0.05, "pelvis sank! root_delta={:?}", pose.root_delta);
        // Both thighs & calves MUST point straight DOWN (-Z), NEVER folding up into torso!
        for &(b, name) in &[
            (B_L_THIGH, "L_Thigh"),
            (B_L_CALF, "L_Calf"),
            (B_R_THIGH, "R_Thigh"),
            (B_R_CALF, "R_Calf"),
        ] {
            let dir = pose.world_delta[b].rotate([0.0, 0.0, -1.0]);
            assert!(dir[2] < -0.92, "{name} folded upward! dir={dir:?}");
        }
        // Feet must remain flat (residual tilt < 15 deg from identity)
        assert!(pose.world_delta[B_L_FOOT].angle_between(Quat::IDENTITY) < 0.25);
        assert!(pose.world_delta[B_R_FOOT].angle_between(Quat::IDENTITY) < 0.25);

        // Also test real 012-Cyber-Striptease frame 0 on the GTA VI waist-origin rig!
        let p012 = fixture_path("cyber-striptease/Saves/scene/CuddleMocap/012 Cyber Striptease.json.gz");
        if let Some(bytes) = gunzip_file(&p012) {
            let a012 = parse_vam_scene_json(&bytes, "012", bytes.len() as u64, 1).expect("parse 012");
            let c0 = &a012.clips[0];
            let f0 = c0.sample(0.0, None);
            let p0 = solve_vam_frame(c0, &f0, &rig, RootMotionMode::InPlace, true);
            assert!(abs_f32(p0.root_delta[2]) < 0.12, "012 frame 0 pelvis sank: {:?}", p0.root_delta);
            let lt = p0.world_delta[B_L_THIGH].rotate([0.0, 0.0, -1.0]);
            let rt = p0.world_delta[B_R_THIGH].rotate([0.0, 0.0, -1.0]);
            let lc = p0.world_delta[B_L_CALF].rotate([0.0, 0.0, -1.0]);
            let rc = p0.world_delta[B_R_CALF].rotate([0.0, 0.0, -1.0]);
            assert!(lt[2] < -0.75 && rt[2] < -0.75, "012 thighs folded up! lt={lt:?} rt={rt:?}");
            assert!(lc[2] < -0.75 && rc[2] < -0.75, "012 calves folded up! lc={lc:?} rc={rc:?}");
        }
    }

    /// Inflates a `.json.gz` file using `miniz_oxide` (zero extra test dependencies!).
    fn gunzip_file(path: &str) -> Option<alloc::vec::Vec<u8>> {
        let gz = std::fs::read(path).ok()?;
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

    fn verify_real_scene(label: &str, gz_path: &str, expected_min_clips: usize, expected_ctrls: u32) {
        let Some(json_bytes) = gunzip_file(gz_path) else {
            eprintln!("[skip] real scene fixture not present at {gz_path}");
            return;
        };
        let arch = parse_vam_scene_json(&json_bytes, label, json_bytes.len() as u64, 42)
            .expect("parse real CuddleMocap scene JSON");
        assert!(
            arch.clips.len() >= expected_min_clips,
            "{label}: expected >= {expected_min_clips} clips, got {}",
            arch.clips.len()
        );
        let rig = PedBindRig::default_humanoid();

        // Verify .vama binary cache round-trip bit-exactness on the full real archive!
        let vama_bytes = arch.to_bytes();
        assert!(VamaArchive::matches_source_stamp(&vama_bytes, json_bytes.len() as u64, 42));
        let roundtrip = VamaArchive::from_bytes(&vama_bytes).expect("VAMA roundtrip");
        assert_eq!(arch.clips.len(), roundtrip.clips.len());
        assert_eq!(arch.clips[0].frames.len(), roundtrip.clips[0].frames.len());
        assert_eq!(arch.clips[0].frames[0], roundtrip.clips[0].frames[0]);

        let mut total_samples = 0usize;
        let mut max_q_err = 0.0f32;
        let mut min_root_z = f32::MAX;
        let mut max_root_z = f32::MIN;
        for clip in &roundtrip.clips {
            assert_eq!(
                clip.controller_count(),
                expected_ctrls,
                "{label}/{}: unexpected controller count",
                clip.name
            );
            assert!(clip.has_fingers, "{label}/{}: expected finger curves", clip.name);
            assert!(clip.has_face, "{label}/{}: expected merged Face layer", clip.name);

            // Sample 120 timestamps across the full duration of every clip and run full IK!
            for s in 0..120 {
                let t = clip.duration_sec * (s as f32) / 119.0;
                let sf = clip.sample(t, None);
                let pose = solve_vam_frame(clip, &sf, &rig, RootMotionMode::InPlace, true);
                assert!(v_is_finite(pose.root_delta), "non-finite root_delta");
                assert!(pose.bone_mask.count_ones() >= 50, "expected body + 30 finger bones");
                assert!(pose.face_active, "expected facial expressions active");
                min_root_z = min_root_z.min(pose.root_delta[2]);
                max_root_z = max_root_z.max(pose.root_delta[2]);
                for b in 0..NUM_CANON_BONES {
                    if (pose.bone_mask & (1u64 << b)) != 0 {
                        let q = pose.local_rot[b];
                        assert!(q.is_finite(), "NaN local_rot on bone {b}");
                        let err = abs_f32(q.norm() - 1.0);
                        max_q_err = max_q_err.max(err);
                        assert!(err < 1e-4, "unit quat drift {err} on bone {b}");
                        let wd = pose.world_delta[b];
                        assert!(wd.is_finite() && abs_f32(wd.norm() - 1.0) < 1e-4);
                    }
                }
                total_samples += 1;
            }
        }
        eprintln!(
            "[REAL SCENE PASS] {label}: {} clips, {} ctrls/clip, json={} KB -> vama={} KB ({:.1}x smaller), {} IK samples, max|q|-1={:.2e}, root_dz=[{:+.2}..{:+.2}]m",
            roundtrip.clips.len(),
            expected_ctrls,
            json_bytes.len() / 1024,
            vama_bytes.len() / 1024,
            (json_bytes.len() as f64) / (vama_bytes.len() as f64),
            total_samples,
            max_q_err,
            min_root_z,
            max_root_z,
        );
    }

    fn fixture_path(rel: &str) -> alloc::string::String {
        if let Ok(dir) = std::env::var("VAM_FIXTURE_DIR") {
            return alloc::format!("{dir}/{rel}");
        }
        alloc::format!("../inbox/bobinson-vam-anims/{rel}")
    }

    #[test]
    fn real_cuddlemocap_012_cyber_striptease_end_to_end() {
        let p = fixture_path("cyber-striptease/Saves/scene/CuddleMocap/012 Cyber Striptease.json.gz");
        verify_real_scene("012-Cyber-Striptease", &p, 3, 15);
    }

    #[test]
    fn real_cuddlemocap_049_confident_part3_end_to_end() {
        let p = fixture_path("confident-part3/Saves/scene/CuddleMocap/049 Confident - Part 3.json.gz");
        verify_real_scene("049-Confident-Part3", &p, 3, 11);
    }

    #[test]
    fn root_motion_in_place_vs_full() {
        let rig = PedBindRig::default_humanoid();
        let json = br#"{"Animation":{"Clips":[{"AnimationName":"Walk","AnimationLength":"1.0","Loop":"0","Controllers":[
            {"Controller":"hipControl","X":[{"t":"0","v":"0","c":"2"},{"t":"1","v":"0.8","c":"2"}],"Y":[{"t":"0","v":"1.05","c":"2"},{"t":"1","v":"1.05","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"},{"t":"1","v":"0.5","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"chestControl","X":[{"t":"0","v":"0","c":"2"},{"t":"1","v":"0.8","c":"2"}],"Y":[{"t":"0","v":"1.26","c":"2"},{"t":"1","v":"1.26","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"},{"t":"1","v":"0.5","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"lFootControl","X":[{"t":"0","v":"-0.1","c":"2"},{"t":"1","v":"0.7","c":"2"}],"Y":[{"t":"0","v":"0.04","c":"2"},{"t":"1","v":"0.04","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"},{"t":"1","v":"0.5","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]}
        ]}]}}"#;
        let arch = parse_vam_scene_json(json, "Walk", 0, 0).expect("parse");
        let clip = &arch.clips[0];
        let sf = clip.sample(1.0, None);
        let in_place = solve_vam_frame(clip, &sf, &rig, RootMotionMode::InPlace, false);
        let full = solve_vam_frame(clip, &sf, &rig, RootMotionMode::Full, false);
        assert!(abs_f32(in_place.root_delta[0]) < 1e-5 && abs_f32(in_place.root_delta[1]) < 1e-5);
        assert!(abs_f32(full.root_delta[0] - 0.8) < 0.02);
        assert!(abs_f32(full.root_delta[1] - 0.5) < 0.02);
    }

    #[test]
    fn real_parent_compensation_handles_intermediate_spine_root_with_zero_error() {
        let mut rig = gta6_waist_origin_rig();
        // Simulate an intermediate `SKEL_Spine_Root` rotated 90 deg around Z between `SKEL_ROOT`
        // and `SKEL_Spine0`, while `SKEL_Spine0` has its own non-identity bind rotation!
        let q_spine_root_bind = Quat::from_axis_angle([0.0, 0.0, 1.0], 1.5708);
        rig.bind_rot[B_SPINE0] = Quat::from_axis_angle([1.0, 0.0, 0.0], 0.35);
        rig.real_parent_canon[B_SPINE0] = B_ROOT as u8;
        rig.real_parent_bind_rot[B_SPINE0] = q_spine_root_bind;
        rig.recompute_metrics();

        let json = br#"{"Animation":{"Clips":[{"AnimationName":"Twist","AnimationLength":"0.5","Loop":"0","Controllers":[
            {"Controller":"hipControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.05","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0.2588","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"0.9659","c":"2"}]},
            {"Controller":"chestControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.26","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"-0.2588","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"0.9659","c":"2"}]},
            {"Controller":"headControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.62","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]}
        ]}]}}"#;
        let arch = parse_vam_scene_json(json, "Twist", 0, 0).expect("parse");
        let clip = &arch.clips[0];
        let sf = clip.sample(0.0, None);
        let pose = solve_vam_frame(clip, &sf, &rig, RootMotionMode::InPlace, false);

        // Reconstruct m_Object[SKEL_Spine0] = (wd[ROOT] * q_spine_root_bind) * local_rot[B_SPINE0]
        let reconstructed = q_spine_root_bind.mul(pose.local_rot[B_SPINE0]);
        let expected = pose.world_delta[B_SPINE0].mul(rig.bind_rot[B_SPINE0]);
        assert!(
            reconstructed.angle_between(expected) < 1e-4,
            "real_parent_bind_rot compensation drift: {}",
            reconstructed.angle_between(expected)
        );
    }

    #[test]
    fn orthonormal_hinge_limbs_have_zero_elbow_and_knee_axial_twist() {
        let rig = gta6_waist_origin_rig();
        // Extreme overhead arm raise + high cross-body kick: orthonormal hinge-plane solver MUST
        // produce pure 1-DOF elbow & knee hinges (0.000 deg forearm/calf axial twist -> zero
        // candy-wrapper twist and zero +/-180 deg twist-clamp cliffs!).
        let json = br#"{"Animation":{"Clips":[{"AnimationName":"Extreme","AnimationLength":"0.5","Loop":"0","Controllers":[
            {"Controller":"hipControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.05","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"chestControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.26","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"lHandControl","X":[{"t":"0","v":"0.25","c":"2"}],"Y":[{"t":"0","v":"1.75","c":"2"}],"Z":[{"t":"0","v":"-0.25","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"lElbowControl","X":[{"t":"0","v":"-0.20","c":"2"}],"Y":[{"t":"0","v":"1.55","c":"2"}],"Z":[{"t":"0","v":"0.35","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"lFootControl","X":[{"t":"0","v":"0.30","c":"2"}],"Y":[{"t":"0","v":"0.75","c":"2"}],"Z":[{"t":"0","v":"0.45","c":"2"}],"RotX":[{"t":"0","v":"0.585","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"0.811","c":"2"}]},
            {"Controller":"lKneeControl","X":[{"t":"0","v":"-0.45","c":"2"}],"Y":[{"t":"0","v":"0.95","c":"2"}],"Z":[{"t":"0","v":"0.25","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]}
        ]}]}}"#;
        let arch = parse_vam_scene_json(json, "Extreme", 0, 0).expect("parse");
        let clip = &arch.clips[0];
        let sf = clip.sample(0.0, None);
        let pose = solve_vam_frame(clip, &sf, &rig, RootMotionMode::InPlace, false);

        // 1. Forearm relative to UpperArm must be a pure 1-DOF elbow hinge (zero axial twist)!
        let el_rel = pose.world_delta[B_L_UPPER_ARM].conj().mul(pose.world_delta[B_L_FOREARM]);
        let farm_bind = rig.bind_dir(B_L_FOREARM, B_L_HAND, [-0.707, 0.0, -0.707]);
        let (_, el_tw) = el_rel.swing_twist(farm_bind);
        assert!(el_tw.angle_between(Quat::IDENTITY) < 0.02, "elbow had non-hinge twist: {}", el_tw.angle_between(Quat::IDENTITY));

        // 2. Calf relative to Thigh must be a pure 1-DOF knee hinge (zero axial twist)!
        let kn_rel = pose.world_delta[B_L_THIGH].conj().mul(pose.world_delta[B_L_CALF]);
        let calf_bind = rig.bind_dir(B_L_CALF, B_L_FOOT, [0.0, 0.0, -1.0]);
        let (_, kn_tw) = kn_rel.swing_twist(calf_bind);
        assert!(kn_tw.angle_between(Quat::IDENTITY) < 0.02, "knee had non-hinge twist: {}", kn_tw.angle_between(Quat::IDENTITY));

        // 3. Hip axial rotation stays finite & well below 180 deg even on extreme cross-body lotus kick!
        let hip_rel = pose.world_delta[B_PELVIS].conj().mul(pose.world_delta[B_L_THIGH]);
        let thigh_bind = rig.bind_dir(B_L_THIGH, B_L_CALF, [0.0, 0.0, -1.0]);
        let (_, hip_tw) = hip_rel.swing_twist(thigh_bind);
        assert!(hip_tw.angle_between(Quat::IDENTITY) <= 1.65, "hip twist flipped: {}", hip_tw.angle_between(Quat::IDENTITY));
    }

    /// Reconstructs world-space FK positions of all 28 body bones from a `SolvedPose` + `PedBindRig`.
    fn fk_body_positions(rig: &PedBindRig, pose: &SolvedPose) -> [[f32; 3]; NUM_BODY_BONES] {
        let mut p = [[0.0f32; 3]; NUM_BODY_BONES];
        p[B_ROOT] = v_add(rig.bind_pos[B_ROOT], pose.root_delta);
        for b in 1..NUM_BODY_BONES {
            if let Some(par) = CANON_PARENT[b] {
                let off = v_sub(rig.bind_pos[b], rig.bind_pos[par]);
                p[b] = v_add(p[par], pose.world_delta[par].rotate(off));
            }
        }
        p
    }

    #[test]
    fn anatomical_fingers_curl_strictly_toward_palm_on_both_hands() {
        let rig = gta6_waist_origin_rig();
        // Verify positive VaM finger bend (+45 deg on every phalanx) curls EVERY single finger
        // strictly INWARD toward `hand_palm_n0` on BOTH Left and Right hands, NEVER backward!
        let json = br#"{"Animation":{"Clips":[{"AnimationName":"Fist","AnimationLength":"0.5","Loop":"0","Controllers":[
            {"Controller":"hipControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.05","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"chestControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.26","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"lHandControl","X":[{"t":"0","v":"-0.55","c":"2"}],"Y":[{"t":"0","v":"0.86","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"rHandControl","X":[{"t":"0","v":"0.55","c":"2"}],"Y":[{"t":"0","v":"0.86","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]}
        ],"FloatParams":[
            {"Storable":"LeftHandFingerControl","Name":"indexProximalBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"LeftHandFingerControl","Name":"indexMiddleBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"LeftHandFingerControl","Name":"indexDistalBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"LeftHandFingerControl","Name":"middleProximalBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"LeftHandFingerControl","Name":"ringProximalBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"LeftHandFingerControl","Name":"pinkyProximalBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"LeftHandFingerControl","Name":"thumbProximalBend","Value":[{"t":"0","v":"35","c":"2"}]},
            {"Storable":"RightHandFingerControl","Name":"indexProximalBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"RightHandFingerControl","Name":"indexMiddleBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"RightHandFingerControl","Name":"indexDistalBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"RightHandFingerControl","Name":"middleProximalBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"RightHandFingerControl","Name":"ringProximalBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"RightHandFingerControl","Name":"pinkyProximalBend","Value":[{"t":"0","v":"45","c":"2"}]},
            {"Storable":"RightHandFingerControl","Name":"thumbProximalBend","Value":[{"t":"0","v":"35","c":"2"}]}
        ]}]}}"#;
        let arch = parse_vam_scene_json(json, "Fist", 0, 0).expect("parse");
        let clip = &arch.clips[0];
        let sf = clip.sample(0.0, None);
        let pose = solve_vam_frame(clip, &sf, &rig, RootMotionMode::InPlace, false);

        for hand in 0..2usize {
            let base = if hand == 0 { B_L_FINGER_BASE } else { B_R_FINGER_BASE };
            let hand_b = if hand == 0 { B_L_HAND } else { B_R_HAND };
            let posed_palm = pose.world_delta[hand_b].rotate(rig.hand_palm_n0[hand]);

            // Check wrist calibration in A-pose rest: with `hand_rot_raw = IDENTITY`, hand world
            // delta must stay near identity (`< 10 deg`), NEVER snapping 45+ deg backward!
            let hand_rest_err = pose.world_delta[hand_b].angle_between(Quat::IDENTITY);
            assert!(hand_rest_err < 0.18, "hand {hand} bent sharply in rest A-pose! err={hand_rest_err}");

            // Every finger 1..4 (Index, Middle, Ring, Pinky) MUST curl strictly toward `+posed_palm`!
            for finger in 1..5usize {
                let b0 = base + finger * 3;
                let b1 = b0 + 1;
                let bind_seg = rig.bind_dir(b0, b1, rig.hand_f0[hand]);
                let rest_dir = pose.world_delta[hand_b].rotate(bind_seg);
                let curled_dir = pose.world_delta[b0].rotate(bind_seg);
                let delta_dir = v_sub(curled_dir, rest_dir);
                let inward = v_dot(delta_dir, posed_palm);
                assert!(
                    inward > 0.45,
                    "hand={hand} finger={finger} curled BACKWARD or flat! inward={inward:+.3}"
                );
            }
        }
    }

    #[test]
    fn real_cuddlemocap_kinematics_invariants_all_720_samples() {
        let rig = gta6_waist_origin_rig();
        for (label, rel) in [
            ("012-Cyber-Striptease", "cyber-striptease/Saves/scene/CuddleMocap/012 Cyber Striptease.json.gz"),
            ("049-Confident-Part3", "confident-part3/Saves/scene/CuddleMocap/049 Confident - Part 3.json.gz"),
        ] {
            let p = fixture_path(rel);
            let Some(json_bytes) = gunzip_file(&p) else {
                eprintln!("[skip] fixture not present: {p}");
                continue;
            };
            let arch = parse_vam_scene_json(&json_bytes, label, json_bytes.len() as u64, 1)
                .expect("parse scene");

            let mut total = 0usize;
            let mut max_floor_err = 0.0f32;
            let mut min_knee_dot = f32::INFINITY;
            let mut min_elbow_dot = f32::INFINITY;
            let mut max_wrist_swing = 0.0f32;
            let mut knee_flips = 0usize;

            for clip in &arch.clips {
                let mut prev_l_knee_dir: Option<[f32; 3]> = None;
                let mut prev_r_knee_dir: Option<[f32; 3]> = None;

                for s in 0..120usize {
                    let t = clip.duration_sec * (s as f32) / 119.0;
                    let sf = clip.sample(t, None);
                    let pose = solve_vam_frame(clip, &sf, &rig, RootMotionMode::InPlace, true);
                    let fk = fk_body_positions(&rig, &pose);
                    total += 1;

                    // 1. Check knees bend strictly FORWARD (`dot(knee_offset, knee_anterior) >= 0`)!
                    let hip_fwd = pose.world_delta[B_PELVIS].rotate([0.0, 1.0, 0.0]);
                    for (side_i, (bt, bc, bf)) in [
                        (B_L_THIGH, B_L_CALF, B_L_FOOT),
                        (B_R_THIGH, B_R_CALF, B_R_FOOT),
                    ].iter().enumerate() {
                        let leg = v_norm(v_sub(fk[*bf], fk[*bt])).unwrap_or([0.0, 0.0, -1.0]);
                        let kv = v_sub(fk[*bc], fk[*bt]);
                        let kp = v_sub(kv, v_scale(leg, v_dot(kv, leg)));
                        if let Some(ku) = v_norm(kp) {
                            let foot_fwd = pose.world_delta[*bf].rotate([0.0, 1.0, 0.0]);
                            let ant = v_norm(v_add(v_scale(foot_fwd, 0.55), v_scale(hip_fwd, 0.45)))
                                .unwrap_or(hip_fwd);
                            let ant_p = v_norm(v_sub(ant, v_scale(leg, v_dot(ant, leg)))).unwrap_or(ant);
                            let kd = v_dot(ku, ant_p);
                            min_knee_dot = min_knee_dot.min(kd);
                            assert!(
                                kd >= 0.0,
                                "{label}/{} s={s} side={side_i}: knee bent BACKWARDS! dot={kd:+.3}",
                                clip.name
                            );
                            // Check pelvis-local knee-plane continuity (immune to whole-body 180 deg spins!)
                            let ku_local = pose.world_delta[B_PELVIS].conj().rotate(ku);
                            let prev = if side_i == 0 { &mut prev_l_knee_dir } else { &mut prev_r_knee_dir };
                            if let Some(pk) = *prev {
                                if v_dot(pk, ku_local) < -0.75 {
                                    knee_flips += 1;
                                }
                            }
                            *prev = Some(ku_local);
                        }
                    }

                    // 2. Check elbows stay in forward-aware anatomical outward/downward hemisphere!
                    for (is_left, (bu, bf, bh)) in [
                        (true, (B_L_UPPER_ARM, B_L_FOREARM, B_L_HAND)),
                        (false, (B_R_UPPER_ARM, B_R_FOREARM, B_R_HAND)),
                    ] {
                        let side_sign = if is_left { -1.0f32 } else { 1.0f32 };
                        let arm = v_norm(v_sub(fk[bh], fk[bu])).unwrap_or([side_sign, 0.0, 0.0]);
                        let ev = v_sub(fk[bf], fk[bu]);
                        let ep = v_sub(ev, v_scale(arm, v_dot(ev, arm)));
                        if let Some(eu) = v_norm(ep) {
                            let ch_inv = pose.world_delta[B_SPINE5].conj();
                            let hand_ch = ch_inv.rotate(v_sub(fk[bh], fk[bu]));
                            let arm_ch = ch_inv.rotate(arm);
                            let fr = smoothstep01((hand_ch[1] - 0.04) / 0.14);
                            let ur = smoothstep01((arm_ch[2] + 0.15) / 0.65);
                            let rx = side_sign * (0.58 * (1.0 - fr) + 0.90 * fr);
                            let ry = -0.52 * (1.0 - fr) + 0.35 * fr;
                            let rz = (-0.42 * (1.0 - fr) - 0.08 * fr) * (1.0 - ur) - 0.55 * ur;
                            let eref = pose.world_delta[B_SPINE5].rotate([rx, ry, rz]);
                            let eref_p = v_norm(v_sub(eref, v_scale(arm, v_dot(eref, arm)))).unwrap_or(eref);
                            let ed = v_dot(eu, eref_p);
                            min_elbow_dot = min_elbow_dot.min(ed);
                            assert!(
                                ed >= -0.35,
                                "{label}/{} s={s} left={is_left}: elbow inverted! dot={ed:+.3}",
                                clip.name
                            );
                        }

                        // 3. Check wrist flexion/deviation stays strictly within anatomical limits!
                        let wrel = pose.world_delta[bf].conj().mul(pose.world_delta[bh]);
                        let farm_dir = rig.bind_dir(bf, bh, [side_sign * 0.707, 0.0, -0.707]);
                        let (ws, wt) = wrel.swing_twist(farm_dir);
                        let ws_ang = ws.angle_between(Quat::IDENTITY);
                        let wt_ang = wt.angle_between(Quat::IDENTITY);
                        max_wrist_swing = max_wrist_swing.max(ws_ang);
                        assert!(ws_ang <= 1.15 && wt_ang <= 1.40, "{label}/{} s={s}: wrist exceeded limit!", clip.name);
                    }

                    // 4. Check planted feet stay pinned to `rig.ankle_z` (ZERO floating!)
                    let lf_sc = sf.ctrls[VamCtrl::LFoot as usize];
                    let rf_sc = sf.ctrls[VamCtrl::RFoot as usize];
                    if lf_sc.present && rf_sc.present {
                        let min_vam_z = unity_pos_to_rage(lf_sc.pos_u)[2].min(unity_pos_to_rage(rf_sc.pos_u)[2]);
                        let scale_z = (rig.hip_above_ankle / (VAM_REF_HIP_Z - 0.044)).clamp(0.70, 1.35);
                        if (min_vam_z - clip.min_foot_z) * scale_z <= 0.045 {
                            let fk_min_z = fk[B_L_FOOT][2].min(fk[B_R_FOOT][2]);
                            let err = abs_f32(fk_min_z - rig.ankle_z);
                            max_floor_err = max_floor_err.max(err);
                            assert!(
                                err < 0.005,
                                "{label}/{} s={s}: planted foot floated! fk_min_z={fk_min_z:+.4} expected={:+.4} err={err:.4}m",
                                clip.name,
                                rig.ankle_z
                            );
                        }
                    }
                }
            }
            assert_eq!(knee_flips, 0, "{label}: detected {knee_flips} 180-deg knee flips!");
            eprintln!(
                "[KINEMATICS PASS] {label}: {total} frames, min_knee_dot={min_knee_dot:+.3}, min_elbow_dot={min_elbow_dot:+.3}, max_wrist_swing={:.1} deg, max_planted_floor_err={:.2} mm, knee_flips={knee_flips}",
                max_wrist_swing * 180.0 / PI,
                max_floor_err * 1000.0,
            );
        }
    }

    #[test]
    fn no_30hz_limb_snaps_across_all_6_real_cuddlemocap_clips() {
        let rig = gta6_waist_origin_rig();
        let bones = [
            (B_L_UPPER_ARM, "L_UArm"),
            (B_L_FOREARM, "L_FArm"),
            (B_R_UPPER_ARM, "R_UArm"),
            (B_R_FOREARM, "R_FArm"),
            (B_L_THIGH, "L_Thigh"),
            (B_L_CALF, "L_Calf"),
            (B_R_THIGH, "R_Thigh"),
            (B_R_CALF, "R_Calf"),
        ];
        for (label, rel) in [
            ("012-Cyber", "cyber-striptease/Saves/scene/CuddleMocap/012 Cyber Striptease.json.gz"),
            ("049-Confident", "confident-part3/Saves/scene/CuddleMocap/049 Confident - Part 3.json.gz"),
        ] {
            let p = fixture_path(rel);
            let Some(json_bytes) = gunzip_file(&p) else {
                eprintln!("[skip] fixture not present: {p}");
                continue;
            };
            let arch = parse_vam_scene_json(&json_bytes, label, json_bytes.len() as u64, 1).expect("parse");
            for clip in &arch.clips {
                let n = clip.frames.len();
                let mut prev_wd = [Quat::IDENTITY; NUM_BODY_BONES];
                let mut prev_fk = [[0.0f32; 3]; NUM_BODY_BONES];
                let mut max_deg = [0.0f32; 8];
                let mut snaps_40 = [0usize; 8];
                let mut max_joint_jump_cm = [0.0f32; 4];

                let mut state = LimbIkTemporalState::EMPTY;
                for f in 0..n {
                    let t = (f as f32) / clip.fps;
                    let sf = clip.sample(t, Some(false));
                    let pose = solve_vam_frame_with_state(
                        clip,
                        &sf,
                        &rig,
                        RootMotionMode::InPlace,
                        false,
                        Some(&mut state),
                        t,
                    );
                    let fk = fk_body_positions(&rig, &pose);
                    if f > 0 {
                        for (bi, &(b, _)) in bones.iter().enumerate() {
                            let ddeg = prev_wd[b].angle_between(pose.world_delta[b]) * 180.0 / PI;
                            if ddeg > max_deg[bi] { max_deg[bi] = ddeg; }
                            if ddeg > 40.0 { snaps_40[bi] += 1; }
                        }
                        for (ji, jb) in [B_L_FOREARM, B_R_FOREARM, B_L_CALF, B_R_CALF].iter().enumerate() {
                            let cm = v_len(v_sub(fk[*jb], prev_fk[*jb])) * 100.0;
                            if cm > max_joint_jump_cm[ji] { max_joint_jump_cm[ji] = cm; }
                        }
                    }
                    prev_wd.copy_from_slice(&pose.world_delta[..NUM_BODY_BONES]);
                    prev_fk = fk;
                }
                assert_eq!(
                    snaps_40,
                    [0; 8],
                    "{label}/{}: detected >40 deg limb snaps: {snaps_40:?}, max_deg={max_deg:?}",
                    clip.name
                );
                assert!(
                    max_deg[4] < 25.0 && max_deg[5] < 25.0 && max_deg[6] < 25.0 && max_deg[7] < 25.0,
                    "{label}/{}: leg max_deg exceeded 25 deg: {:?}",
                    clip.name,
                    &max_deg[4..8]
                );
                eprintln!(
                    "[30HZ SNAP PASS] {label}/{} ({n} frames): max_deg(LU,LF,RU,RF,LT,LC,RT,RC)={:?} | >40deg=0 | max_joint_cm=[{:.1},{:.1},{:.1},{:.1}]",
                    clip.name,
                    max_deg.map(|x| (x * 10.0) as i32 as f32 / 10.0),
                    max_joint_jump_cm[0], max_joint_jump_cm[1], max_joint_jump_cm[2], max_joint_jump_cm[3],
                );
            }
        }
    }

    #[test]
    fn self_body_hand_clearance_pushes_penetrating_wrist_outside_breast_smoothly() {
        let rig = gta6_waist_origin_rig();
        let mut posed = [[0.0f32; 3]; NUM_BODY_BONES];
        posed.copy_from_slice(&rig.bind_pos[..NUM_BODY_BONES]);
        let wd = [Quat::IDENTITY; NUM_CANON_BONES];
        let caps = build_self_body_colliders(&rig, &posed, &wd);

        // Place wrist deep inside the right breast sphere (`caps[3]`)
        let breast_c = caps[3].a;
        let inside = [breast_c[0], breast_c[1] + 0.01, breast_c[2]];
        let pushed = push_point_outside_capsules(inside, &caps, 0.032, [0.0, 1.0, 0.0], 0.22);
        let dist_after = v_len(v_sub(pushed, breast_c));
        assert!(
            dist_after >= caps[3].radius + 0.030,
            "wrist must clear right breast capsule: dist={dist_after:.4}m < {:.4}m",
            caps[3].radius + 0.030
        );
        // Must push forward (+Y) outside the chest, NEVER backward into the ribcage!
        assert!(pushed[1] > breast_c[1], "push must move outward (+Y), got {pushed:?}");

        // Place wrist deep inside the right glute/butt sphere (`caps[6]`) WITH anterior approach
        // bias: MUST still exit STRICTLY POSTERIOR (-Y) out of the butt, NEVER trapped forward!
        let glute_c = caps[6].a;
        let inside_butt = [glute_c[0], glute_c[1] - 0.005, glute_c[2]];
        let pushed_butt = push_point_outside_capsules(inside_butt, &caps, 0.032, [0.0, 1.0, 0.0], 0.22);
        let dist_butt = v_len(v_sub(pushed_butt, glute_c));
        assert!(
            dist_butt >= caps[6].radius + 0.030,
            "wrist must clear right glute capsule: dist={dist_butt:.4}m < {:.4}m",
            caps[6].radius + 0.030
        );
        assert!(
            pushed_butt[1] < glute_c[1] - 0.05,
            "glute push MUST exit strictly posterior (-Y), NEVER forward into pelvis! got {pushed_butt:?} vs glute_c={glute_c:?}"
        );

        // Place wrist deep inside the belly capsule (`caps[1]`): MUST exit forward (+Y)!
        let belly_c = caps[1].a;
        let inside_belly = [belly_c[0], belly_c[1] + 0.01, belly_c[2]];
        let pushed_belly = push_point_outside_capsules(inside_belly, &caps, 0.032, [0.0, 1.0, 0.0], 0.22);
        assert!(
            pushed_belly[1] > belly_c[1] + caps[1].radius,
            "belly push must clear anterior surface (+Y): got {pushed_belly:?}"
        );

        // C1 smoothness check: sweeping hand in 2 mm steps across the breast boundary produces
        // bounded step deltas with ZERO sudden jump!
        let mut prev = push_point_outside_capsules(
            [breast_c[0], breast_c[1] + 0.22, breast_c[2]],
            &caps,
            0.032,
            [0.0, 1.0, 0.0],
            0.22,
        );
        for k in 1..=80 {
            let y = breast_c[1] + 0.22 - (k as f32) * 0.002;
            let cur = push_point_outside_capsules(
                [breast_c[0], y, breast_c[2]],
                &caps,
                0.032,
                [0.0, 1.0, 0.0],
                0.22,
            );
            let step_mm = v_len(v_sub(cur, prev)) * 1000.0;
            assert!(
                step_mm < 6.0,
                "C1 barrier jump at step {k}: step={step_mm:.2}mm"
            );
            prev = cur;
        }
    }

    #[test]
    fn live_vam_mesh_body_surface_fitting_adapts_breast_belly_glute_radii() {
        let rig = gta6_waist_origin_rig();
        let s4 = rig.bind_pos[B_SPINE4];
        let s1 = rig.bind_pos[B_SPINE1];
        let pel = rig.bind_pos[B_PELVIS];

        // Synthesize a curvy VaM/CBBE body mesh cloud (large breasts r≈0.13m, full glutes r≈0.14m,
        // belly bulge +0.14m forward) in `rig.bind_pos` space (`+X` Right, `+Y` Front, `+Z` Up).
        let mut verts = alloc::vec::Vec::new();
        let mut masks = alloc::vec::Vec::new();
        let add_sphere = |verts: &mut alloc::vec::Vec<[f32; 3]>,
                          masks: &mut alloc::vec::Vec<u8>,
                          c: [f32; 3],
                          r: f32,
                          flag: u8| {
            for ai in 0..8 {
                let az = (ai as f32) * (core::f32::consts::TAU / 8.0);
                for ei in -2..=2 {
                    let el = (ei as f32) * 0.45;
                    let (sa, ca) = (az.sin(), az.cos());
                    let (se, ce) = (el.sin(), el.cos());
                    verts.push([c[0] + r * ce * ca, c[1] + r * ce * sa, c[2] + r * se]);
                    masks.push(flag);
                }
            }
        };
        add_sphere(&mut verts, &mut masks, [s4[0] - 0.085, s4[1] + 0.125, s4[2] + 0.01], 0.125, MR_REGION_BREAST_L);
        add_sphere(&mut verts, &mut masks, [s4[0] + 0.085, s4[1] + 0.125, s4[2] + 0.01], 0.125, MR_REGION_BREAST_R);
        add_sphere(&mut verts, &mut masks, [pel[0] - 0.085, pel[1] - 0.105, pel[2] - 0.05], 0.135, MR_REGION_GLUTE_L);
        add_sphere(&mut verts, &mut masks, [pel[0] + 0.085, pel[1] - 0.105, pel[2] - 0.05], 0.135, MR_REGION_GLUTE_R);
        for k in 0..24 {
            let x = -0.10 + (k as f32) * (0.20 / 23.0);
            verts.push([s1[0] + x, s1[1] + 0.140, s1[2] + 0.03]);
            masks.push(0);
        }

        let prof = fit_body_surface_profile_from_vertices(&rig, &verts, &masks)
            .expect("curvy VaM mesh must fit BodySurfaceProfile");
        assert!(prof.from_live_mesh);
        assert!(prof.l_breast_r >= 0.110 && prof.r_breast_r >= 0.110, "breast_r={:.3}/{:.3}", prof.l_breast_r, prof.r_breast_r);
        assert!(prof.l_glute_r >= 0.120 && prof.r_glute_r >= 0.120, "glute_r={:.3}/{:.3}", prof.l_glute_r, prof.r_glute_r);
        assert!(prof.belly_r >= 0.130, "belly_r={:.3}", prof.belly_r);
        assert!(prof.l_glute_off[1] < -0.05 && prof.r_glute_off[1] < -0.05, "glutes must sit posterior (-Y)");
    }

    #[test]
    fn segment1_heel_lift_lowers_cowgirl_4cm_while_preserving_segment3_exact() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../inbox/bobinson-vam-anims/cyber-striptease/Saves/scene/CuddleMocap/012 Cyber Striptease.json.gz"
        );
        if !std::path::Path::new(path).exists() {
            return;
        }
        let gz = std::fs::read(path).expect("read 012 gz");
        let raw = miniz_oxide::inflate::decompress_to_vec(&gz[10..gz.len() - 8])
            .or_else(|_| {
                let mut i = 10usize;
                if (gz[3] & 0x08) != 0 {
                    while i < gz.len() && gz[i] != 0 { i += 1; }
                    i += 1;
                }
                miniz_oxide::inflate::decompress_to_vec(&gz[i..gz.len() - 8])
            })
            .expect("gunzip 012");
        let arch = parse_vam_scene_json(&raw, "012 Cyber Striptease", 0, 0).expect("parse 012");
        let seg1 = &arch.clips[0];
        let seg2 = &arch.clips[1];
        let seg3 = &arch.clips[2];

        let hl1 = compute_clip_heel_lift_m(seg1);
        let hl2 = compute_clip_heel_lift_m(seg2);
        let hl3 = compute_clip_heel_lift_m(seg3);
        let hl_dude = compute_clip_heel_lift_m(&seg1.partner.as_ref().unwrap().clip);
        assert!(
            hl1 > 0.035 && hl1 < 0.050,
            "Segment 1 high-heel lift must be ~4.1 cm, got {hl1:.4}m"
        );
        assert!(hl2 < 0.005, "Segment 2 barefoot lift must be ~0, got {hl2:.4}m");
        assert!(hl3 < 0.005, "Segment 3 barefoot lift must be ~0 (preserve exact oral alignment!), got {hl3:.4}m");
        assert!(hl_dude < 1e-4, "Seated partner must have 0 heel lift, got {hl_dude:.4}m");
    }

    #[test]
    fn oral_face_suppression_yields_jaw_and_lips_while_preserving_eyes_and_brows() {
        let rig = gta6_waist_origin_rig();
        let clip = VamaClip {
            name: String::from("OralTest"),
            segment: String::from("Seg3"),
            actor_name: String::from("Girl"),
            duration_sec: 1.0,
            fps: 30.0,
            looped: true,
            ctrl_mask: VamCtrl::Hip.bit(),
            has_fingers: false,
            has_face: true,
            anchor_hip_r: [0.0, 0.0, 0.96],
            anchor_yaw_rad: 0.0,
            min_foot_z: 0.04,
            frames: alloc::vec![crate::vam_parser::VamaFrame {
                ctrls: alloc::vec![crate::vam_parser::PackedCtrlPose {
                    pos: [0.0, 0.96, 0.0],
                    rot_q16: Quat::IDENTITY.pack_i16(),
                }],
                fingers: [0; crate::vam_parser::NUM_FINGER_PARAMS],
                face: [5000; crate::vam_parser::NUM_FACE_CHANNELS],
            }],
            partner: None,
            audio_events: alloc::vec::Vec::new(),
            moan_events: alloc::vec::Vec::new(),
        };
        let sf = clip.sample(0.0, Some(true));
        let p_norm = solve_vam_frame_opts(&clip, &sf, &rig, RootMotionMode::InPlace, true, None, 0.0, None, true, 0.015, None, false);
        let p_oral = solve_vam_frame_opts(&clip, &sf, &rig, RootMotionMode::InPlace, true, None, 0.0, None, true, 0.015, None, true);
        assert!(p_norm.face_active && p_oral.face_active);
        assert_ne!(p_norm.face_writes[0].id, 0);
        assert_eq!(p_oral.face_writes[0].id, 0, "jaw must yield during live oral");
        assert_eq!(p_oral.face_writes[11].id, 0, "lip funnel must yield during live oral");
        assert_ne!(p_oral.face_writes[1].id, 0, "eyelids must stay active during live oral");
        assert_ne!(p_oral.face_writes[5].id, 0, "brows must stay active during live oral");
    }

    #[test]
    fn partner_body_and_riding_thigh_clearance_keep_hands_and_knees_outside_partner() {
        let rig_a = gta6_waist_origin_rig();
        let rig_b = gta6_waist_origin_rig();
        // Partner B positioned directly in front (+Y = 0.24 m), facing back toward Actor A (180 deg).
        let mut posed_b = [[0.0f32; 3]; NUM_BODY_BONES];
        posed_b.copy_from_slice(&rig_b.bind_pos[..NUM_BODY_BONES]);
        let wd_b = [Quat::IDENTITY; NUM_CANON_BONES];
        let caps_b = build_self_body_colliders(&rig_b, &posed_b, &wd_b);
        let partner = transform_colliders_to_self(&caps_b, core::f32::consts::PI, [0.0, 0.24, 0.0]);

        // 1. Hand reaching directly into Partner B's ribcage center (`y = 0.24 m`) MUST push cleanly
        //    back toward Actor A (`y < 0.24 - ribcage_r`)!
        let p_chest = partner.capsules[0].a;
        let hand_inside = [p_chest[0], p_chest[1] - 0.01, p_chest[2]];
        let pushed_h = push_point_outside_capsules(hand_inside, &partner.capsules, 0.024, [0.0, -1.0, 0.0], 0.22);
        assert!(
            pushed_h[1] < p_chest[1] - partner.capsules[0].radius,
            "hand inside partner chest must exit toward self: pushed_y={:.3} vs chest_y={:.3} r={:.3}",
            pushed_h[1],
            p_chest[1],
            partner.capsules[0].radius
        );

        // 2. Riding cowgirl: Actor A's knees/thighs overlapping Partner B's pelvis (`caps[4]`) MUST
        //    be abducted laterally outward (wider knee X spread with partner colliders than without)!
        let json = br#"{"Animation":{"Clips":[{"AnimationName":"Ride","AnimationLength":"0.5","Loop":"0","Controllers":[
            {"Controller":"hipControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"0.86","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"chestControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.12","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"lFootControl","X":[{"t":"0","v":"-0.08","c":"2"}],"Y":[{"t":"0","v":"0.05","c":"2"}],"Z":[{"t":"0","v":"0.08","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"rFootControl","X":[{"t":"0","v":"0.08","c":"2"}],"Y":[{"t":"0","v":"0.05","c":"2"}],"Z":[{"t":"0","v":"0.08","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"lKneeControl","X":[{"t":"0","v":"-0.09","c":"2"}],"Y":[{"t":"0","v":"0.52","c":"2"}],"Z":[{"t":"0","v":"0.22","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"rKneeControl","X":[{"t":"0","v":"0.09","c":"2"}],"Y":[{"t":"0","v":"0.52","c":"2"}],"Z":[{"t":"0","v":"0.22","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]}
        ]}]}}"#;
        let arch = parse_vam_scene_json(json, "Ride", 0, 0).expect("parse ride");
        let clip = &arch.clips[0];
        let sf = clip.sample(0.0, None);
        // Place partner pelvis right at Actor A's knees (`y = +0.20, z = -0.35`)
        let partner_ride = transform_colliders_to_self(&caps_b, core::f32::consts::PI, [0.0, 0.20, -0.35]);
        let p_no = solve_vam_frame_opts(clip, &sf, &rig_a, RootMotionMode::Full, false, None, 0.0, Some(1.0), true, 0.015, None, false);
        let p_yes = solve_vam_frame_opts(clip, &sf, &rig_a, RootMotionMode::Full, false, None, 0.0, Some(1.0), true, 0.015, Some(&partner_ride), false);

        let thigh_off_r = v_sub(rig_a.bind_pos[B_R_CALF], rig_a.bind_pos[B_R_THIGH]);
        let r_knee_no = p_no.world_delta[B_R_THIGH].rotate(thigh_off_r)[0];
        let r_knee_yes = p_yes.world_delta[B_R_THIGH].rotate(thigh_off_r)[0];
        assert!(
            r_knee_yes > r_knee_no + 0.015,
            "riding thigh clearance must abduct right knee outward around partner hips: no={r_knee_no:.3} yes={r_knee_yes:.3}"
        );
    }

    #[test]
    fn segment3_oral_right_arm_never_folds_backward_behind_shoulder() {
        let p = fixture_path("cyber-striptease/Saves/scene/CuddleMocap/012 Cyber Striptease.json.gz");
        let Some(json_bytes) = gunzip_file(&p) else {
            eprintln!("[skip] fixture not present: {p}");
            return;
        };
        let arch = parse_vam_scene_json(&json_bytes, "012-Cyber", json_bytes.len() as u64, 1)
            .expect("parse scene");
        let clip_c = arch
            .clips
            .iter()
            .find(|c| c.name.contains("Anim C1"))
            .expect("Anim C1 clip");
        let partner = clip_c.partner.as_ref().expect("Anim C1 partner");

        let rig_a = gta6_waist_origin_rig();
        let rig_b = gta6_waist_origin_rig();
        let mut st_a = LimbIkTemporalState::EMPTY;
        let mut st_b = LimbIkTemporalState::EMPTY;

        let mut worst_r_fwd = f32::INFINITY;
        let mut worst_r_t = 0.0f32;
        let mut worst_r_info = ([0.0f32; 3], [0.0f32; 3]);
        let mut worst_l_fwd = f32::INFINITY;
        let mut worst_l_t = 0.0f32;
        let mut worst_l_info = ([0.0f32; 3], [0.0f32; 3]);
        let mut checked_r = 0usize;
        let mut checked_l = 0usize;

        // Sweep the entire second half of Segment 3 (`t = 90..240 s`, 30 Hz = 4,500 paired frames!)
        // with live `TheDUDE` PartnerBodyColliders enabled — this is the exact kneeling oral /
        // handjob window where Lucia's right arm previously folded backward behind her shoulder.
        let dt = 1.0f32 / 30.0;
        let mut t = 90.0f32;
        while t <= clip_c.duration_sec.min(240.0) {
            let sf_b = partner.clip.sample(t, Some(true));
            let pose_b = solve_vam_frame_opts(
                &partner.clip,
                &sf_b,
                &rig_b,
                RootMotionMode::Full,
                false,
                Some(&mut st_b),
                t,
                Some(1.0),
                true,
                0.015,
                None,
                false,
            );
            let partner_caps = transform_colliders_to_self(
                &pose_b.self_colliders,
                partner.rel_yaw_rad,
                [partner.rel_pos_r[0], partner.rel_pos_r[1], 0.0],
            );

            let sf_a = clip_c.sample(t, Some(true));
            let pose_a = solve_vam_frame_opts(
                clip_c,
                &sf_a,
                &rig_a,
                RootMotionMode::Full,
                true,
                Some(&mut st_a),
                t,
                Some(1.0),
                true,
                0.015,
                Some(&partner_caps),
                true,
            );
            let fk = fk_body_positions(&rig_a, &pose_a);
            let chest_inv = pose_a.world_delta[B_SPINE5].conj();

            for (is_right, bu, bf, bh) in [
                (true, B_R_UPPER_ARM, B_R_FOREARM, B_R_HAND),
                (false, B_L_UPPER_ARM, B_L_FOREARM, B_L_HAND),
            ] {
                let hand_ch = chest_inv.rotate(v_sub(fk[bh], fk[bu]));
                let uarm_ch = chest_inv.rotate(
                    v_norm(v_sub(fk[bf], fk[bu])).unwrap_or([0.0, 0.0, -1.0]),
                );
                if hand_ch[1] > 0.12 {
                    if is_right {
                        checked_r += 1;
                        if uarm_ch[1] < worst_r_fwd {
                            worst_r_fwd = uarm_ch[1];
                            worst_r_t = t;
                            worst_r_info = (hand_ch, uarm_ch);
                        }
                    } else {
                        checked_l += 1;
                        if uarm_ch[1] < worst_l_fwd {
                            worst_l_fwd = uarm_ch[1];
                            worst_l_t = t;
                            worst_l_info = (hand_ch, uarm_ch);
                        }
                    }
                }
            }
            t += dt;
        }

        eprintln!(
            "[SEG3 ORAL ARM CHECK] R={checked_r} worst_r_fwd={worst_r_fwd:+.3} @ t={worst_r_t:.1}s hand={:?} uarm={:?} | L={checked_l} worst_l_fwd={worst_l_fwd:+.3} @ t={worst_l_t:.1}s hand={:?} uarm={:?}",
            worst_r_info.0, worst_r_info.1, worst_l_info.0, worst_l_info.1
        );
        assert!(checked_r > 100, "expected >100 forward-reaching right-arm frames in Seg 3");
        // Natural relaxed elbow with hand close to front chest can dip slightly behind the frontal
        // plane (`-20..-28 deg`, `uarm_y >= -0.50`), whereas the old posterior-fold stump bug
        // folded the upper arm `-55..-80 deg` straight behind the scapula (`uarm_y < -0.70`)!
        assert!(
            worst_r_fwd >= -0.52,
            "Seg 3 right upper arm folded sharply behind shoulder! worst_r_fwd={worst_r_fwd:+.3} @ t={worst_r_t:.1}s"
        );
        assert!(
            worst_l_fwd >= -0.52,
            "Seg 3 left upper arm folded sharply behind shoulder! worst_l_fwd={worst_l_fwd:+.3} @ t={worst_l_t:.1}s"
        );
    }

    #[test]
    fn supine_spine_clamp_prevents_arched_back_and_am_scale_aligns_paired_world_height() {
        // 1. Supine male lying flat on his back (`hip_rot` pitched -90 deg backward, `chest_rot`
        //    over-extended another -45 deg backward): `clamp_spine_back_extension` MUST cap
        //    backward thoracolumbar arch <= 19 deg while supine pelvis stays <= 3 cm off floor!
        let mut rig_m = gta6_waist_origin_rig();
        rig_m.pelvis_z = 0.06;
        rig_m.ankle_z = -0.90;
        rig_m.hip_above_ankle = 0.96;

        // Unity X = -90 deg -> RAGE X = +90 deg (lying supine on back, facing +Z sky!)
        let q_supine_u = Quat::from_axis_angle([1.0, 0.0, 0.0], -core::f32::consts::FRAC_PI_2);
        // Chest arched 45 deg further backward (`-135 deg` Unity X)
        let q_arch_u = Quat::from_axis_angle([1.0, 0.0, 0.0], -2.3562);
        let clip = VamaClip {
            name: String::from("SupineTest"),
            segment: String::from("Seg1"),
            actor_name: String::from("TheDUDE"),
            duration_sec: 1.0,
            fps: 30.0,
            looped: true,
            ctrl_mask: VamCtrl::Hip.bit() | VamCtrl::Chest.bit(),
            has_fingers: false,
            has_face: false,
            anchor_hip_r: [0.0, 0.0, 0.08],
            anchor_yaw_rad: 0.0,
            min_foot_z: 0.04,
            frames: alloc::vec![crate::vam_parser::VamaFrame {
                ctrls: alloc::vec![
                    crate::vam_parser::PackedCtrlPose {
                        pos: [0.0, 0.07, 0.0], // lying 3 cm above floor
                        rot_q16: q_supine_u.pack_i16(),
                    },
                    crate::vam_parser::PackedCtrlPose {
                        pos: [0.0, 0.14, -0.32], // chest slightly higher anteriorly
                        rot_q16: q_arch_u.pack_i16(),
                    },
                ],
                fingers: [0; crate::vam_parser::NUM_FINGER_PARAMS],
                face: [0; crate::vam_parser::NUM_FACE_CHANNELS],
            }],
            partner: None,
            audio_events: alloc::vec::Vec::new(),
            moan_events: alloc::vec::Vec::new(),
        };
        let sf = clip.sample(0.0, None);
        let pose = solve_vam_frame_opts(
            &clip, &sf, &rig_m, RootMotionMode::Full, false, None, 0.0, Some(1.0), true, 0.015, None, false,
        );
        // Pelvis Z must rest near floor (~3 cm above ankle_z), NOT jacked 10 cm into a bridge!
        let pel_above_ankle = (rig_m.pelvis_z + pose.root_delta[2]) - rig_m.ankle_z;
        assert!(
            (0.048..=0.068).contains(&pel_above_ankle),
            "supine pelvis must rest flush ON TOP of asphalt (zero sinking, zero bridge)! pel_above_ankle={pel_above_ankle:.3}m"
        );
        // Spine backward arch (`rel_up.y` in pelvis frame) must be clamped <= sin(19 deg) ≈ 0.326!
        let rel = pose.world_delta[B_PELVIS].conj().mul(pose.world_delta[B_SPINE5]);
        let rel_up = rel.rotate([0.0, 0.0, 1.0]);
        assert!(
            rel_up[1] >= -0.33,
            "supine spine arched violently backward! rel_up={rel_up:?}"
        );

        // 2. Paired AM height scale compensation (`am_scale = 0.942`): world-space height above
        //    floor (`am_scale * local_height`) and world XY (`am_scale * root_xy`) match 1.00x < 2 mm!
        let mut rig_100 = gta6_waist_origin_rig();
        rig_100.am_scale = 1.0;
        let mut rig_094 = gta6_waist_origin_rig();
        rig_094.am_scale = 0.942;

        let clip_p = VamaClip {
            name: String::from("ScaleTest"),
            segment: String::from("Seg1"),
            actor_name: String::from("Girl"),
            duration_sec: 1.0,
            fps: 30.0,
            looped: true,
            ctrl_mask: VamCtrl::Hip.bit() | VamCtrl::Chest.bit(),
            has_fingers: false,
            has_face: false,
            anchor_hip_r: [0.0, 0.0, 0.80],
            anchor_yaw_rad: 0.0,
            min_foot_z: 0.04,
            frames: alloc::vec![crate::vam_parser::VamaFrame {
                ctrls: alloc::vec![
                    crate::vam_parser::PackedCtrlPose {
                        pos: [0.0, 0.64, 0.70], // 60 cm above floor, 70 cm forward travel
                        rot_q16: Quat::IDENTITY.pack_i16(),
                    },
                    crate::vam_parser::PackedCtrlPose {
                        pos: [0.0, 0.90, 0.70],
                        rot_q16: Quat::IDENTITY.pack_i16(),
                    },
                ],
                fingers: [0; crate::vam_parser::NUM_FINGER_PARAMS],
                face: [0; crate::vam_parser::NUM_FACE_CHANNELS],
            }],
            partner: None,
            audio_events: alloc::vec::Vec::new(),
            moan_events: alloc::vec::Vec::new(),
        };
        let sfp = clip_p.sample(0.0, None);
        let p100 = solve_vam_frame_opts(
            &clip_p, &sfp, &rig_100, RootMotionMode::Full, false, None, 0.0, Some(1.0), true, 0.015, None, false,
        );
        let p094 = solve_vam_frame_opts(
            &clip_p, &sfp, &rig_094, RootMotionMode::Full, false, None, 0.0, Some(1.0), true, 0.015, None, false,
        );
        let wz_100 = (rig_100.pelvis_z + p100.root_delta[2]) - rig_100.ankle_z;
        let wz_094 = rig_094.am_scale * ((rig_094.pelvis_z + p094.root_delta[2]) - rig_094.ankle_z);
        let wy_100 = p100.root_delta[1];
        let wy_094 = rig_094.am_scale * p094.root_delta[1];
        assert!((wz_100 - wz_094).abs() < 0.002, "world Z mismatch: 1.00={wz_100:.4} vs 0.942={wz_094:.4}");
        assert!((wy_100 - wy_094).abs() < 0.002, "world Y mismatch: 1.00={wy_100:.4} vs 0.942={wy_094:.4}");
    }

    #[test]
    fn self_contact_retargeting_adapts_breast_and_glute_touch_to_curvy_proportions() {
        let mut rig_lean = gta6_waist_origin_rig();
        rig_lean.body_surface.l_breast_r = 0.080;
        rig_lean.body_surface.r_glute_r = 0.095;

        let mut rig_curvy = gta6_waist_origin_rig();
        rig_curvy.body_surface.l_breast_r = 0.128; // curvy VaM/CBBE breast (+4.8 cm!)
        rig_curvy.body_surface.r_glute_r = 0.142;  // curvy VaM/CBBE glute (+4.7 cm!)

        // VaM clip where left hand touches left breast (`x=-0.08, y=1.28, z=+0.15`) and right hand
        // touches right glute (`x=+0.08, y=0.92, z=-0.16`)!
        let json = br#"{"Animation":{"Clips":[{"AnimationName":"Touch","AnimationLength":"0.5","Loop":"0","Controllers":[
            {"Controller":"hipControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"0.96","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"chestControl","X":[{"t":"0","v":"0","c":"2"}],"Y":[{"t":"0","v":"1.26","c":"2"}],"Z":[{"t":"0","v":"0","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"lHandControl","X":[{"t":"0","v":"-0.08","c":"2"}],"Y":[{"t":"0","v":"1.27","c":"2"}],"Z":[{"t":"0","v":"0.14","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]},
            {"Controller":"rHandControl","X":[{"t":"0","v":"0.08","c":"2"}],"Y":[{"t":"0","v":"0.92","c":"2"}],"Z":[{"t":"0","v":"-0.14","c":"2"}],"RotX":[{"t":"0","v":"0","c":"2"}],"RotY":[{"t":"0","v":"0","c":"2"}],"RotZ":[{"t":"0","v":"0","c":"2"}],"RotW":[{"t":"0","v":"1","c":"2"}]}
        ]}]}}"#;
        let arch = parse_vam_scene_json(json, "Touch", 0, 0).expect("parse");
        let clip = &arch.clips[0];
        let sf = clip.sample(0.0, None);
        let p_lean = solve_vam_frame_opts(clip, &sf, &rig_lean, RootMotionMode::InPlace, false, None, 0.0, None, true, 0.015, None, false);
        let p_curvy = solve_vam_frame_opts(clip, &sf, &rig_curvy, RootMotionMode::InPlace, false, None, 0.0, None, true, 0.015, None, false);

        let fk_lean = fk_body_positions(&rig_lean, &p_lean);
        let fk_curvy = fk_body_positions(&rig_curvy, &p_curvy);

        // Curvy breast touch MUST sit further forward (+Y) on the curvy outer breast skin, and curvy
        // glute touch MUST sit further backward (-Y) on the curvy outer glute skin!
        assert!(
            fk_curvy[B_L_HAND][1] > fk_lean[B_L_HAND][1] + 0.02,
            "left hand did not retarget forward onto curvy breast surface! lean_y={:.3} curvy_y={:.3}",
            fk_lean[B_L_HAND][1], fk_curvy[B_L_HAND][1]
        );
        assert!(
            fk_curvy[B_R_HAND][1] < fk_lean[B_R_HAND][1] - 0.02,
            "right hand did not retarget backward onto curvy glute surface! lean_y={:.3} curvy_y={:.3}",
            fk_lean[B_R_HAND][1], fk_curvy[B_R_HAND][1]
        );
    }

    #[test]
    fn supine_hands_stay_above_asphalt_floor() {
        let rig_m = gta6_waist_origin_rig();
        let q_supine = Quat::from_axis_angle([1.0, 0.0, 0.0], 1.5708);
        let clip = VamaClip {
            name: String::from("SupineArms"),
            segment: String::from("Seg1"),
            actor_name: String::from("TheDUDE"),
            duration_sec: 1.0,
            fps: 30.0,
            looped: true,
            ctrl_mask: VamCtrl::Hip.bit()
                | VamCtrl::Chest.bit()
                | VamCtrl::LHand.bit()
                | VamCtrl::RHand.bit(),
            has_fingers: false,
            has_face: false,
            anchor_hip_r: [0.0, 0.0, 0.08],
            anchor_yaw_rad: 0.0,
            min_foot_z: 0.04,
            frames: alloc::vec![crate::vam_parser::VamaFrame {
                ctrls: alloc::vec![
                    crate::vam_parser::PackedCtrlPose {
                        pos: [0.0, 0.06, 0.0],
                        rot_q16: q_supine.pack_i16(),
                    },
                    crate::vam_parser::PackedCtrlPose {
                        pos: [0.0, 0.07, -0.30],
                        rot_q16: q_supine.pack_i16(),
                    },
                    // VaM hands dipping BELOW the asphalt (`Y = -0.05` Unity = below floor!)
                    crate::vam_parser::PackedCtrlPose {
                        pos: [-0.42, -0.05, -0.10],
                        rot_q16: Quat::IDENTITY.pack_i16(),
                    },
                    crate::vam_parser::PackedCtrlPose {
                        pos: [0.42, -0.05, -0.10],
                        rot_q16: Quat::IDENTITY.pack_i16(),
                    },
                ],
                fingers: [0; crate::vam_parser::NUM_FINGER_PARAMS],
                face: [0; crate::vam_parser::NUM_FACE_CHANNELS],
            }],
            partner: None,
            audio_events: alloc::vec::Vec::new(),
            moan_events: alloc::vec::Vec::new(),
        };
        let sf = clip.sample(0.0, None);
        let pose = solve_vam_frame_opts(
            &clip, &sf, &rig_m, RootMotionMode::Full, false, None, 0.0, Some(1.0), true, 0.015, None, false,
        );
        let fk = fk_body_positions(&rig_m, &pose);
        assert!(
            fk[B_L_HAND][2] >= rig_m.ankle_z + 0.042,
            "supine left hand sank into asphalt! z={:.3} ankle_z={:.3}",
            fk[B_L_HAND][2], rig_m.ankle_z
        );
        assert!(
            fk[B_R_HAND][2] >= rig_m.ankle_z + 0.042,
            "supine right hand sank into asphalt! z={:.3} ankle_z={:.3}",
            fk[B_R_HAND][2], rig_m.ankle_z
        );
    }

    #[test]
    fn lipsync_facial_blend_drives_jaw_and_yields_cleanly_during_oral() {
        // 1. Active moan RMS drives jaw opening (negative jaw.y in FaceEngine!) & funnel
        let mut fw = [RageFaceWrite::default(); NUM_RAGE_FACE_OUTPUTS];
        assert!(merge_lipsync_into_face_writes(&mut fw, false, 0.75, 0, false));
        assert_eq!(fw[0].id, 0xFFA7_2C3E);
        assert!(fw[0].y < -0.25, "jaw must open negatively in FaceEngine: y={}", fw[0].y);
        assert!(fw[11].x > 0.25, "funnel.1 must open with vocal RMS: x={}", fw[11].x);

        // 2. Oral suppression yields jaw (`0`) + lips (`9..21`) cleanly while keeping eyes/brows!
        let mut fw_oral = [RageFaceWrite::default(); NUM_RAGE_FACE_OUTPUTS];
        assert!(merge_lipsync_into_face_writes(&mut fw_oral, false, 0.85, 2, true));
        assert_eq!(fw_oral[0].id, 0, "jaw must yield to Spicy Manager oral wraparound");
        for i in 9..NUM_RAGE_FACE_OUTPUTS {
            assert_eq!(fw_oral[i].id, 0, "lip channel {i} must yield during oral");
        }
        assert!(fw_oral[1].id != 0 && fw_oral[1].x < -0.2, "eyelid expression still active during orgasm");
    }

    #[test]
    fn real_017_her_sex_playlist_has_zero_limb_snaps_across_all_5_clips() {
        let path = format!(
            "{}/../inbox/bobinson-20270101-1041/CuddleMocap.017-Her-Sex-Playlist.4.var",
            env!("CARGO_MANIFEST_DIR")
        );
        if !std::path::Path::new(&path).exists() {
            return;
        }
        let raw = std::fs::read(&path).expect("read 017.var");
        let arch = crate::vam_parser::parse_vam_var_bytes(&raw, "017", 1, 2).expect("parse 017.var");
        let rig_f = gta6_waist_origin_rig();
        let mut total_frames = 0usize;
        let mut max_jump_deg = 0.0f32;
        let mut snaps = 0usize;
        const LIMBS: [usize; 8] = [
            B_L_UPPER_ARM, B_L_FOREARM, B_R_UPPER_ARM, B_R_FOREARM,
            B_L_THIGH, B_L_CALF, B_R_THIGH, B_R_CALF,
        ];

        for clip in &arch.clips {
            let mut temporal = LimbIkTemporalState::EMPTY;
            let mut prev_wd = [Quat::IDENTITY; 8];
            let mut have_prev = false;
            let dt = 1.0 / 30.0;
            let steps = ((clip.duration_sec / dt).ceil() as usize).clamp(1, 3600);
            for s in 0..steps {
                let t = (s as f32) * dt;
                let sf = clip.sample(t, Some(false));
                let pose = solve_vam_frame_opts(
                    clip, &sf, &rig_f, RootMotionMode::Full, false,
                    Some(&mut temporal), t, Some(1.0), true, 0.015, None, false,
                );
                total_frames += 1;
                if have_prev {
                    for (li, &b) in LIMBS.iter().enumerate() {
                        let d_deg = prev_wd[li].angle_between(pose.world_delta[b]) * (180.0 / core::f32::consts::PI);
                        if d_deg > max_jump_deg {
                            max_jump_deg = d_deg;
                        }
                        if d_deg > 38.0 {
                            snaps += 1;
                            if snaps <= 20 {
                                std::eprintln!("017 SNAP clip='{}' t={t:.2}s bone={b} jump={d_deg:.1}deg", clip.name);
                            }
                        }
                    }
                }
                for (li, &b) in LIMBS.iter().enumerate() {
                    prev_wd[li] = pose.world_delta[b];
                }
                have_prev = true;
            }
        }
        assert!(total_frames > 1000, "expected >1000 frames across 017.var, got {total_frames}");
        assert_eq!(snaps, 0, "017-Her-Sex-Playlist had {snaps} limb snaps >38deg (max={max_jump_deg:.1}deg)");
    }
}
