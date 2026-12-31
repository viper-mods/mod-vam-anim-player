# Changelog

## v0.1.0-beta.4

- **Fixed GTA VI Waist-Origin Leg & Pelvis Geometry (`ik_solver.rs`):** GTA VI's `crSkeleton` origin sits at waist/pelvis height (`GROUND_LOCAL = -1.0 m`, `SKEL_Pelvis ≈ -0.02 m`, `SKEL_L/R_Foot ≈ -0.92 m`), NOT at the floor (`z = 0`). Removed the erroneous `0.02..0.20` ankle clamp and made `PedBindRig` + `solve_vam_frame` fully coordinate-origin invariant (`hip_above_ankle = pelvis_z - ankle_z`, foot targets anchored to real `rig.ankle_z ≈ -0.92 m`, pelvis grounded relative to `rig.pelvis_z`). Fixes pelvis sinking to the pavement and legs folding upward into the torso!
- **Fixed `part1+` Clothing, Shoe & Accessory Stretching (`extra_parents` @ `skel + 0x198`):** Replaced `SkeletonBufferView::parent_index` with GTA VI `1.0.2.1`'s exact `part0_parents` (`[sd0 + 0x40]`) + `extra_parents` (`[skel + 0x198]`) global parent lookup in `read_ped_bind_rig`, linking every `part1+` shoe, bodysuit, strap, and hand accessory bone cleanly to its true `part0` body bone instead of falling back to root.
- **Smooth Native Render-FPS Playback (`60–120 FPS`):** Moved lock-free zero-allocation clip sampling & IK evaluation (`~10 µs/frame`) directly into `crSkeleton::PoseAndUpdateFused` (`0x04DA_5740`) driven by monotonic `sys::now_us()` instead of the ~10–15 Hz script tick — eliminating choppy animation playback while keeping live Speed, Loop, Root Motion, and Facial toggles responsive mid-dance.
- **Ped-Adaptive Hand Rest Calibration:** Neutralizes VaM T-pose hand controllers dynamically against each ped's measured bind forearm direction (`Quat::shortest_arc`) instead of a hardcoded angle.

## v0.1.0-beta.3

- **Full-Body + 30-Finger Skeleton Pose Driver (`0x04DA_5740` + `0x04DA_4DB0`):** Moved full-body & finger playback directly onto chained post-hooks of `crSkeleton::PoseAndUpdateFused` (`0x04DA_5740`) and `crSkeleton::Update` (`0x04DA_4DB0`), writing exact local rotations (`m_Local[].rot`) and idempotent root displacement while preserving 100% of live bone scales (`m_Local[].scale`, keeping Appearance Menu & VI CBBE morphs intact) and rebuilding all `part0` + `part1+` `m_Object[]` transforms (up to 2,048 bones). Eliminates idle-animation fighting and alternating-frame body flashing.
- **Strand Hair Sync (`smhGroomInstance` @ `0x04ED_DD90` + `0x051F_C540`):** Added chained `UpdateBBox` & `BuildSimDispatch` hooks so the dancing ped's strand-hair quantization AABB tracks the posed `SKEL_Head` and hair runs cleanly through Rockstar's skinned `smh_pose` path while dancing (with a clean one-shot sim reset on stop) — eliminating hair detachment & flashing.
- **Multi-Buffer 16-Slot `crFrameData*` Cache (`0x0011_B580`, facial-only):** Replaced the single-slot descriptor cache with a wait-free 16-entry table so double-buffered `crFrameData*` descriptors stay permanently cached with zero per-frame misses and zero repeated log spam; restricted `crExpressions::ProcessAll` strictly to sentinel-safe `FacialTranslation` + `GenericControl` switches so it never conflicts with body/hair `CopyJob` frames.
- **Zero Startup Overhead & Zero Idle Contention:** Hooks now install lazily only when you first press Play, every detour uses a 1-instruction read-only `PLAYING_ACTIVE` fast-path (zero `fetch_add` / cache-line contention across worker threads when idle or on non-target peds), and the phone menu no longer rebuilds rows on idle ticks.

## v0.1.0-beta.2

- **ZIP64 & Bit-3 `.var` Support:** Fixed `ZIP entry truncated` when loading VaM `.var` archives built with SharpZipLib ZIP64 (`0xFFFFFFFF` size sentinels + `0x0001` ZIP64 extra fields) and Bit-3 data descriptors (`LFH comp_size = 0`).
- **Safe `E9 rel32` / `FF 25` Hook Chaining:** Chains cleanly on top of existing `crExpressions::ProcessAll` (`0x0011_B580`) and `crSkeleton::UpdateObjects` (`0x04DA_5740`) hooks installed by Appearance Menu, Spicy Manager, Hot-CofVIe, or VISF — verifying intact prologue tails and target memory via `VirtualQuery`, with full topological child-bone propagation in the `0x04DA_5740` fallback and safe `rel32` restoration on unload.
- **Gamepad & Timer Reliability:** Fixed Xbox controller `A` (`INPUT_JUMP`) immediately triggering `Cancel on Move` on tick 1 when clicking Play (added a `600 ms` startup grace period and suppressed cancel while the menu is open), switched playback timing to monotonic `sys::now_us()`, and refreshed the live `MM:SS` timer on `Event::Back` and every `250 ms`.
- **Privacy-Safe Menu & Log Paths:** Never displays local Windows profile usernames in menu hover descriptions or logs — formats user paths generically as `<game>\mods\vam_anims\` and `%LOCALAPPDATA%\VIper\vam_anims\`.

## v0.1.0-beta.1

- Initial beta release of **VaM Animation Player** (`viper_vam_anim_player.dll`).
- Streaming `AcidBubbles.Timeline` parser supporting `.var` (ZIP) packages, raw scene `.json`, `SerializeMode=2` hex keyframes (`A/B/C/D`), and `SerializeMode=0/1` dictionary keyframes, with automatic `.vama` binary caching.
- Live ped-adaptive full-body retargeter with Unity LH Y-up to RAGE 9 RH Z-up conversion, 6-bone smooth spine, 3-bone neck + head, clavicle reach assist, Law-of-Cosines 2-bone arm/leg IK, 30-bone finger curves, and `Face` layer morph mapping.
- Pre-expression RAGE 9 `crFrame` driver (`crExpressions::ProcessAll` at `0x0011_B580`) with strict prologue verification, 32-byte diagnostic logging, lock-free 4-slot worker ring buffer, smooth `0.25 s` SLERP blend-in/out, and `crSkeleton_UpdateObjects` (`0x04DA_5740`) fallback.
- Standardized VIper Mod Menu (`m.mod_menu`) with Clip Browser, Play/Stop, Player/Nearest NPC target, Loop, Speed (`0.25x–2.0x`), Root Motion (`In-Place`/`Full`), Facial Expressions, Cancel on Move, Rescan, live Diagnostics, and Launcher HTML settings UI (`viper_vam_anim_player.ui.html`).
