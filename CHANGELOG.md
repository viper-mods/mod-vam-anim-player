# Changelog

## v0.2.1-beta.7

- **Scene-Driven `.var` VAMMoan (`VAMA v7`)**:
  - Auto-detects author-intended VAMMoan V1 (`hazmhox.vammoan.*`) vs VAMMoan V2 (`hazmhox.vammoan2*`) from `meta.json` dependencies + scene plugin storables, loads the author's exact voice persona, pitch, volume, slap/squish, blowjob, breathing & max-intensity settings, and executes all Timeline VAMMoan triggers (`Voice disabled/breathing/intensity 0..4/orgasm/perpetual orgasm/kissing/oneliner` + V2 numeric floats) at exact clip timestamps — cleanly restoring your user persona when playback stops! (Toggleable via **`Scene-Driven VAMMoan (.var)`**, default ON.)
- **VAMMoan 1 & VAMMoan 2 Persona Discovery Fixes**:
  - Fixed VAMMoan 2 subfolder persona extraction (`assets/vammoan2/<persona>/<category>/<tier>/<clip>.ogg`) so true voice personas (`Amy(F)`, `Rebecca(F)`, `Amy Ghost(FX)`, `Rebecca Android(FX)`, `Rebecca Orc(FX)`) are listed instead of category folders (`Oneliners`, `Moaning`, `Reactions`), and kept `/_sfx/` shared oral/kiss clips cleanly separated from `Squish` slaps (`spk*`).
  - Fixed VAMMoan 1 male persona classification (`Seth` + common male names) so `Auto` strictly selects a natural Female voice.
- **7-Slot Polyphonic 3-Channel Unison Audio + Cunnilingus & `spicy:audio_state` v2**:
  - Upgraded the pure-Rust `winmm.dll` mixer to 7 channels (`CH_VOICE=4`, `CH_SQUISH=5`, `CH_ORAL=6`) so Vocals, Skin Slaps/Squishes, and Wet Oral/Licking/Kissing SFX play **simultaneously in unison** instead of one at a time!
  - Parses Spicy Manager beta.82's extended `spicy:audio_state` (`oral_role`, `activity`, with stage-name fallback) so **Cunnilingus** (`oral_role=2`) drives concurrent Lucia arousal-ramped pleasure moans/orgasm + wet oral/licking SFX + soft squishes in unison!
- **Real-Time PCM RMS Lip-Sync (`VAMMoan Lip-Sync`)**:
  - Computes a smooth vocal-channel RMS envelope inside the audio mixer (`CH_VOICE` only — music never moves lips!) and drives GTA VI's native `FaceEngine` jaw & lip `FacialTranslation` channels during both VaM and VISF scenes, automatically yielding jaw & lips whenever oral wraparound is active.
- **Toggleable Live Arousal & Audio HUD (`Live Arousal & Audio HUD` / `toggle_hud`)**:
  - Compact live overlay displaying active V1/V2 engine & persona, driver mode, activity/stage, arousal %, intensity tier, thrust/depth %, active `[VOC/SLP/ORL]` channels, lip-sync %, and last fired `.var` trigger.
- **Video-Driven VaM Arm & Supine Wrist IK Fixes**:
  - Added downward-forward outward elbow bowing (preventing elbows from pinching inward across breasts when leaning forward over partner), ribcage medial-jam & shoulder-height chicken-wing elbow guards, and supine ground-resting wrist relaxation (`<= 17°` swing so supine hands lie flat instead of curled 90° upward!).

## v0.2.1-beta.6

- **Strict VAMMoan 1 & VAMMoan 2 Voice Persona Isolation + Exact Clip Taxonomy**:
  - Upgraded Unity `CAB-*` `SerializedFile` indexing with `ObjectInfo` `pathID` resolution (plus 1-to-1 per-stem fallback) and persona-aware `voice.jsondb` parsing so every voice persona across `hazmhox.vammoan.*.var` (VAMMoan 1) and `hazmhox.vammoan2*.var` (VAMMoan 2) stays strictly isolated in its own voice bank — eliminating deep/high/robot voice mixing!
  - Default `Auto` persona selection strictly prefers a single natural **Female** voice (filtering out `Male`/`m-*` and `Robot`/`Synth`/`Monster` personas unless explicitly chosen by the user), and lazy per-persona loading keeps RAM minimal while allowing live switching in-game.
  - Fixed `psl0/1/2-*` (pussy slap), `sq0-*`, and `sqp0-*` (squish) leaking into vocal `i1`/`i2`/`i3` buckets — all slap/squish SFX now route strictly to the dedicated `Squish` channel, while `mbm_*`/`mbn_*` (`Breathing`), `ol_*` (`Orgasm`), `m_0..4_*`/`m0..4-*` (`Intensity0..4`), `f-bj*` (`Blowjob`), and `k_*` (`Kissing`) all classify cleanly!
- **Separate VAMMoan 1 & VAMMoan 2 Settings Pages (In-Game Menu & Launcher UI)**:
  - Added **`VAMMoan Engine`** selector (`Auto (Prefer V2)` / `VAMMoan 1` / `VAMMoan 2` / `Off`) plus independent **`VAMMoan 1 Settings`** and **`VAMMoan 2 Settings`** subpages (and matching Launcher HTML UI cards) with dynamic **Voice Persona** picker, Master Volume, Pitch Shift (`0.75x..1.30x`), Breathing toggle & volume, Blowjob toggle, Min/Max Intensity tier clamp (`0..4`), Moan Cadence (`0.6s..3.2s`), Orgasm toggle, and Squish/Slap SFX toggle & volume!
- **Video-Driven Supine Asphalt Clearance & Seated Thigh/Wrist Polish**:
  - Raised supine pelvis floor (`2 cm -> 5.5 cm`) and enforced ground-plane floor clearance on hands & supine elbows (`>= 4.5–5.5 cm`), lifting supine Jason's back & arms cleanly above the asphalt while closing the remaining ~3.5 cm cowgirl pelvis gap.
  - Added anterior-superior pubic approach bias + distal-forearm thigh capsule clearance and smoothed physiological wrist flexion limits (`<= 53°`), preventing groin-reach forearms from diving into seated thighs and softening hip-touch wrist kinks.

## v0.2.1-beta.5

- **Pause-Menu Audio Pause & Exact A/V Sync**:
  - Watches GTA VI's `GET_GAME_TIMER` (`GamePauseWatch`, 120 ms threshold) so opening the Pause Menu, Map, or loading screen immediately silences & freezes the `winmm.dll` audio mixer (`AudioCmd::SetPaused`) and render-thread animation clock (`rage_anim::set_paused`), resuming from the exact sample & frame with 0 ms A/V desync!
- **Sequential `.var` Playlist Auto-Advance Mode**:
  - Upgraded `Repeat / Playlist` to support **`Loop Clip`**, **`Sequential (.var)`** (automatically plays clip `1 -> 2 -> ... -> N` in multi-segment `.var` scenes like `017-Her-Sex-Playlist` and `012 Cyber Striptease`, seamlessly re-arming each segment's music/triggers on the same paired partner & anchor!), and **`Play Once`**, exposed in both the in-game menu and Launcher Settings UI.
- **Supine Flat-Back Spine Guard & Height-Scale-Aware Paired Alignment**:
  - Eliminated Jason's arched-back bridge when lying flat on his back by tightening `hip -> chest` lean aim, adding an anatomical thoracolumbar backward-extension clamp (`<= 18°` while preserving full `65°` forward flexion), and relaxing supine pelvis floor clearance smoothly from `10 cm` to `2 cm`.
  - Queries live Appearance Menu per-ped height scale (`am_get_state` `eff` scale, e.g. `0.942x` on Lucia) and compensates paired vertical & horizontal travel by `1.0 / am_scale` so world-space pelvis/head contact aligns 1:1 with vanilla or scaled partners!
- **5-Zone Self-Contact Hand Retargeting to Live Body Proportions**:
  - Smoothly retargets VaM hand targets approaching the left/right breasts, left/right glutes/butt, or pelvic/genital zone onto THIS ped's live mesh-fitted skin surface anchors (`BodySurfaceProfile`) with velocity-capped `45 ms` temporal glide, eliminating proportion miss-aim and capsule snagging on curvier VaM/CBBE bodies!

## v0.2.1-beta.4

- **VAMMoan Vocal vs Shared SFX Isolation (`hazmhox.vammoan.25.var`)**:
  - Sorts vocal bundles (`voices.voicebundle`) strictly ahead of shared SFX bundles (`voices-shared.voicebundle`), and keeps slapping/spanking/smacking/wet SFX strictly in the dedicated `Squish` channel so shared SFX can NEVER flood or replace vocal moans, breathing, kissing, or climax clips!
  - Fixed unaligned Unity `CAB-*` `AudioClip.m_Name` recovery (1-byte step, exact 32-byte Unity 2018.1 scalar header) and added `AssetBundle.m_Container` full Unity asset path recovery (`assets/.../breathing|kissing|intensity0..4|orgasm/...`) so clips recover their exact category folders.
  - Upgraded `extract_voicebundle_clips_filtered` to a streaming pre-filter scanning up to 8,192 FSB5 clips per bundle (removing the 384-clip cap that previously cut off `voices.voicebundle` mid-pack, with zero wasted RAM for full buckets!).
  - Replaced line-based `voice.jsondb` parser with a full token/brace-aware JSON parser supporting minified 1-line JSON, `voices.json`, `intensity`, `minArousal`, and keyed category arrays; added per-bucket sample clip logging and nearest-neighbor vocal fallback (never falling back to slaps!).
- **VAMMoan 2 (`hazmhox.vammoan2teaser.7.var`) & Generic Voice Pack Support**:
  - Added magic-byte `.var` audio/bundle scanner detecting `UnityFS\0`, standalone `FSB5`, `OggS`, `RIFF..WAVE`, and `ID3` across `.audiobundle`, `.vmaudio`, `.unity3d`, `.bundle`, `.fsb`, `.bank`, and arbitrary extensions, plus diagnostic extension/sample logging whenever a scanned voice `.var` yields 0 clips.
- **VISF / Foreplay Cadence Polish**:
  - Tightened `mode=1` (Foreplay / Kissing) arousal cadence across `Kissing -> Breathing -> Intensity0 -> Intensity1` so low-to-mid arousal scenes play lively kisses, breaths, and soft moans smoothly.

## v0.2.1-beta.3

- **Native `.voicebundle` (UnityFS + LZ4/LZMA + FMOD `FSB5` Vorbis/PCM/MPEG) Extractor for `hazmhox.vammoan.*.var` (`unity_voice.rs`, `vam_audio.rs`, `vam_parser.rs`, `fs_scan.rs`):**
  - Unpacks Unity `UnityFS` v6/v7 `.voicebundle` / `.assetbundle` archives directly inside dropped `*vammoan*.var` packages (up to `384 MB`) or loose folders using pure-Rust `#![no_std]` LZ4 + `lzma-rust2` LZMA1 decompression, `CAB-*` `AudioClip` name indexing, and `voice.jsondb` category hints.
  - Reconstructs FMOD `FSB5` Vorbis (`format = 15`) streams into standard `.ogg` using the 161-entry FMOD Vorbis setup-header lookup table (and wraps `FSB5` PCM -> `.wav`, MPEG -> `.mp3`), feeding directly into our zero-import `rustb-vorbis` 6-channel mixer — fixing `0 voice clips` in both VaM scenes (`012 Cyber Striptease`) and VISF/BBC/Hot-CofVIe intimacy scenes (`spicy:audio_state`)!
- **Fixed Late Segment 3 Backward Shoulder Fold / Stuck Arm (`ik_solver.rs`):**
  - Replaced the hardcoded backward `-0.78 Y` elbow reference with a dynamic forward-aware anatomical elbow reference (`[side * 0.68, +0.18, -0.72]` when reaching forward in front of the chest/mouth) and widened explicit VaM `rElbowControl`/`lElbowControl` trust so late Segment 3 oral/handjob elbows (`t = 170..220 s`) are no longer discarded and forced behind the scapula.
  - Added a Shoulder-Socket Posterior-Fold Guard (`dot(uarm_dir, chest_fwd) >= -0.25` when hand is forward of chest) and reordered Partner vs Self hand clearance so Partner push-out runs FIRST (with lateral-upward bias & `24 cm` shoulder-collapse floor) and Self body clearance runs LAST (preventing partner capsules from shoving a hand back into the actor's own breast/shoulder).

## v0.2.1-beta.2

- **VISF / BBC / Hot-CofVIe → VAMMoan Live Audio Bridge (`spicy:audio_state`):**
  - Subscribes to Spicy Manager's `"spicy:audio_state"` VIper Bus stream (`active`, `source`, `mode`, `oral`, `arousal`, `thrust`, `depth`, `climax`, `stage`) to drive our zero-import pure-Rust VAMMoan mixer automatically during VISF, BBC, and Hot-CofVIe intimacy scenes whenever no VaM animation is playing.
  - Smoothly ramps vaginal/anal voices across **`Intensity0` → `Intensity4`** by live arousal + thrust cadence, fires **`Orgasm`** on climax peaks and rhythmic **`Squish`** on deep strokes (`depth > 0.35 && thrust > 0.25`), plays **`Blowjob`** + deep-stroke **`Squish`** + brief **`Breathing`** during oral scenes, and maps foreplay across **`Kissing` / `Breathing` / `Intensity0`**.
  - Includes a `2.5 s` stale-heartbeat auto-stop watchdog (audio can never stick!), instant yield whenever a VaM animation starts playing, and a live **`VAMMoan for VISF / Intimacy`** toggle in the in-game menu & launcher HTML UI (`default_visf_vammoan = true`).

## v0.2.1-beta.1

- **Stronger Self + Paired Partner Skin-Boundary Colliders & Riding Thigh Clearance (`ik_solver.rs`, `rage_anim.rs`, `lib.rs`, `.ui.html`):**
  - Fixed live mesh `belly_r` fitting floor (`0.105–0.165 m` incorporating lateral waist width) and upgraded self-clearance to **4-point full-arm projection** (Elbow + Mid-Forearm + Wrist + Palm/Fingertip sphere) with a smooth `tau = 35 ms` temporal glide filter so hands slide smoothly over breasts, belly, and glutes without snagging.
  - Added lock-free **Cross-Actor Paired Body Colliders** (`PartnerBodyColliders`, toggleable via **Partner Body Clearance**): both actors publish their live posed 10-capsule bodies (`mr_get_body_surface` when VaM/CBBE body pack is active, or live skeleton-scaled anatomy for vanilla peds) into the sibling actor's skeleton space — keeping BOTH actors' hands/palms/forearms/elbows outside each other's bodies AND gently abducting straddling/riding female knees & thighs outward around partner's hips & thighs!
  - Eliminated Segment 1 cowgirl `mode=3 <-> mode=2` forward-lean contact-mode flicker via stricter `prev_mode == 3` hysteresis (`d_head < 0.36 && d_head + 0.14 < d_hip`).
- **Built-In VaM Scene Audio (Music, Drums, SFX) & VAMMoan v1/v2 Engine (`vam_audio.rs`, `vam_parser.rs`, `fs_scan.rs`, `lib.rs`, `.ui.html`):**
  - Parses `CoreControl -> URLAudioClipManager`, `plugin#*_VAMMoan*` storables, and per-clip `VamTimeline` `Triggers[]` (`AudioSource` `PlayNow`/`PlayNowLoop`/`Stop` + `VAMMoan` intensity/breathing/blowjob/kissing/orgasm/squish states) into `.vama` v6 caches (`VAMA_VERSION = 6`).
  - Streams & decodes **`.ogg` (Ogg Vorbis via pure-Rust `#![no_std]` `rustb-vorbis`)**, **`.mp3` (`nanomp3-core`)**, and **`.wav`** directly from `.var` ZIP packages (`SELF:/...` or sibling dependency `.var`s), loose `Custom/Sounds/` folders, and `mods\vam_anims\voices\` / `vammoan\` on a dedicated zero-import PEB-resolved `winmm.dll` `waveOut` 6-channel 44.1 kHz stereo mixer (`imports=0`, `tls=False`).
  - Added live **Scene Audio (Music)**, **Music Volume**, **VAMMoan Voices**, and **Voice Volume** controls in the in-game menu & launcher HTML UI (synced to play/stop/loop/speed).

## v0.2.0

Major stable release adding **Paired 2-Person Virt-A-Mate Scene Playback**, **Live Mesh-Fitted Body-Surface Hand Clearance**, **Zero-Spasm Pre-Expression RAGE 9 Injection**, and **Spicy Manager VIper Bus Integration**:

- **Paired 2-Person VaM Scene Playback (`vam_parser.rs`, `rage_anim.rs`, `lib.rs`, `.ui.html`):**
  - Multi-`Person` `.var`/`.json` parser (`VAMA_VERSION = 5`) supporting Partner B's own `VamTimeline`, cross-atom Timeline curves, and static scene poses, with exact 2-level `AtomRoot * TimelineControlLocal * Body` world composition across all multi-segment scenes (`012 Cyber Striptease` Segments 1–3 aligned to `< 1.5 cm`).
  - Synchronized 2-slot render-FPS (`60–120 FPS`) pipeline with Partner Finder (`Auto (Companion / Follower / Nearest)` / `Nearest NPC`), live **Swap Roles (`A <-> B`)**, live **Partner Spacing (`-0.20 m .. +0.20 m`)**, live **Partner Height (`-0.16 m .. +0.16 m`)**, continuous 5 cm paired anchor re-pinning, and `INPUT_PHONE` suppression during active playback.
  - Automatic standing high-heel lift compensation (`compute_clip_heel_lift_m`), seated flat-foot rest pitch detection, and unified 1:1 paired vertical scaling (`compute_paired_scale_z`).
- **Zero-Spasm Pre-Expression `crFrame` Cache & Mid-Animation Wardrobe Safety (`rage_anim.rs`, `lib.rs`):**
  - Keyed `MultiDescCache` (`2 × 128` banks) by immutable `(entries_ptr, dof_count)` with a wait-free inline `O(log N)` `crFrame::FindDof` fallback (`0.00%` skipped expression frames across wrapper-pool rotations), complete full-body `SKEL_ROOT` + `inter_bones` pre-expression writes (fixing clothed partner `phClothSim` explosion), and `SKEL_Pelvis` `BoneTranslation` idle-drift neutralization.
  - Safe mid-animation wardrobe/outfit stripping & body-pack swaps via live `SkelFingerprint` guards plus `am:wardrobe_changed` / `mr:body_pack_changed` debounced pause & atomic `150 ms` fade-in rebinding.
- **Live `Model Replacement` Mesh-Fitted 10-Capsule Hand, Palm & Forearm Clearance (`ik_solver.rs`, `rage_anim.rs`, `lib.rs`, `.ui.html`):**
  - Queries `viper-model-replacement::mr_get_body_surface(ped_addr)` once on Play/rebind to fit exact live breast, belly/abdomen, glute/butt, ribcage, pelvis/hip, and thigh surface colliders from the ped's active VaM/CBBE body mesh, with zero-trap per-capsule outward normals and a live **Hand Clearance Margin (`+0.0 cm .. +5.0 cm`)** control (`0` snaps `>40°` across all 40,536 real mocap frames).
- **Direct `viper_spicy_manager` VIper Bus Bridge (`vam:scene_state`) & Oral Face Yield (`lib.rs`, `ik_solver.rs`, `rage_anim.rs`):**
  - Dynamically classifies live paired geometry (`~4 Hz` with hysteresis) between Foreplay (`mode=1`), Vaginal (`mode=3`), and Oral (`mode=2, oral=1`), automatically yielding VaM jaw/lip `FaceEngine` DOFs to Spicy Manager's wide-open oral wraparound while keeping eyelids/brows/cheeks active.

## v0.2.0-beta.8

- **Automatic Standing High-Heel Lift Compensation (`ik_solver.rs`, `lib.rs`):**
  - Detects excess standing heel height baked into a VaM clip at `t=0` (`compute_clip_heel_lift_m`: e.g. `012 Cyber Striptease` Segment 1 `hip - minFoot = 1.016 m` in 4.1 cm platform boots vs barefoot `0.973..0.976 m` in Segment 2/3) and cleanly removes it so barefoot GTA VI peds sit **-4.1 cm lower** during Segment 1 cowgirl/grinding while preserving Segment 3's exact oral alignment (`-0.1 cm`) and seated partner height (`0.0 cm`).
  - Widened live paired contact-mode hysteresis (`Oral enter=0.45m/exit=0.62m`, `Vaginal enter=0.43m/exit=0.58m`) with heel-compensated female heights so cowgirl bounces and oral head-bobbing stay rock-solid locked in `mode=3`/`mode=2` with zero flicker.
- **True Body-Proportion-Aware 10-Capsule Hand, Palm & Forearm Clearance — Live `Model Replacement` Mesh-Fitted (`ik_solver.rs`, `rage_anim.rs`, `lib.rs`, `.ui.html`):**
  - Queries `viper-model-replacement::mr_get_body_surface(ped_addr)` ONCE on Play / wardrobe rebind (seqlock-validated, zero hot-path overhead!) to fit exact live **breast, belly/abdomen, glute/butt, ribcage, pelvis/hip, and thigh** surface radii & centers directly from the ped's real VaM/CBBE body mesh!
  - Upgraded from 7 to **10 posed capsules** (adding **Belly/Abdomen** and **Left/Right Glutes/Butt**!) with **zero-trap per-capsule outward normals** (anterior+outward on breasts/belly, **posterior+outward on glutes** so hands on the butt NEVER get pulled forward into the pelvis!) and 4-pass Gauss-Seidel projection across wrist targets, mid-forearms, and palm centers (`0` elbow snaps `>40°` across all 40,536 real mocap frames!).
  - Added live **`Hand Clearance Margin`** (`+0.0 cm .. +5.0 cm`, default `+1.5 cm`) in the in-game menu and launcher HTML UI.

## v0.2.0-beta.7

- **Dynamic Live Paired Contact-Mode Detection & Oral Face Yield (`lib.rs`, `ik_solver.rs`, `rage_anim.rs`):**
  - Continuously classifies live paired geometry (`~4 Hz` with hysteresis) from both actors' shared scene-world `hipControl` and `headControl` coordinates so multi-phase scenes like `012 Cyber Striptease` automatically transition `vam:scene_state` between Foreplay (`mode=1`), **Vaginal (`mode=3`)** during lap/cowgirl contact, and **Oral (`mode=2, oral=1 [FemaleToMale]`)** during kneeling oral — immediately unlocking Spicy Manager's `30 cm` wide-open `FaceEngine` oral wraparound + `35°` Penis Magnet without needing filename keywords or manual nudges!
  - Automatically yields VaM's jaw & lip `FaceEngine` channels (`DOF_JAW_VEC2`, funnel/pucker/lip parting) to Spicy Manager during active live Oral while keeping VaM eyelids, squints, brows, and cheeks animated.
- **Segment 3 Positional Spine & Neck Aim (`ik_solver.rs`):** Strengthened `hip -> chest` positional torso lean (`0.65`, clamped `<= 31.5°`) and added positional `chest -> headControl` neck aim (`SKEL_Neck0..2`, clamped `<= 27.5°`) so kneeling/leaning/oral poses land `SKEL_Head` cleanly on VaM's true 3D `headControl` target instead of floating upright along GTA VI's taller bind spine.
- **Body-Proportion-Aware Hand & Forearm Surface Clearance (`ik_solver.rs`, `lib.rs`, `.ui.html`):**
  - Solves legs before arms to construct a live 7-capsule posed body collider set (ribcage, L/R breasts, pelvis/hips, head, L/R thighs, scaled automatically by live `crSkeletonData` shoulder proportions).
  - Applies a `C¹`-smooth quadratic soft-barrier push-out to both wrist targets and mid-forearm chords (eliminating wrist/forearm penetration through curvier VaM/CBBE breasts & torso while keeping 0 limb snaps `>40°` across all 40,536 frames!). Toggleable live via **Body Hand Clearance** in the in-game menu & launcher UI (default `On`).
- **Eliminated 372 KB Transient `crFrameData` Log Spam (`rage_anim.rs`):** Caps `cached crFrameData` log lines to 8 per session and silently skips transient RAGE 9 frame-arena buffers recycled during the 16 ms script-tick window (already handled live with zero spasms by the inline `O(log N)` worker fallback).

## v0.2.0-beta.6

- **Eliminated 100% of Joint Spasms (`rage_anim.rs`):**
  - Root cause: RAGE 9 recycles its `0x1C8`-stride `crFrameData` wrapper pool slots (`desc_ptr`) across different immutable `m_Dofs` tables (`entries_ptr`) every `135–530 ms`; keying `MultiDescCache` by `desc_ptr` caused 2–5 misses/sec + ping-pong retirements, skipping `crExpressions::ProcessAll` for 1–3 frames while Rockstar evaluated `RB_*`/`BM_*`/`MH_*` helper bones on the raw idle pose!
  - Keyed `MultiDescCache` directly by immutable **`(entries_ptr, dof_count)`** (0 misses across wrapper-pool rotations, zero ping-pong retirements, and still 100% crash-safe after mid-animation wardrobe swaps!).
  - Added a wait-free, zero-allocation **inline `O(log N)` `crFrame::FindDof` binary-search fallback** on cache miss (matching `ValidatedDesc` bit-for-bit!) so even frame 0 of Play and frame 0 after a mid-animation wardrobe swap NEVER skip writing body & facial DOFs (0.00% skipped frames!).
- **Neutralized `SKEL_Pelvis` `BoneTranslation` Idle Drift (`rage_anim.rs`):** Caches each ped's live `SKEL_Pelvis` bind local translation and blends `SKEL_Pelvis.translation` cleanly to bind in both pre-expression `crFrame` (full-body frames) and pre-FK `frame_data` (`PoseAndUpdateFused`), removing GTA VI's underlying idle weight-shift (`±3–10 cm` XY) and slouch (`±3–6 cm` Z) from both actors.
- **Phone Suppression & Continuous Paired Anchor Re-Pin (`lib.rs`):**
  - Suppresses `INPUT_PHONE`, `INPUT_PHONE_UP`, and `INPUT_CELLPHONE_UP` (`disableRelatedActions = false`, keeping `INPUT_PHONE_CANCEL` enabled so an already-open phone can always close cleanly!) on every `16 ms` tick during active Player playback so pressing `Up` arrow (e.g. `spicy_manager`'s `align_up`) never triggers GTA VI's phone!
  - Continuously monitors both paired peds every `16 ms` during `PlayPhase::Active` and immediately re-pins (`teleport + set_heading + lock_ped`) any ped displaced `> 5 cm` by a script task or physics bump.

## v0.2.0-beta.5

- **Fixed 400–900 ms `DESC_CACHE` Wipe Loop & Joint Spasms (`rage_anim.rs`):** Removed worker-thread `DESC_CACHE.clear_rotate()` from `crExpressions::ProcessAll` (`0x0011_B580`) and upgraded `MultiDescCache` to lock-free per-entry `valid: AtomicBool` + exact `(desc_ptr, entries_ptr, dof_count)` lookup with compacting 2-bank rotation (`PENDING_DESC_CAP = 16`). When RAGE 9's motion-tree pool refreshes ONE `crFrameData`'s `entries_ptr`, ONLY that single slot updates silently in isolation — all sibling descriptors for Lucia & Jason stay 100% hot with ZERO wipes, ZERO `RB_*`/`BM_*`/`MH_*` joint spasms, and ZERO 345 KB log spam!
- **Fixed Seated Partner Floor-Clipping & Vertical Compression (`ik_solver.rs`, `lib.rs`, `.ui.html`):**
  - Auto-detects per-clip foot rest pitch (`clip_foot_rest_quat`) from frame 0 so flat/seated VaM foot controllers (`TheDUDE` with `rot_x = 1°..18°`) are NO LONGER pitched `72°` straight down into the pavement by DAZ G2F's high-heel rest offset!
  - Updated `compute_paired_scale_z` to anchor to `max(rig_a.span, rig_b.span) / 0.96` (`1.000x` exact 1:1 VaM meters for Lucia `0.89 m` + Jason `0.96 m`, instead of `0.918x` which compressed Jason by `-4.3 cm`!) and removed the `-0.018 m` downward entity-origin sink on Jason (`0.00 m` ground-aligned sole plane -> raising Jason `+6.1 cm` out of the floor!).
  - Added live **`Partner Height`** menu & launcher UI fine-tune (`-0.16 m .. +0.16 m` in `2 cm` steps, updates live mid-playback alongside `Partner Spacing`).

## v0.2.0-beta.4

- **Fixed Exact 2-Level VaM `AtomRoot * TimelineControlLocal * Body` Alignment (`vam_parser.rs`, `VAMA_VERSION = 5`):** Parses each `Person` atom's top-level Unity root `position` + `rotation` (`atom["position"]`, `atom["rotation"]`) and composes `VamTimeline`'s `Controller = "control"` track in local AtomRoot space before composing body controllers — fixing the `12.164°` yaw rotation & `20–30 cm` lateral offset in `012 Cyber Striptease` across ALL 3 segments (`Seg 1: rel=(-0.180,-1.731)m yaw=-7.0°`, `Seg 2: rel=(-0.027,+0.891)m yaw=+155.6°`, `Seg 3: rel=(+0.345,+0.892)m yaw=+137.6°`, `< 1.5 cm` hand-to-partner accuracy!).
- **Fixed Paired 2-Person Vertical Alignment (`ik_solver.rs`, `vam_parser.rs`, `lib.rs`):** Shares one common VaM scene floor (`min(clip_a.min_foot_z, clip_b.min_foot_z)`), uses a unified paired vertical scale (`compute_paired_scale_z`, mean of both rigs' natural vertical scales), disables asymmetric per-actor `ground_pin_dz` during Paired playback (keeping full `ground_pin_dz` in Solo mode), and aligns Partner B's teleport Z by `rig_a.ankle_z - rig_b.ankle_z` so Lucia & Jason share the exact same world ankle floor plane with `< 1.5 cm` vertical error (down from `107–154 mm`!).
- **Fixed Mid-Animation Wardrobe / Outfit Stripping Crash (`rage_anim.rs`, `lib.rs`):**
  - Added `~2 ns` live `SkelFingerprint (sd0, part0, total, active)` guards to all 4 skeleton/expression/groom detours so in-place `crSkeleton` shrinks (`812 -> 660`) immediately skip writes and trigger clean rebinding.
  - Added live `(entries_ptr, dof_count)` fingerprint validation on `ValidatedDesc` in `crExpressions::ProcessAll` with lock-free bank rotation to catch allocator-recycled `crFrameData*` pointers.
  - Hardened `smhGroomInstance::UpdateBBox` against stale/freed `target_skel` pointers (never dereferences `target_skel` on indirect matches and always passes live `skel` to `RVA_SMH_COMPUTE_BBOX`).
  - Subscribed to `am:wardrobe_changed` and `mr:body_pack_changed` on the VIper Bus: immediately pauses the affected ped's slot, clears `ACTIVE_GROOMS` & rotates `DESC_CACHE`, debounces `250 ms` while AM/MR rebuild drawables/body packs, and atomically rebinds via pure `try_read_ped_bind_rig` + `rebind_slot_atomic` with a smooth `150 ms` fade-in!

## v0.2.0-beta.3

- **Fixed Clothed Partner `phClothSim` Explosion (`rage_anim.rs`):** On full-body `crFrameData` passes (`body_dofs >= 20`, strictly excluding ~300-DOF facial-only sub-frames), `crExpressions::ProcessAll` (`0x0011_B580`) now writes the complete body pose — `SKEL_ROOT` rotation (`root_obj_q.conj()`), smoothly blended `SKEL_ROOT` translation (`root_bind_local_trans + root_delta`), intermediate non-canonical bones (`SKEL_Spine_Root`, etc.), and `SKEL_Pelvis..Finger42` — BEFORE `CopyJob` (`0x048A_DB00`) copies the frame to cloth simulation and body colliders, keeping clothed shirts/shorts synced to seated/dancing peds.
- **Fixed `DESC_CACHE` `#16/16` Overflow -> Shoulder/Elbow/Hip Corrective Morph Distortion (`rage_anim.rs`):** Upgraded `MultiDescCache` from 16 fixed slots to a wait-free **2-bank `128`-slot rotating cache** (never permanently full across paired peds & outfit swaps!) and replaced the single `SEEN_DESC_PTR` slot with an **8-slot lock-free pending queue** drained completely every 16 ms tick — keeping Rockstar's `RB_*`/`BM_*`/`MH_*`/`SEC_*` corrective expressions active on every frame for both peds.
- **Fixed Multi-Segment VaM Alignment via Per-Clip `VamCtrl::Control` Composition (`vam_parser.rs`, `VAMA_VERSION = 4`):** Composes every body controller with each clip's dynamic `(control_pos(t), control_rot(t))` into shared scene-world space so multi-segment VaM scenes (`012 Cyber Striptease` Segments 1, 2, AND 3!) align accurately to Partner B instead of using only Segment 1's static atom origin.
- **Direct `viper_spicy_manager` VIper Bus Bridge (`vam:scene_state`, `lib.rs` & `.ui.html`):** Emits 7-argument `"vam:scene_state"` events on Play, Clip/Role/Partner/Erection changes, Stop, and Unload (always placing the male ped in `actor0_ped` via `LEAD_MAN` / actor heuristics, classifying contact mode & oral role, and exposing a live **Partner Erection** toggle).

## v0.2.0-beta.2

- **Fixed Instant OOB Panic in `smhGroom::UpdateBBox` (`rage_anim.rs:2756`):** `mod runtime`'s relay-page constant (`const MAX_SLOTS: usize = 64`) silently shadowed the outer `MAX_SLOTS = 2` paired actor-slot constant, causing `groom_update_bbox_detour` to iterate `0..64` over the 2-element `SLOTS` array on the first non-matching background NPC ped! Renamed both constants unambiguously (`MAX_ACTOR_SLOTS = 2`, `MAX_RELAY_SLOTS = 64`), extracted a tested `match_groom_slot` helper iterating `SLOTS.iter().enumerate()`, and replaced all raw `SLOTS[slot_idx]` accesses with bounds-safe `SLOTS.get(slot_idx)` plus masked ring indices (`& 3` / `& 1`).

## v0.2.0-beta.1

Paired / 2-Person Virt-A-Mate scene playback beta:

- **Multi-`Person` VaM Scene Parser + `.vama` v3 Cache (`vam_parser.rs`):** Extracts both primary (`Actor A`) and secondary (`Partner B`) `Person` atoms from `.var`/`.json` scenes across all three VaM partner patterns: Partner B's own `VamTimeline` clips, cross-atom Timeline curves authored on Actor A targeting Partner B (e.g. `TheDUDE`'s knees in `012 Cyber Striptease`), and static initial scene poses stored in `Person` storables (compact 1-frame partner clip when static). Preserves exact shared scene-world `control` offset `(rel_pos_r, rel_yaw_rad)` and upgrades `.vama` cache version to `v3` automatically.
- **Synchronized 2-Slot Render-FPS Pipeline (`rage_anim.rs`):** Expands pre-expression `crExpressions::ProcessAll` (`0x0011_B580`), pre-FK `crSkeleton::PoseAndUpdateFused` (`0x04DA_5740`), `crSkeleton::Update` (`0x04DA_4DB0`), and `smhGroomInstance` strand-hair sync (`0x04ED_DD90`, `0x051F_C540`) to 2 independent actor slots locked to a single microsecond master clock — giving both peds native `RB_*`/`BM_*`/`MH_*`/`SEC_*` corrective morphs, FaceEngine expressions, `spicy_manager` genital compatibility, and head-locked strand hair simultaneously.
- **Shared World Anchor, Partner Finder, Swap Roles & Live Spacing (`lib.rs`, `.ui.html`):**
  - `Playback Mode`: `Solo` (100% identical to `v0.1.0`) or `Paired (2-Person)`.
  - `Partner Finder`: `Auto (Companion / Follower / Nearest)` prioritizing active Story Companions (Jason/Lucia) then closest alive on-foot NPC/follower within `20 m`, or `Nearest NPC`.
  - `Swap Roles (A <-> B)` with bit-exact relative scene geometry invariance, plus `Partner Spacing` (`-0.20 m .. +0.20 m`) that nudges partner alignment live mid-playback.
  - Uses verified GTA VI `1.0.2.1` `FREEZE_ENTITY_POSITION` & `SET_ENTITY_COLLISION` natives during paired playback and unconditionally unfreezes + restores collision on stop, cancel, death, vehicle entry, or unload.

## v0.1.0

First stable release of **VaM Animation Player** for GTA VI (VIper):

- **Direct Virt-A-Mate `.var` (ZIP/ZIP64) & `.json` Loader + `.vama` v2 Cache:** Streaming zero-DOM parser for `AcidBubbles.Timeline` (`VamTimeline.AtomPlugin`) supporting `SerializeMode=2` hex (`A/B/C/D`) and `SerializeMode=0/1` dict keyframes, cross-atom filtering, and automatic compact binary `.vama` caching (`20–25x` smaller, `< 5 ms` reload).
- **Native Pre-Expression & Pre-FK RAGE 9 Pipeline (`0x0011_B580`, `0x04DA_5740`, `0x04DA_4DB0`):** Chained `E9`/`FF 25` hooks with lazy installation and zero-write idle fast-path. Injects real-parent-compensated `SKEL_*` rotations + `FacialTranslation` before `crExpressions::ProcessAll` (so Rockstar natively drives every `RB_*`/`BM_*`/`MH_*`/`SEC_*` corrective helper bone & FaceEngine) and writes `frame_data` before `PoseAndUpdateFused` so `Appearance Menu`, `VI CBBE`, and `spicy_manager`'s 18-bone `soft_genital_rig` run natively on top of the dancing skeleton.
- **Strand Hair Sync (`smhGroomInstance` @ `0x04ED_DD90`, `0x051F_C540`):** Keeps strand-hair quantization bounds locked to the dancing ped's `SKEL_Head` with a clean one-shot sim reset on stop.
- **Zero-Snap Full-Body + 30-Finger Orthonormal Hinge-Plane IK (`60–120 FPS`):** Socket-anchored 2-bone IK with pure 1-DOF elbow/knee hinges, C1 soft pole hemisphere guards + body-local Riemannian parallel-transport temporal smoothing (`0` snaps `>40°` across all 40,536 frames of both CuddleMocap scenes), exact ground-plane foot pinning (`0.00 mm` planted floor error), DAZ G2F A-pose wrist calibration, and GTA VI 4-bone palm-inward finger curl (`Finger00..02`, `Finger11..13`..`Finger41..43`).
- **In-Game Menu & Launcher UI:** Clip browser, Play/Stop, Target (`Player` / `Nearest NPC`), Loop, Speed (`0.25x–2.0x`), Root Motion (`In-Place` / `Full`), Facial Expressions toggle, Cancel on Move, Rescan, privacy-safe `%LOCALAPPDATA%` path display, and live diagnostics.

## v0.1.0-beta.7

- **Zero-Snap Orthonormal Hinge-Plane Limb Solver (`ik_solver.rs`):** Replaces `shortest_arc` + post-hoc `swing_twist.clamp_angle` (which caused `100°–179°` single-frame twist cliffs whenever axial twist crossed `±180°`) with exact orthonormal hinge-plane alignment (`align_hinge_segment` via `Quat::from_basis_to_basis`) — keeping `SKEL_L/R_Forearm` and `SKEL_L/R_Calf` as pure 1-DOF anatomical hinges while Rockstar's native `RB_L/R_ForeArmRoll` expressions distribute wrist pronation/supination.
- **C1 Soft Pole Projection + Body-Local Riemannian Parallel-Transport Temporal Filter (`LimbIkTemporalState`):** Eliminates `20–46 cm` elbow & knee teleports caused by discontinuous pole clamping behind `-ref_u` and collinear reference dropouts. Stores previous `(dir, pole)` in chest-local / pelvis-local space (zero lag on fast whole-body spins!), parallel-transports via `shortest_arc(prev_dir, dir)`, and applies smooth angular-velocity damping while keeping hand/foot end-effectors exact and knees strictly anterior.
- **Geodesic Shoulder-Capsule Singularity Guard:** Prevents `43–60°` arm-plane flips when a hand caresses within `14 cm` of the shoulder pivot (`0` snaps `>40°` across all 40,536 frames of all 6 CuddleMocap clips, down from `2,097`!).

## v0.1.0-beta.6

- **Anatomical Knee & Elbow Pole Hemisphere Guards (Zero Backward Knees / Zero 180° Snaps):** Anchors leg IK targets & knee poles to real hip sockets (`l/rThighControl` -> `SKEL_L/R_Thigh` instead of waist-center `hipControl`, which shifted 10 cm forward during squats/bends and pulled knees behind the hip-foot line!), clamps knee poles strictly into the anterior foot-toes/hip-forward hemisphere (`dot >= 0.35`), and clamps elbow poles strictly into the posterior-outward hemisphere (`dot >= 0.10`) so limbs never hyperextend backward or snap 180° when straightening.
- **Exact Ground-Plane Foot Pinning (Zero Floating):** Measures the actual solved lowest ankle Z after 2-bone leg IK and pins `root_delta.z` to `rig.ankle_z` (`< 0.1 mm` error on grounded frames, smooth ramp across `5..14 cm` for genuine jumps), eliminating vertical floating caused by soft-reach leg saturation.
- **True GTA VI 4-Bone Finger Mapping (`Finger11..13` .. `Finger41..43`) & Live Geometric Palm-Inward Curl:** Fixes Index/Middle/Ring/Pinky hashes so the 8 rigid palm metacarpals (`SKEL_{L,R}_Finger{10,20,30,40}`) stay rigid in the palm (via `inter_bones`, `MAX_INTER_BONES = 16`) instead of folding the palm in half, and derives each hand's exact `(hand_f0, hand_palm_n0)` basis directly from the ped's live `crSkeletonData` bind pose so positive VaM finger bends always curl strictly inward toward the palm on both hands.
- **DAZ G2F A-Pose Wrist Calibration (No 90° Backward Wrist Bend):** Replaces the T-pose wrist rest offset with DAZ G2F's measured A-pose basis aligned via exact orthonormal `Quat::from_basis_to_basis` to GTA VI's live bind hand frame, plus swing-twist anatomical wrist clamping (`±63°` bend, `±77°` twist).
- **`.vama` Cache Format `v2` & Cross-Atom `FloatParams` Filter:** Bumps `VAMA_VERSION` to `2` for automatic cache refresh and filters foreign `"Atom"` entries on `FloatParams` as well as `Controllers`.

## v0.1.0-beta.5

- **Native Rockstar Corrective Helper Bones (`RB_*`, `BM_*`, `MH_*`, `SEC_*`) via Pre-Expression `crFrame` Injection (`0x0011_B580`):** `crExpressions::ProcessAll` now writes all 57 real-parent-compensated `SKEL_*` `BoneRotation`s into `crFrame` BEFORE Rockstar evaluates expressions (never touching `SKEL_ROOT` translation so hair `CopyJob` stays clean). Rockstar's own expression engine now natively drives `RB_L/R_ArmRoll`, `RB_L/R_Wrist01`, `BM_L/R_Bicep`, `MH_L/R_Elbow`, `BM_L/R_Butt`, `MH_L/R_Butt`, `BM_L/R_Thigh*`, `MH_L/R_Knee`, and `SEC_L/R_*_Breast` for the exact dancing pose!
- **Pre-`POSE_ORIG` `frame_data` Pose Injection (`0x04DA_5740`) — Full `spicy_manager` (`soft_genital_rig`) & `Appearance Menu` Compatibility:** Moved `SKEL_*` pose injection to BEFORE `POSE_ORIG(skel, frame_data, map)` via `ChannelRecord` (`map[bone_idx]`, guarding `0x8000` stand-ins and `0xFFFF_FFFF` sentinels). Rockstar's SIMD `PoseAndUpdateFused`, `Appearance Menu` / `vi_body` scales & jiggle, AND `spicy_manager`'s 18 GPU-skinned genital bones (`soft_genital_rig`) now all execute natively ON TOP OF the dancing pelvis & thighs — eliminating stretched genitals completely!
- **Surgical Subtree-Only Post-Fallback:** If any channel (e.g. fingers on an idle clip) is absent/read-only in `frame_data`, only that bone's strict descendants are posed post-FK — never overwriting unrelated spare genital bones or Rockstar helper bones.
- **Real-Parent Bind Compensation & Anatomical Swing-Twist Clamping (`ik_solver.rs`):** Compensates intermediate bones like `SKEL_Spine_Root` to `0.00 deg` rest error and clamps upper-arm (`±60°`), forearm (`±66°`), and hip (`±50°`) axial twist via swing-twist decomposition to prevent candy-wrapper arm and thigh/glute pinching.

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
