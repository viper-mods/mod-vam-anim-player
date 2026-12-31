# VaM Animation Player (`viper_vam_anim_player`)

Play **Virt-A-Mate (VaM)** `AcidBubbles.Timeline` animations (`.var` packages or extracted scene `.json` files) directly on GTA VI peds — both **vanilla GTA VI peds** (Lucia, Jason, NPCs) and **VaM body-packed peds** — with zero `.ycd`/`.zcd` conversion or game restarts.

## Features

- **Drop-In `.var` & `.json` Support:** Drop any VaM `.var` or scene `.json` into `<game>\mods\vam_anims\` (or `%LOCALAPPDATA%\VIper\vam_anims\`) and press **Rescan** in-game.
- **Automatic `.vama` Binary Cache:** Large 100+ MB VaM scene JSONs are stream-parsed once and cached to a compact sibling `.vama` (~2 MB per 4-minute clip, validated by source size + mtime) for `<5 ms` reloads.
- **Native RAGE 9 Pre-Expression `crFrame` Injection:** Hooks `crExpressions::ProcessAll` (`0x0011_B580`) with strict prologue verification and automatic fallback so RAGE 9 computes native `BM_*`, `MH_*`, `RB_*`, and `SEC_*` biomechanical muscle, wrist-roll, and breast/cloth deformations on both vanilla and VaM-body-packed peds.
- **Live Ped-Adaptive Analytical 2-Bone IK:** Automatically fits 11-controller and 15-controller VaM Timeline clips to each ped's live `crSkeletonData` limb lengths (6-bone smooth spine, 3-bone neck + head, clavicle reach assist, Law-of-Cosines arm & leg IK with elbow/knee pole vectors, floor clamping).
- **Fingers & Facial Expressions:** Retargets all 50 `Left/RightHandFingerControl` parameters onto GTA VI's 30 `SKEL_{L,R}_Finger*` bones and maps VaM `Face` layer morphs to native FaceEngine `FacialTranslation` channels.
- **Smooth Controls:** `0.25 s` SLERP blend-in/blend-out, configurable speed (`0.25x–2.0x`), Loop, In-Place vs. Full Root Motion, Player or Nearest NPC target, and optional auto-cancel on movement/combat/vehicle/ragdoll.

## Installation

1. Install **VaM Animation Player** from the VIper Marketplace (or copy `viper_vam_anim_player.dll` and `viper_vam_anim_player.ui.html` into `<game>\mods\`).
2. Drop VaM `.var` or scene `.json` files into `<game>\mods\vam_anims\`.
3. Open the **VaM Animation Player** menu in-game using your assigned Mod Menu hotkey (configured in VIper Launcher -> **Key Bindings**).

## Building

```sh
rustup target add x86_64-pc-windows-msvc
cargo test --target $(rustc -vV | awk '/host:/ {print $2}')
cargo build --release --locked
```

## License

`GPL-3.0-or-later` — see [LICENSE](LICENSE).
