# Changelog

## v0.1.0-beta.1

- Initial beta release of **VaM Animation Player** (`viper_vam_anim_player.dll`).
- Streaming `AcidBubbles.Timeline` parser supporting `.var` (ZIP) packages, raw scene `.json`, `SerializeMode=2` hex keyframes (`A/B/C/D`), and `SerializeMode=0/1` dictionary keyframes, with automatic `.vama` binary caching.
- Live ped-adaptive full-body retargeter with Unity LH Y-up to RAGE 9 RH Z-up conversion, 6-bone smooth spine, 3-bone neck + head, clavicle reach assist, Law-of-Cosines 2-bone arm/leg IK, 30-bone finger curves, and `Face` layer morph mapping.
- Pre-expression RAGE 9 `crFrame` driver (`crExpressions::ProcessAll` at `0x0011_B580`) with strict prologue verification, 32-byte diagnostic logging, lock-free 4-slot worker ring buffer, smooth `0.25 s` SLERP blend-in/out, and `crSkeleton_UpdateObjects` (`0x04DA_5740`) fallback.
- Standardized VIper Mod Menu (`m.mod_menu`) with Clip Browser, Play/Stop, Player/Nearest NPC target, Loop, Speed (`0.25x–2.0x`), Root Motion (`In-Place`/`Full`), Facial Expressions, Cancel on Move, Rescan, live Diagnostics, and Launcher HTML settings UI (`viper_vam_anim_player.ui.html`).
