# Changelog

## v0.1.0-beta.2

- **ZIP64 & Bit-3 `.var` Support:** Fixed `ZIP entry truncated` when loading VaM `.var` archives built with SharpZipLib ZIP64 (`0xFFFFFFFF` size sentinels + `0x0001` ZIP64 extra fields) and Bit-3 data descriptors (`LFH comp_size = 0`).
- **Safe `E9 rel32` / `FF 25` Hook Chaining:** Chains cleanly on top of existing `crExpressions::ProcessAll` (`0x0011_B580`) and `crSkeleton::UpdateObjects` (`0x04DA_5740`) hooks installed by Appearance Menu, Spicy Manager, Hot-CofVIe, or VISF — verifying intact prologue tails and target memory via `VirtualQuery`, with full topological child-bone propagation in the `0x04DA_5740` fallback and safe `rel32` restoration on unload.
- **Gamepad & Timer Reliability:** Fixed Xbox controller `A` (`INPUT_JUMP`) immediately triggering `Cancel on Move` on tick 1 when clicking Play (added a `600 ms` startup grace period and suppressed cancel while the menu is open), switched playback timing to monotonic `sys::now_us()`, and refreshed the live `MM:SS` timer on `Event::Back` and every `250 ms`.
- **Privacy-Safe Menu & Log Paths:** Never displays local Windows usernames (`C:\Users\<name>\...`) in menu hover descriptions or logs — formats user paths generically as `<game>\mods\vam_anims\` and `%LOCALAPPDATA%\VIper\vam_anims\`.

## v0.1.0-beta.1

- Initial beta release of **VaM Animation Player** (`viper_vam_anim_player.dll`).
- Streaming `AcidBubbles.Timeline` parser supporting `.var` (ZIP) packages, raw scene `.json`, `SerializeMode=2` hex keyframes (`A/B/C/D`), and `SerializeMode=0/1` dictionary keyframes, with automatic `.vama` binary caching.
- Live ped-adaptive full-body retargeter with Unity LH Y-up to RAGE 9 RH Z-up conversion, 6-bone smooth spine, 3-bone neck + head, clavicle reach assist, Law-of-Cosines 2-bone arm/leg IK, 30-bone finger curves, and `Face` layer morph mapping.
- Pre-expression RAGE 9 `crFrame` driver (`crExpressions::ProcessAll` at `0x0011_B580`) with strict prologue verification, 32-byte diagnostic logging, lock-free 4-slot worker ring buffer, smooth `0.25 s` SLERP blend-in/out, and `crSkeleton_UpdateObjects` (`0x04DA_5740`) fallback.
- Standardized VIper Mod Menu (`m.mod_menu`) with Clip Browser, Play/Stop, Player/Nearest NPC target, Loop, Speed (`0.25x–2.0x`), Root Motion (`In-Place`/`Full`), Facial Expressions, Cancel on Move, Rescan, live Diagnostics, and Launcher HTML settings UI (`viper_vam_anim_player.ui.html`).
