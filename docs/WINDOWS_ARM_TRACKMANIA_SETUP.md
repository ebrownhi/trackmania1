# Trackmania on a Windows-on-ARM laptop (Snapdragon X, WSL2)

As of 2026-11-29. Machine: Surface Laptop 7 (Snapdragon X Elite, ARM64), Windows 11, WSL2 Ubuntu 24.04 arm64.

TMNF-C's capture workflow assumes Linux x86-64 with the game under Wine. On ARM64 there is no 32-bit x86
Wine, so the game runs natively on Windows (Prism x86 emulation) and TMNF-C's tools drive it from WSL2.

## Layout

| Piece | Where |
| --- | --- |
| Game (TMNF 2.11.26) | `C:\TmNationsForever` |
| ModLoader + TMInterface 2.2.1 | `C:\TMLoader`, profile `default` pinned to `TmForever 2.12.0-compat` |
| Linesight socket plugin | `Documents\TMInterface\Plugins\Python_Link.as` (patched, see below) |
| TMNF-C (pinned `eb6be04`) | WSL `~/trackmania1/code/external/TMNF-C`, built with `-DTMNF_GAME_MASK=local/game-mask.bin` |
| Capture lane env | `source code/tmnf_windows_host.env` (sets `TMNF_HOST=windows`) |

## Required Windows settings

- **Disable hybrid execution** for every `TmForever.exe` copy: `HKCU\...\AppCompatFlags\Layers` value
  `~ HIGHDPIAWARE ARM64CHPEDISABLED`. Otherwise TMInterface's d3d9 hook crashes ("Illegal instruction" in the
  hybrid ARM64 `d3d9.dll`). The Compatibility tab may be missing; the flag names come from `acppage.dll`.
- **Use ModLoader's `2.12.0-compat` exe.** The default `2.12.0` exe sets DYNAMIC_BASE, so Windows relocates it
  (e.g. to 0x00DB0000). The tracer rebases its hooks, but `dump_vehicle_snapshot.py` scans for absolute
  vtables and finds nothing. Wine ignores ASLR, which is why upstream never sees this.
- **WSL mirrored networking** (`%USERPROFILE%\.wslconfig`: `[wsl2] networkingMode=mirrored`) so WSL reaches
  the plugin's `127.0.0.1` listener.
- A local game profile must exist; with TMInterface `autologin 1` the game then reaches the menu unattended.

## Patches (`code/patches/`)

- `tmnf-c-windows-host.patch`: opt-in `TMNF_HOST=windows` lane in `game_layout.sh`, `track_env.py`,
  `launch_game.sh` (launch through WSL interop, forward the tracer variables with `WSLENV`, Windows paths via
  `wslpath -w`), `onboard_track.py` (port wait via `netstat.exe`, stop via `taskkill.exe`) and
  `dump_vehicle_snapshot.py` (run the memory reader natively). Also fixes `tmi_client._read_exact`, which
  used one `recv(MSG_WAITALL)` on a timeout socket and reported a partial read as a closed socket.
- `linesight-python-link-wait-available.patch`: the plugin read variable-length payloads (rewind state,
  console command) without waiting for all bytes. Same-host Linux loopback hides both bugs; the WSL2 link
  delivers 8 KB states in 1448-byte segments.

## Status

`tools/onboard_track.py A01-Race` completes all captures (track, route, vehicle, viewer scene, two reference
drives), but the result is `pending-divergence`: the ARM64 simulator differs from the game at tick 1,
`wheel[0..3].physics +180` (game `0x3ac5326e`, simulator `0x3ac53841`).

Ruled out: x87 emulation precision (unchanged under `ARM64ENABLESTRONGFLOAT`, disabled JIT cache and very
strict execution) and cross-launch nondeterminism (dynamics identical across launches; only 16 static bytes
per tick differ). FMA contraction is already off (`-ffp-contract=off`). Next test: an x86-64 build of the
simulator under emulation, to tell an ARM64 build issue from a capture issue.
