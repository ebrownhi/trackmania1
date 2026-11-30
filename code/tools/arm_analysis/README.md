# Windows-on-ARM root-cause scripts

The scripts behind the root-cause section of `docs/WINDOWS_ARM_TRACKMANIA_SETUP.md`: why live-game captures on the
Snapdragon laptop diverge from TMNF-C at tick 1 (Prism ignores x87 precision control). They assume the layout in that
doc (WSL checkout at `~/trackmania1`, game at `C:\TmNationsForever`, ModLoader at `C:\TMLoader`,
`code/tmnf_windows_host.env`). `code/tools/x87_precision_control_test.c` is the minimal reproduction.

| Script | Purpose / finding |
| --- | --- |
| `smoke.sh` | 10-tick live-game capture through the patched launcher and TMInterface (Windows-host lane smoke test) |
| `onboard.sh`, `onboard_many.sh` | Onboard tracks with `tools/onboard_track.py` from WSL (A01–A03, ~5 min each) |
| `timing.sh` | Cost of `netstat.exe` / `tasklist.exe` and game start-up from WSL |
| `fpcheck.sh` | Re-run the smoke capture and compare bytes with a baseline (used to test Prism compatibility flags: none changed the result) |
| `diffmap.py` | Map byte differences between two captures to (tick, field): only 16 static bytes per tick differ across launches |
| `findval.py` | Locate the diverging `wheel[*].physics +180` (`basis0[2]`) values in a capture |
| `replay_arm.sh` | Replay A01 pending captures through a `replay_tick` binary and report the first divergence |
| `xtools.sh` | No-sudo x86-64 toolchain in `~/xtools`: zig cc, qemu-user, amd64 glibc sysroot |
| `build_x86.sh`, `cpu_model_shim.c` | Cross-build TMNF-C's `replay_tick` for x86-64 (the shim disables AVX paths under zig) |
| `native_cmp.sh` | ARM64 vs x86-64 (qemu) native captures: byte-identical, so the simulator build is not the cause |
| `exediff.py`, `pe_info.py` | ModLoader's `2.12.0-compat` exe vs the original: `.text`/`.data` identical; the standard 2.12.0 exe has ASLR (`DYNAMIC_BASE`) |
