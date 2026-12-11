# Trackmania Round 5: Blind Ratio, Time-Varying Jitter, and Live +300 ms Follow-Up

As of 2026-12-11. Reports the items of `docs/TRACKMANIA_REQUESTS_ROUND5.md`.

## Summary

- **A01 blind-distance ratio (`R5-BLIND`):** Measured `v_route = 83.57 m/s` (`v_time = 83.66 m/s`, p10/p90 `35.34 / 124.31 m/s`), road-surface-only width `W = 32.25 m` median (`min 20.50 m`, `max 109.00 m`; `42.50 m` median with flat edge kerbs), and intrinsic lag `d0 = 35 ms` (10 ms first-tick state effect + 25 ms ZOH half-hold of the 50 ms action hold). At `150 / 300 ms` injected delay, A01's blind ratio is **`0.48 / 0.87`** using median road-only `W` (`0.75 / 1.37` at min `W`, or `0.36 / 0.66` with kerbs) — higher than draft 2's guess (`0.29 / 0.59`) and close to F1TENTH's `0.56` at 150 ms.
- **A01 time-varying jitter (`R5-JITTER`):** Under per-decision uniform in-order jitter (`[0, 150]` and `[0, 300] ms`, realized mean `84 / 190 ms` after in-order clamping), constant-per-episode latency DR (8-step history, 6 seeds) loses its advantage over nominal: **`0.52 [0.28, 0.73]`** vs nominal **`0.61 [0.46, 0.78]`** at `[0, 150] ms`, and **`0.30 [0.16, 0.42]`** vs nominal **`0.31 [0.21, 0.42]`** at `[0, 300] ms` (vs `0.81 / 0.69` under constant `150 / 300 ms`; 5 learned DR seeds fall from `0.97 / 0.83` to `0.63 / 0.36`).
- **Live +300 ms follow-up (`R5-LIVE`):** Appended 20 more real-time episodes per seed (30 per seed, 90 per arm total, exact `300.0 ms` measured delay). The live +300 ms finish intervals tighten from `[0.00, 0.43]` to **`0.16 [0.03, 0.28]`** (nominal, `47.11 s`) and from `[0.63, 1.00]` to **`0.81 [0.68, 0.91]`** (latency DR, `29.62 s`), closely matching TMNF-C (`0.17` and `0.87`).

---

## Request 1: Blind-distance ratio on A01 (and A02)

<!-- R5-BLIND -->
Measured by `tm_sim/r5_blind_ratio.py` → `results/tm_sim/blind_ratio_a01.json` (log: `results/tm_sim/logs/r5_blind_ratio.log`). Speeds are recorded at 100 Hz (every 10 ms physics tick) over 30 sampled episodes per seed (`stuck_progress_epsilon=0.001`), finished laps only. Every seed is reported, including failures.

### Speed (finished laps only)

| Arm | Track | Delay | Finished / eps | Race time (s) [95% CI] | `v_route` (m/s) [95% CI] | `v_time` pooled (m/s) | `|v|` p10 / p90 (m/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Nominal, 8-step history (3 seeds) | A01 (2212.95 m) | 0 ms | 88 / 90 | 26.61 [25.15, 29.19] | 83.57 [75.84, 87.99] | 83.66 | 35.34 / 124.31 |
| Latency DR, 8-step history (6 seeds) | A01 (2212.95 m) | 300 ms | 124 / 180 | 29.31 [28.52, 30.12] | 75.85 [73.76, 77.85] | 76.99 | 31.91 / 115.78 |
| Nominal, 8-step history (3 seeds) | A02 (851.41 m) | 0 ms | 90 / 90 | 17.23 [16.09, 19.41] | 49.80 [43.86, 52.93] | 49.55 | 17.55 / 70.56 |

Per-seed speed breakdown:

| Arm | Seed | Finished / 30 | Race time (s) | `v_route` (m/s) | `v_time` (m/s) | `|v|` p10 / p90 (m/s) |
| --- | --- | --- | --- | --- | --- | --- |
| A01 nominal (0 ms) | s0 | 28 / 30 | 25.40 | 87.18 | 87.57 | 34.23 / 128.64 |
| A01 nominal (0 ms) | s1 | 30 / 30 | 29.22 | 75.77 | 76.16 | 37.04 / 116.81 |
| A01 nominal (0 ms) | s2 | 30 / 30 | 25.14 | 88.01 | 88.68 | 34.47 / 129.02 |
| A01 latency DR (300 ms) | s0 | 25 / 30 | 28.18 | 78.74 | 79.94 | 31.88 / 120.06 |
| A01 latency DR (300 ms) | s1 | 24 / 30 | 29.92 | 74.21 | 75.60 | 33.26 / 112.23 |
| A01 latency DR (300 ms) | s2 | 29 / 30 | 28.60 | 77.62 | 78.62 | 32.73 / 120.25 |
| A01 latency DR (300 ms) | s3 | 26 / 30 | 30.04 | 74.01 | 75.12 | 32.25 / 109.32 |
| A01 latency DR (300 ms) | s4 | 20 / 30 | 30.07 | 74.04 | 75.37 | 28.74 / 115.61 |
| A01 latency DR (300 ms) | s5 | 0 / 30 | – | – | – | – (failed to learn) |
| A02 nominal (0 ms) | s0 | 30 / 30 | 16.15 | 52.73 | 52.64 | 26.25 / 71.40 |
| A02 nominal (0 ms) | s1 | 30 / 30 | 16.12 | 52.85 | 52.64 | 26.33 / 71.35 |
| A02 nominal (0 ms) | s2 | 30 / 30 | 19.43 | 43.82 | 44.42 | 13.23 / 68.75 |

### Road width `W`

**Definition:** Measured directly from TMNF-C's `.tmnftrack` block-geometry collision triangles (`upward_fraction >= 0.25`) along the horizontal normal to the route centerline every 10 m (`0.25 m` lateral scan step, stopping at raised curb/barrier steps `> 0.35 m` per step). Airborne jump sections (no surface within 3 m below the centerline: 54 of 222 stations on A01, 11 of 86 on A02) are excluded from ground-surface statistics.
- **Primary (`road_surface_only`):** Drivable road surface materials only (`Asphalt`, `Dirt`, `Turbo`, `Concrete`, `Pavement`). **Edge kerbs do not count** (excludes the flat ~5 m `Rubber` verges on Stadium road blocks and ~3.5 m `Metal` shoulders on start/finish blocks).
- **Secondary (`road_plus_flat_kerbs`):** Same flat scan **including** flat `Rubber` verges and `Metal` shoulders (wall-to-wall flat width inside the raised barriers).
- **Why not TMNF-C's stored `2 * route.half_width`?** `RouteTracker.half` stores `min(left, right)` from the off-center racing centerline plus a `25.0 m` fallback on airborne jumps (`2 * hw` on A01: median `25.00 m`, min `5.54 m` where the racing line hugs an inside kerb, max `107.98 m`). It understates road width in turns and substitutes a constant in the air.

| Track | Width definition | Ground stations | Median `W` (m) | Min `W` (m) | Max `W` (m) | Mean `W` (m) |
| --- | --- | --- | --- | --- | --- | --- |
| A01 | Road surface only (no kerbs) | 168 / 222 | **32.25** | **20.50** | **109.00** | 46.37 |
| A01 | Road + flat kerbs (wall-to-wall) | 168 / 222 | 42.50 | 25.00 | 117.50 | 56.48 |
| A02 | Road surface only (no kerbs; open dirt arena, scan clipped at 160 m) | 75 / 86 | **92.25** | **16.00** | **160.00** | 80.09 |
| A02 | Road + flat kerbs (wall-to-wall) | 75 / 86 | 93.50 | 20.50 | 160.00 | 84.57 |

On A01, the standard Stadium road block is `32.0 m` asphalt (`42.0 m` wall-to-wall with two `5 m` flat rubber verges), the narrowest blocks are the start/finish gates (`20.5–21.5 m` asphalt, `25–29 m` wall-to-wall), and the widest section is the triple-wide multi-tile turn/platform around `1300–1550 m` (`96–109 m` asphalt).

### Intrinsic lag `d0`

Measured via a 100 Hz tick-level step-response probe on A01 (branching from a `24.85 m/s` straight-line snapshot: `GAS` vs `GAS_LEFT`, `BRAKE`, and `COAST`):
- **First state effect:** **1 tick (10 ms)** for linear and angular velocity (`|Δv| = 0.086 m/s`, `|Δω| = 0.025 rad/s` on steering; `|Δv| = 0.544 m/s` on braking); **2 ticks (20 ms)** for position (`|Δp| = 0.73 mm` on steering, `5.45 mm` on braking).
- **Action hold (`HOLD_TICKS = 5`, 50 ms):** Under a 50 ms zero-order hold, an external cue/error arriving uniformly within the hold waits an average of **25 ms** (`hold_ms / 2`; discrete tick-phase mean `20 ms`, max `50 ms`) before the next policy decision.
- **Effective intrinsic lag `d0`:** **`d0 = 35 ms`** (`10 ms` first-tick effect + `25 ms` ZOH half-hold). Sensitivity values for `d0 = 10 ms` (tick effect only) and `d0 = 60 ms` (tick effect + full 50 ms hold) are stored in `blind_ratio_a01.json`.

### Blind ratio `v_route · (d + d0) / W`

Using `d0 = 35 ms`, A01 nominal `v_route = 83.57 m/s`, and primary road-surface-only `W` (`median = 32.25 m`, `min = 20.50 m`):

| Injected delay `d` (ms) | `d + d0` (ms) | Blind distance (m) | A01 ratio, median `W` (32.25 m) | A01 ratio, min `W` (20.50 m) | A01 ratio, median `W` w/ kerbs (42.50 m) | A01 DR-300 `v_route` (75.85 m/s), med `W` | A02 nominal (49.80 m/s), med `W` (92.25 m) / min `W` (16.00 m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 35 | 2.93 | **0.091** | **0.143** | 0.069 | 0.082 | 0.019 / 0.109 |
| 100 | 135 | 11.28 | **0.350** | **0.550** | 0.265 | 0.318 | 0.073 / 0.420 |
| 150 | 185 | 15.46 | **0.479** | **0.754** | 0.364 | 0.435 | 0.100 / 0.576 |
| 200 | 235 | 19.64 | **0.609** | **0.958** | 0.462 | 0.553 | 0.127 / 0.731 |
| 300 | 335 | 28.00 | **0.868** | **1.366** | 0.659 | 0.788 | 0.181 / 1.043 |

- Compared with draft 2's guesses (`v ≈ 55 m/s`, `W ≈ 28 m`, `d0 = 0` → `0.29` at 150 ms, `0.59` at 300 ms), the measured A01 car is ~1.5× faster (`83.6 m/s`) on a slightly wider road (`32.25 m` asphalt / `42.50 m` with kerbs) with `d0 = 35 ms`, shifting A01's 150 ms blind ratio up to **0.48** (road-only) — closer to F1TENTH's **0.56** at 150 ms (and `0.87` at 300 ms vs F1TENTH's `1.06`).
- A02's open-dirt median width (`92.25 m`) and lower speed (`49.8 m/s`) keep its median-width blind ratio at only **0.18** even at 300 ms (matching why A02 nominal policies still finish `0.73` at 300 ms while A01 nominal collapses to `0.17`).
<!-- /R5-BLIND -->

---

## Request 2: Time-varying delay (jitter) on A01

<!-- R5-JITTER -->
Implemented as `delay_uniform_min_ticks` / `delay_uniform_max_ticks` in `code/tmnf/interface.py` (unit-tested in `tests/test_r5_jitter.py`, 3 passed alongside 14 in `tests/test_tmnf_env.py`) and invoked via `tm_sim/exp3_delay_cells.py --jitter-max-ms 150 300` → `results/tm_sim/r5_jitter_a01.json` (logs: `results/tm_sim/logs/r5_jitter_a01.log`, `results/tm_sim/logs/summarize_r5_jitter.txt`).

**Delay model:** For every 50 ms policy decision $k$ issued at tick $t_k = 5k$, draw $d_k \sim \mathrm{Uniform}\{0, \dots, D_{\max}\}$ in 10 ms ticks ($D_{\max} = 15$ for `[0, 150] ms`, $30$ for `[0, 300] ms`) and apply in order at $t_{\mathrm{eff}}(k) = \max(t_k + d_k, t_{\mathrm{eff}}(k-1))$. Because in-order clamping prevents faster draws from overtaking slower preceding commands, the realized per-decision delay averages **83.8 ms** for `[0, 150] ms` (vs 75 ms unclamped) and **189.6 ms** for `[0, 300] ms` (vs 150 ms unclamped). 30 sampled episodes per seed per cell (`stuck_progress_epsilon=0.001`), 95% two-level bootstrap CIs over seeds and episodes. Constant-delay reference rows are from `R4-ABLATION` (`results/tm_sim/exp3_summary.json`).

### Finish rate [95% CI]

| Arm | Jitter `[0, 150]` ms | Const `150` ms (ref) | Jitter `[0, 300]` ms | Const `300` ms (ref) |
| --- | --- | --- | --- | --- |
| Nominal, 8-step history (3 seeds) | **0.61 [0.46, 0.78]** | 0.67 [0.46, 0.92] | **0.31 [0.21, 0.42]** | 0.17 [0.00, 0.32] |
| Latency DR, 8-step history (6 seeds) | **0.52 [0.28, 0.73]** | 0.81 [0.47, 0.99] | **0.30 [0.16, 0.42]** | 0.69 [0.40, 0.89] |
| Latency DR, `a_{t-1}` only (6 seeds) | **0.23 [0.00, 0.50]** | 0.24 [0.00, 0.57] | **0.16 [0.00, 0.41]** | 0.18 [0.00, 0.47] |

### Mean finished race time (s) [95% CI]

| Arm | Jitter `[0, 150]` ms | Const `150` ms (ref) | Jitter `[0, 300]` ms | Const `300` ms (ref) |
| --- | --- | --- | --- | --- |
| Nominal, 8-step history (3 seeds) | 31.87 [29.62, 33.69] | 32.35 [30.25, 33.49] | 38.22 [36.24, 40.23] | 46.15 [40.29, 50.86] |
| Latency DR, 8-step history (6 seeds) | 31.48 [29.85, 33.49] | 27.06 [26.45, 27.62] | 34.74 [32.94, 37.61] | 29.31 [28.52, 30.12] |
| Latency DR, `a_{t-1}` only (6 seeds) | 31.90 [27.98, 36.97] | 29.43 [26.93, 35.61] | 33.12 [29.88, 50.20] | 30.44 [27.87, 44.39] |

### Per-seed finish rate (every seed, including failures)

| Arm | Seed | Jitter `[0, 150]` ms | Const `150` ms | Jitter `[0, 300]` ms | Const `300` ms |
| --- | --- | --- | --- | --- | --- |
| Nominal, 8-step history | s0 | 0.57 | 0.50 | 0.30 | 0.20 |
| Nominal, 8-step history | s1 | 0.77 | 0.93 | 0.37 | 0.30 |
| Nominal, 8-step history | s2 | 0.50 | 0.57 | 0.27 | 0.00 |
| Latency DR, 8-step history | s0 | 0.77 | 1.00 | 0.43 | 0.83 |
| Latency DR, 8-step history | s1 | 0.67 | 0.97 | 0.40 | 0.80 |
| Latency DR, 8-step history | s2 | 0.70 | 1.00 | 0.33 | 0.97 |
| Latency DR, 8-step history | s3 | 0.33 | 0.97 | 0.27 | 0.87 |
| Latency DR, 8-step history | s4 | 0.67 | 0.90 | 0.37 | 0.67 |
| Latency DR, 8-step history | s5 | 0.00 | 0.00 | 0.00 | 0.00 |
| Latency DR, `a_{t-1}` only | s0 | 0.77 | 1.00 | 0.73 | 0.87 |
| Latency DR, `a_{t-1}` only | s1 | 0.00 | 0.00 | 0.00 | 0.00 |
| Latency DR, `a_{t-1}` only | s2 | 0.00 | 0.00 | 0.03 | 0.00 |
| Latency DR, `a_{t-1}` only | s3 | 0.00 | 0.00 | 0.00 | 0.00 |
| Latency DR, `a_{t-1}` only | s4 | 0.60 | 0.43 | 0.20 | 0.20 |
| Latency DR, `a_{t-1}` only | s5 | 0.00 | 0.00 | 0.00 | 0.00 |

- **Key finding:** Training with per-episode constant latency DR (`d ~ U{0..300 ms}` held fixed within each episode) does **not** transfer to large per-decision jitter. Every learned 8-step-history DR seed degrades sharply under jitter (mean over the 5 learned seeds falls from `0.97 → 0.63` at `[0, 150] ms` and `0.83 → 0.36` at `[0, 300] ms`, matching nominal's `0.61 / 0.31`), and their lap time slows by `4.4–5.4 s`.
- **Mechanism:** Under in-order jitter, the effective hold duration of each command fluctuates unpredictably (older delayed commands are superseded whenever a newer draw catches up, while long draws stretch the previous command's hold), breaking the fixed-slot delay compensation learned over constant-delay episodes. Notably, the single robustly learned `a_{t-1}`-only seed (`s0`), which cannot index a multi-step action buffer by fixed delay, holds **0.73** at `[0, 300] ms` jitter (above every 8-step-history DR seed), though 4 of 6 `a_{t-1}`-only seeds never robustly learned the track.
<!-- /R5-JITTER -->

---

## Request 3: Live-game +300 ms follow-up (30 episodes per seed)

<!-- R5-LIVE -->
Updated `tm_sim/live_eval.py --resume` to append missing episodes `10..29` (seeds `20_010..20_029`, saving after every episode) while preserving the original 10 episodes (`0..9`) and the `0` and `150 ms` cells in `results/tm_sim/live_a01_nominal_dr.json`. Re-ran `tm_sim/summarize_live.py` → `results/tm_sim/live_summary.json` (logs: `results/tm_sim/logs/live_r5_300ms.log`, `results/tm_sim/logs/summarize_live_r5.txt`). Measured delay was exactly `300.0 ms` on every decision.

| Arm (A01, seeds 0–2, 8-step history) | Episodes (live / src) | Previous live `+300 ms` (10 eps/seed) | Updated live `+300 ms` (30 eps/seed) | Source `+300 ms` (30 eps/seed) | Live race time (s) | Source race time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| A01 nominal | 90 / 90 | 0.20 [0.00, 0.43] | **0.16 [0.03, 0.28]** | 0.17 [0.00, 0.32] | 47.11 [44.42, 57.75] | 46.15 [40.34, 50.90] |
| A01 latency DR (hist 8) | 90 / 90 | 0.83 [0.63, 1.00] | **0.81 [0.68, 0.91]** | 0.87 [0.76, 0.97] | 29.62 [29.00, 30.40] | 28.87 [28.12, 29.86] |

Per-seed live `+300 ms` finish rate (30 episodes per seed, vs source TMNF-C):

| Arm | Seed | Live finish (30 eps) | Source finish (30 eps) |
| --- | --- | --- | --- |
| A01 nominal | s0 | 0.20 (6 / 30) | 0.20 |
| A01 nominal | s1 | 0.23 (7 / 30) | 0.30 |
| A01 nominal | s2 | 0.03 (1 / 30) | 0.00 |
| A01 latency DR (hist 8) | s0 | 0.87 (26 / 30) | 0.83 |
| A01 latency DR (hist 8) | s1 | 0.70 (21 / 30) | 0.80 |
| A01 latency DR (hist 8) | s2 | 0.87 (26 / 30) | 0.97 |

- Tripling the live sample size at `+300 ms` cuts the 95% CI widths roughly in half (`0.43 → 0.25` for nominal, `0.37 → 0.23` for latency DR) while preserving tight live-to-source agreement (`0.16` vs `0.17` nominal; `0.81` vs `0.87` latency DR).
<!-- /R5-LIVE -->
