# Trackmania Round 4: Live Rates, Live Delay Ladder, Theory Fix and Report Merge

As of 2026-12-01. This reports the items of `docs/TRACKMANIA_NEXT_STEPS_ROUND4.md`. Round 3 results are in
`docs/TRACKMANIA_ROUND3.md`; the report is `docs/FINAL_REPORT_DRAFT.md`.

## Summary for the group

- **TMNF-C predicts the live game.**
  - Seven cells: 2 tracks, nominal and latency-DR policies, 0/150/300 ms of delay, 3 seeds × 10 sampled real-time
    episodes each.
  - The live finish rate and race time agree with the source's in every cell; the intervals overlap everywhere.
  - At 0 ms, race times agree to within 0.5 s: A01 26.68 s live vs 26.61 s in TMNF-C, A02 17.36 s vs 17.23 s.
- **H2 holds in the real target.** At 300 ms of delay injected into the live game, the latency-DR policies finish
  0.83 [0.63, 1.00] and the nominal ones 0.20 [0.00, 0.43]. TMNF-C gives 0.87 vs 0.17 for these same seeds (0–2).
  Over six DR seeds the source number is 0.69 [0.40, 0.89]: one seed never learned the track (item 5).
- **The checkpoint choice does not drive the H2 result.** With final 20M checkpoints instead of the best ones, DR
  still beats nominal at 300 ms: 0.77 [0.67, 0.86] vs 0.11 [0.00, 0.23].
- **The car-vs-quadrotor delay contrast now has a stated basis.** In the scalar model
  `x_{t+1} = a·x_t − g·u_{t−d}`:
  - a stable or integrating plant (`a ≤ 1.01`) can be stabilized at every delay checked (up to 60 ticks) by lowering
    the gain;
  - an unstable plant has a hard limit of about 1/ln a ticks (18 at a = 1.05, 9 at 1.1, 4 at 1.2).
- **The report is merged.** `FINAL_REPORT_DRAFT.md` covers both platforms, with a cross-domain verdict table and the
  common delay grid as its headline figure.

## Items 2 and 3: live finish rates and the live delay ladder

`tm_sim/live_eval.py` runs in real time:

- The game advances at 100 Hz; the policy computes in a worker thread on the newest observation every 5 ticks.
- Its keys apply once the injected delay has elapsed since the observed state.
- Episodes are sampled, as in TM Exp 3, and the race is restarted between episodes.
- Failure rules are TM Exp 3's: the race budget (A01 88.5 s, A02 34.1 s), or 500 ticks below 1 mm of progress per
  tick.

The delay of every decision is measured: about 10 ms with nothing injected (the policy's own tick), exactly 150 and
300 ms with injection. Summary: `tm_sim/summarize_live.py` → `results/tm_sim/live_summary.json`.

| Arm | Delay (measured) | Live finish [95% CI] | Source finish [95% CI] | Live race time (s) | Source race time (s) |
| --- | --- | --- | --- | --- | --- |
| A02 nominal | 11 ms | 0.97 [0.87, 1.00] | 1.00 [1.00, 1.00] | 17.36 [16.01, 19.79] | 17.23 [16.09, 19.42] |
| A01 nominal | 10 ms | 0.93 [0.77, 1.00] | 0.98 [0.92, 1.00] | 26.68 [25.19, 29.17] | 26.61 [25.15, 29.19] |
| A01 nominal | 150 ms | 0.80 [0.57, 1.00] | 0.67 [0.46, 0.92] | 33.87 [30.57, 35.69] | 32.35 [30.23, 33.50] |
| A01 nominal | 300 ms | 0.20 [0.00, 0.43] | 0.17 [0.00, 0.32] | 46.46 [41.57, 50.30] | 46.15 [40.33, 50.86] |
| A01 latency DR | 10 ms | 0.90 [0.73, 1.00] | 0.92 [0.77, 1.00] | 27.77 [27.11, 28.35] | 28.25 [27.67, 28.82] |
| A01 latency DR | 150 ms | 0.90 [0.70, 1.00] | 0.99 [0.96, 1.00] | 27.30 [26.82, 27.89] | 27.41 [26.88, 27.95] |
| A01 latency DR | 300 ms | 0.83 [0.63, 1.00] | 0.87 [0.76, 0.97] | 29.75 [28.63, 31.03] | 28.87 [28.11, 29.88] |

Source cells use 30 episodes per seed and live cells 10, so the live intervals are wider.

- **H1 in the real target.** At the live game's own delay, nominal policies finish 0.93–0.97, against 0.98–1.00 in
  TMNF-C; the intervals overlap. Race times match to within 0.15 s.
- **H2 in the real target.**
  - At 150 and 300 ms the latency-DR policies hold 0.83–0.90 and race at constant pace (27–30 s).
  - The nominal policies fall to 0.20 at 300 ms and slow to 46 s.
- **Source predicts target under delay.** Every live cell's interval overlaps the source's.
  - This is the Trackmania analogue of drone Exp 25 (source predictivity), with a positive answer here.
  - On this laptop, the ARM physics gap is too small to change a finish rate or race time under delay.

**Conditions.** The live loop ran in WSL while trainings used the CPU, so most ticks started behind wall clock. The
game is still stepped one tick at a time, and delays are counted in game ticks, so the physics and the delays are
as stated.

The laptop slept once during the A01 session and the game connection dropped. `live_eval.py --resume` re-ran the
cells that had not completed; finished cells are saved as a whole, so no partial cell is mixed in.

## Item 7: checkpoint-selection check

TM Exp 3 on each run's final 20M checkpoint instead of the best greedy checkpoint at 0 ms (A01, seeds 0–2 × 30
episodes):

| Finish rate [95% CI] | 0 ms | 300 ms |
| --- | --- | --- |
| Nominal, best checkpoint | 0.98 [0.92, 1.00] | 0.17 [0.00, 0.32] |
| Nominal, final checkpoint | 0.96 [0.88, 1.00] | 0.11 [0.00, 0.23] |
| Latency DR, best checkpoint | 0.92 [0.77, 1.00] | 0.87 [0.76, 0.97] |
| Latency DR, final checkpoint | 0.91 [0.81, 0.98] | 0.77 [0.67, 0.86] |

The conclusion does not change. The DR gain at 300 ms is 0.66 with final checkpoints and 0.70 with best ones.

## Item 4: delay margin and open-loop stability

`theory_sim/delay_margin_open_loop_pole.py` sweeps the gain for `x_{t+1} = a·x_t − g·u_{t−d}` with `u = x`, whose
characteristic polynomial is `z^{d+1} − a·z^d + g`. It records the largest delay any gain stabilizes.

| a | 0.90–1.01 | 1.02 | 1.05 | 1.10 | 1.20 | 1.50 |
| --- | --- | --- | --- | --- | --- | --- |
| Largest stabilizable delay (ticks) | ≥ 60 (all checked) | 49 | 18 | 9 | 4 | 1 |

At a = 1 this is Prop 2.1: every delay is stabilizable, with g < g_crit(d). For a > 1 the limit is roughly 1/ln a,
the discrete form of "delay below the unstable time constant". The report now states the platform contrast as
consistent with this model, with the scope stated: it is a scalar model with memoryless proportional feedback.
Controllers with prediction can exceed the limit: Exp 4b's Smith predictor flies at every tested delay.

## Item 6: drone side of the common grid with CIs

<!-- R4-EXP4C -->
Run on the Mac (`EXP4C_EPS=30 EXP4C_WORKERS=12`, about 40 min), `results/real_sim/exp4c_delay_grid_vs_tm_30eps.json`.
The students are retrained by DAgger in each run, so the 30-episode cells differ from the 6-episode run by more than
sampling noise. Source (L2F):

| Finish rate [95% CI] | 0 ms | 40 ms | 60 ms | 80 ms | 100 ms | 120 ms | 140 ms | 160 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Drone, trained at d = 0 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.71 [0.54, 0.87] | 0.02 [0.00, 0.08] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Drone, latency DR 0–160 ms | 1.00 [1.00, 1.00] | 0.96 [0.86, 1.00] | 0.81 [0.68, 0.93] | 0.79 [0.63, 0.93] | 0.64 [0.40, 0.89] | 0.39 [0.20, 0.58] | 0.14 [0.06, 0.24] | 0.08 [0.01, 0.18] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Drone, latency DR 0–160 ms, a_{t-1} only | 1.00 [1.00, 1.00] | 0.81 [0.56, 1.00] | 0.33 [0.21, 0.46] | 0.14 [0.01, 0.34] | 0.03 [0.00, 0.08] | 0.01 [0.00, 0.04] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Drone, latency DR 0–300 ms | 0.12 [0.02, 0.24] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

Target (PyBullet):

| Finish rate [95% CI] | 0 ms | 40 ms | 60 ms | 80 ms | 100 ms | 120 ms | 140 ms | 160 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Drone, trained at d = 0 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Drone, latency DR 0–160 ms | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.33 [0.00, 0.61] | 0.00 [0.00, 0.00] |
| Drone, latency DR 0–160 ms, a_{t-1} only | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.81 [0.47, 1.00] | 0.71 [0.49, 1.00] | 0.43 [0.04, 0.92] | 0.01 [0.00, 0.04] | 0.00 [0.00, 0.00] |
| Drone, latency DR 0–300 ms | 0.99 [0.96, 1.00] | 0.84 [0.70, 1.00] | 0.72 [0.48, 0.93] | 0.57 [0.28, 0.88] | 0.37 [0.17, 0.61] | 0.19 [0.07, 0.33] | 0.07 [0.01, 0.13] | 0.01 [0.00, 0.04] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

- In the source the nominal student collapses between 100 and 120 ms (0.71, 0.02) and the latency-DR student by
  140–160 ms (0.14, 0.08); both are 0 at 200 ms. The target is more forgiving: 120 and 160 ms respectively.
- The 0–300 ms student finishes 0.12 at 0 ms in the source, so the earlier "does not learn to fly" holds there, but
  it flies at small delays in the target (0.99 at 0 ms, 0.37 at 100 ms).
- Buffer vs a_{t-1} under latency DR: 0.79 vs 0.14 at 80 ms in the source (6-episode run: 0.94 vs 0.22).
<!-- /R4-EXP4C -->

## Item 5: history ablation with six seeds and a nominal arm

<!-- R4-ABLATION -->
TM Exp 3 on all six A01 latency-DR seeds of both arms, 30 sampled episodes per seed and delay
(`tm_sim/runs/requests_item1.sh`). Per-seed table: `tm_sim/summarize_ablation.py` →
`results/tm_sim/logs/summarize_ablation.txt`. Every seed is reported, including failures.

| Finish rate [95% CI] | 0 ms | 100 ms | 150 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- |
| Nominal, 8-step history (3 seeds) | 0.98 [0.92, 1.00] | 0.84 [0.67, 0.98] | 0.67 [0.46, 0.92] | 0.56 [0.29, 0.86] | 0.17 [0.00, 0.32] |
| Latency DR, 8-step history (6 seeds) | 0.75 [0.43, 0.97] | 0.79 [0.47, 1.00] | 0.81 [0.47, 0.99] | 0.76 [0.44, 0.96] | 0.69 [0.40, 0.89] |
| Latency DR, a_{t-1} only (6 seeds) | 0.32 [0.03, 0.64] | 0.31 [0.01, 0.65] | 0.24 [0.00, 0.57] | 0.24 [0.00, 0.57] | 0.18 [0.00, 0.47] |

| Seed | DR, history: learned / best greedy | 0 / 150 / 300 ms | DR, a_{t-1}: learned / best greedy | 0 / 150 / 300 ms |
| --- | --- | --- | --- | --- |
| s0 | yes / 25.84 s | 1.00 / 1.00 / 0.83 | yes / 25.22 s | 0.97 / 1.00 / 0.87 |
| s1 | yes / 25.88 s | 0.77 / 0.97 / 0.80 | no | 0 / 0 / 0 |
| s2 | yes / 26.49 s | 1.00 / 1.00 / 0.97 | marginal / 44.47 s | 0.23 / 0.00 / 0.00 |
| s3 | yes / 25.35 s | 0.80 / 0.97 / 0.87 | marginal / 33.86 s | 0 / 0 / 0 |
| s4 | yes / 24.99 s | 0.93 / 0.90 / 0.67 | yes / 25.15 s | 0.73 / 0.43 / 0.20 |
| s5 | no | 0 / 0 / 0 | no | 0 / 0 / 0 |

- **Learning failure** (the seed's best greedy evaluation in training never finished):
  - history: 1 of 6;
  - a_{t-1} only: 2 of 6, or 4 of 6 counting the two marginal seeds whose sampled runs barely finish.
  - Seeds that finish at least half their sampled runs at 0 ms: 5 of 6 with the history vs 2 of 6 without.
- **The six-seed latency-DR headline is lower than the three-seed one.** At 300 ms it is 0.69 [0.40, 0.89] vs
  nominal 0.17, still separated, down from 0.87 with seeds 0–2. The five seeds that learned average 0.83. At
  150–200 ms the six-seed intervals now overlap nominal's.
- **Reading:** the history's effect is mainly on learning reliably under randomized delay. Seeds that learn robustly
  without it (s0) are as delay-robust as the history policies. Six seeds per arm make this suggestive, not
  established.
- **Nominal training (d = 0), a_{t-1} only** (`_fast20m_eps02_h1`, 3 seeds):
  - all three learned (best greedy 25.06 / 24.85 / 35.69 s; 0 ms sampled finish 1.00 / 0.97 / 0.87);
  - finish rate 0.94 [0.86, 1.00] / 0.82 / 0.69 / 0.47 / 0.19 [0.00, 0.42] at 0 / 100 / 150 / 200 / 300 ms;
  - nominal with the 8-step history: 0.98 / 0.84 / 0.67 / 0.56 / 0.17.
- **This separates the two readings.** Without delay in training, a_{t-1} alone learns as reliably as the history,
  and the result is equally (non-)robust to delay. With randomized delay in training, the history matters for
  learning: 5 of 6 seeds learn robustly with it, 2 of 6 without. So the history helps learning *under delay*, not
  learning in general. This matches Theorem 2.2: under delay, the observation with only a_{t-1} is not Markov,
  because the keys still in flight are unobservable. With d = 0 nothing is in flight.
<!-- /R4-ABLATION -->

## Item 1: report merge

`FINAL_REPORT_DRAFT.md` now has:
- an updated abstract;
- the delay-margin paragraph in *Theory and hypotheses*;
- a *Trackmania results* section (setup, metrics, source and live results, the ARM physics gap);
- a *Cross-domain synthesis* with the common-grid figure (`results/report_evidence/delay_grid_drone_vs_trackmania.png`,
  from `tm_sim/analysis/plot_delay_grid.py`) and one verdict per hypothesis on the proposal's cross-domain phrasing;
- Trackmania limitations and reproduction notes.

`FINAL_REPORT_TRACKMANIA_DRAFT.md` is now a pointer. `WORK_WRITEUP.md` and `TRACKMANIA_VS_DRONE.md` are updated.

## Housekeeping status

- `codex/report-audit-repairs` is merged into this branch.
- Merging this branch into `main` and copying the trained weights off the laptop need the owner's go-ahead.
- Operational:
  - The laptop slept overnight twice during runs. A temporary keep-awake request (no settings changed) covered the
    last runs; closing the lid still sleeps the laptop.
  - Long WSL jobs must run in a held `wsl.exe` session.
