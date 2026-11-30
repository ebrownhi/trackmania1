# Trackmania vs Drone: First Results Against the Drone-Side Ideas

As of 2026-11-29. Trackmania numbers come from `results/tm_sim/` (scripts in `tm_sim/`, design in
`docs/TRACKMANIA_SIM.md`). Drone numbers come from `docs/REAL_SIM_RESULTS.md` and `docs/WORK_WRITEUP.md`. Trackmania so far is
**source-side only**: TMNF-C with a simulated interface. Nothing has run against the live game yet.

## Status for the group (2026-11-29, late)

- **Trackmania now trains.** A 12× faster trainer plus 20M-decision runs gave finishing policies on both tracks:
  A01 (2213 m) seeds 0 and 2, best 24.99 s and 28.07 s; A02 (851 m) seed 0, 15.90 s.
- **Headline comparison with the drone:** on a simulated interface (TMNF-C plus delay/jitter/loss), delay tolerance
  depends on the track. A02 policies finish with up to 300 ms of action delay. Both fully trained A01 policies
  finish up to 150 ms (+11%) and fail at ≥ 200 ms, close to the drone, which crashed at 160 ms. Observation delay
  and dropout matter much less than action delay.
- **Bug found in our setup, not TMNF-C:** our env used the library's 1 mm/tick "stuck" threshold instead of the
  TMNF-C recipe's 2 cm. Policies learned to dither in place and never got cut off as stuck, which is why A02 seeds 1
  and 2 failed. **With 2 cm both now finish A02:** seed 1 at 2M decisions (19.85 s), seed 2 at 3M (26.31 s). With 1 mm
  they were still stuck below 20% at 14M. **A01 seed 1, which never passed 1711 m in 20M decisions with 1 mm, finished
  at 7M with 2 cm (38.51 s).** So all six seeds (A01 and A02 × 3) have now produced a finishing policy, three of them
  only after the fix. Runs continue to 20M. Earlier results used 1 mm.
- **Not done yet:** anything on the live game, H2 (latency randomization), H3 (sensor-limited students) and H4
  (residuals) on Trackmania.
- **Where to react:** the H1 reading ("nearly lossless" only on forgiving tracks), and whether A01 should be the
  main track for H2, since its policies have delay failures to fix.

## Summary

*Updated after the 20M-decision runs (section "Round 2" below supersedes the 3M numbers where they differ).*

- **Delay tolerance depends on the track, not just the vehicle.** Two A02 policies finish greedily under every gap
  tested, up to 300 ms of action delay (+21–36% race time). The drone's nominal policy crashes 100% at 160 ms
  (Exp 4b). But the two A01 policies are near their margin: 200 ms makes both fail, and even 10 ms sends their single
  greedy run off near the line. So the "nearly lossless" half of H1 holds on a forgiving track and holds only to about
  150 ms (policy 1) or 70 ms (policy 2) on A01.
- **Training is the Trackmania bottleneck, not transfer.** At 3M decisions only 1 of 9 runs ended with a finishing
  policy. A 12x faster trainer (`tm_sim/fast_vec.py`) and 20M decisions got 3 of 6 seeds to a finishing policy
  (A01 seeds 0 and 2, A02 seed 0). The drone learned reliably at 0.55–1.1M steps.
- **A01's wall is a real track feature.** At 1711 m the car leaves an elevated section and falls 55 m. One of the three
  A01 seeds never got past it in 20M decisions.
- **The physics-gap story has three levels.** Drone Δf is large: motor lag explains ~170% of the closed-loop gap
  (Exp 26). Intended Trackmania has Δf ≡ 0. The Windows-on-ARM live game sits in between: small, deterministic and
  nonzero (Prism ignores x87 precision control). That middle level was not in the proposal, and it gives H4 a third
  data point.

## Setup side by side

| | Drone | Trackmania |
| --- | --- | --- |
| Source → target | L2F → PyBullet CF2X | TMNF-C → live TMNF via TMInterface (not yet run) |
| Physics gap Δf | Large: airframe mass/thrust, 55/249 ms motor model | Intended ≡ 0; ARM laptop: small, from x87 rounding (`docs/WINDOWS_ARM_TRACKMANIA_SETUP.md`) |
| Physics tick | 2 ms | 10 ms |
| Policy period | 10 ms (100 Hz CTBR) | 50 ms (5-tick hold, Linesight default) |
| Actions | 4 continuous (collective thrust + body rates) | 12 discrete (4 keys: left/right × gas/brake) |
| Episode length | 3–4 s hover; figure-8 / `ellipse3d` laps | 17–88 s races (340–1770 decisions) |
| Policy input | body-frame state + action buffer | `ObservationBuilder` (61-dim exact) + 8-step commanded history |
| PPO | SB3, 512×n envs, 10 epochs, γ = 0.99 | SB3, 256×12–16 envs, 4 epochs, γ = 0.9995 (TMNF-C's per-tick 0.9999 over 5 ticks) |
| Typical budget to learn | 0.55–1.1M steps (Exp 24) | not reached in 3M decisions (A01); 1 of 3 seeds on A02 |

## Hypothesis by hypothesis

The Trackmania half of each hypothesis is the cross-domain claim from the proposal (`docs/THEORY_AND_HYPOTHESES.md` §3).

| | Drone verdict | Trackmania evidence so far | Status |
| --- | --- | --- | --- |
| **H1** nominal PPO: lossless in TM, degrades on drone | Partly: passes all gates in the target but completes cleanly 0.49 vs 0.65 in the source | Simulated interface gap, 4 policies: A02 (2) finish at every gap up to 300 ms; A01 (2) fail at ≥ 200 ms and are sensitive to jitter and input loss. No live-game rung yet | Track-dependent; live game pending |
| **H2** latency DR helps both, dynamics DR only the drone | Latency DR is the best method without target data (0.80 vs 0.49 clean); dynamics DR "no gain, no harm" | Not run. The nominal A02 policy leaves little headroom (greedy finishes every gap condition) | Open; likely a ceiling effect on A02 |
| **H3** recurrent students recover sensor-limited transfer similarly | Yes after the track-free fix (Exp 21, 23) | Not started. `ObservationBuilder(mode="sensor")` exists | Open |
| **H4** residual fine-tuning; TM residual ≈ 0 | Yes: 1.00 clean in the nominal target | Not run. With intended physics, the residual should be ≈ 0 by construction. The ARM target should give a small nonzero residual, which is a sharper test of the pipeline | Open; ARM target is the new test |

### H1: interface gap alone (TM Exp 2)

Frozen policy `exp1_a02_s0_n12` (A02, lockstep source: greedy finish in 16.94 s, sampled 10/10). There are 8 episodes
per condition. Greedy delay-only rows are deterministic, so each is effectively one trajectory.

| Condition | Greedy finish / race time | Sampled finish / mean race time |
| --- | --- | --- |
| none | 1.00 / 16.94 s | 1.00 / 16.85 s |
| action delay 50 ms | 1.00 / 16.75 s | 1.00 / 17.35 s |
| action delay 100 ms | 1.00 / 17.14 s | 0.88 / 17.11 s |
| action delay 200 ms | 1.00 / 18.00 s | 0.62 / 18.77 s |
| action delay 300 ms | 1.00 / 20.54 s | 0.62 / 24.86 s |
| jitter (50 ms + 30% up to +30 ms) | 1.00 / 16.91 s | 1.00 / 17.16 s |
| input loss 20% | 0.88 / 17.64 s | 1.00 / 18.09 s |
| observation delay 100 ms | 1.00 / 16.98 s | 1.00 / 17.02 s |
| observation dropout 30% (ZOH) | 1.00 / 16.85 s | 1.00 / 16.92 s |
| guessed live-game combination | 1.00 / 16.98 s | 1.00 / 17.06 s |

The drone at comparable delays (both use 10 ms ticks):

| Delay | Drone (Exp 4b) | Trackmania A02 |
| --- | --- | --- |
| 80 ms | a_{t-1} policy: crash 0.67 in source; buffer16: 0.00 | greedy finishes (70 ms: 16.81 s; 100 ms: 17.14 s) |
| 120 ms | a_{t-1}: crash 1.00 in source | greedy finishes (100 ms: 17.14 s; 150 ms: 17.26 s) |
| 160 ms | nominal d=0 student: crash 1.00 | greedy finishes (between the 150 ms 17.26 s and 200 ms 18.00 s rows) |

**Theory check.** Theorem 1.2 scales the delay term by the policy's action change rate E‖a_t − a_{t−1}‖. Prop 2.1
bounds the allowed loop gain by g_crit(d) = 2 sin(π / (2(2d+1))). The Trackmania policy is not smooth: about 30% of its
decisions change the key combination (101 changes in 339 decisions). So its robustness does not come from smooth
actions; it comes from the plant. A car on a track is open-loop stable over a decision period: with no input it keeps
rolling, and the error grows slowly. A quadrotor is open-loop unstable, so a late correction compounds. In Prop 2.1's
terms, the effective loop gain per decision is small for the car, so the same d sits far below g_crit. Delay mostly
hurts the **sampled** policy (finish rate 1.00 → 0.62). Random key flips are only corrected late, the action-chatter
term of Theorem 1.2 in discrete form.

**Caveats.** This is one policy, on the shortest track (851 m), in the source with a simulated interface. A02 seeds 1
and 2 never learned the track, so there is nothing else to evaluate yet. The gap-ladder run on the pilot A01 policy
evaluated a regressed final checkpoint and is marked invalid
(`results/tm_sim/exp2_pilot_INVALID_regressed_final_checkpoint.json`).

### Training reliability (TM Exp 1)

| Run | Recipe | Evals that finished (of 15) | Best finish | End of training (greedy / sampled) |
| --- | --- | --- | --- | --- |
| A01 s0 pilot | v1 | 3 | 38.79 s | 6% / 45% mean progress |
| A01 s1 | v1 | 0 | — (max 77%) | 77% off track / 61% |
| A01 s2 | v1 | 1 | 44.45 s | 78% off track / 75% |
| A01 s0 | v2 (reward norm + lr decay) | 0 | — (max 77%) | 3% / 2% |
| A01 s0 | v2 + snapshot starts | 0 | — (max 76%) | 1% / 1% |
| A01 s1 | v2 + snapshot starts | 0 | — (max 77%) | 62% / 39% |
| A02 s0 | v1 | 4 | 16.73 s | **finish 16.94 s / 10 of 10 finish** |
| A02 s1 | v1 | 0 | — (max 40%) | 26% / 25% |
| A02 s2 | v1 | 0 | — (max 17%) | 11% / 10% |

All runs are 3M decisions (about 12–18 min each on the ARM laptop at about 3.5k decisions/s).

The comparison with the drone:

- **Policies are unstable in the same way the drone's guardrails warn about.** The drone saw PPO stall from scratch
  under a large smoothness penalty (Exp 7b, 2/3 seeds) and fixed it with warm-starts. Trackmania policies reach the
  finish and then lose it: greedy evaluations flip between finishing and stalling. Reward normalization (v2) made this
  worse. Best-checkpoint saving is now standard (`tm_sim/exp1_nominal_ppo.py`).
- **The sticking points are track features, not reward bugs.** TMNF-C's reward is potential-shaped, and failure is
  valued as running out the race budget (`code/external/TMNF-C/src/vec_env.c`). Stopping early therefore earns nothing,
  and the "stuck at 10 m" collapses are PPO instability, not a learned exploit. Every A01 run stalls within ±10 m of
  1711 m.
- **The budget is the likely cause.** TMNF-C's reference runs use about 20M decisions with 256 environments on a GPU
  (its trainer refuses to run without CUDA). That is about 7× our 3M decisions. Drone episodes are short and dense;
  Trackmania credit assignment spans 340–1770 decisions per episode.

## Round 2: 20M-decision runs (fast trainer)

`tm_sim/fast_vec.py` steps TMNF-C's native batched env (64 envs, C threads, native 5-tick hold) and builds
observations with a vectorized copy of `ObservationBuilder`. Test `test_fast_batched_env_matches_per_env_stack` checks
it against the per-env stack through episode ends. PPO runs at about 13.7k decisions/s per run with three in parallel
(about 41k/s total, vs 3.5k/s before). Recipe v1, `n_steps` 128 × 64 envs, minibatch 2048, evaluated every 1M.

| Run | First finishing evaluation | Best greedy | End |
| --- | --- | --- | --- |
| A01 s0 | 11M | 24.99 s (19M) | finished every evaluation from 11M to 19M; the final policy's greedy run stuck at 95%, sampled 10/10 finish |
| A01 s1 | never | 78% | stalls at 1719–1736 m at every evaluation from 3M to 20M |
| A01 s2 | 12M | 24.84 s (20M) | finished every evaluation from 12M to 20M except 17M (98%, timeout); final greedy 24.82 s, sampled 10/10 |
| A02 s0 | 3M | 15.90 s (final) | finished 18 of the last 18 evaluations; sampled 10/10 |
| A02 s1 | never | 8% | stuck at 63–65 m from 9M; stopped at 14M |
| A02 s2 | never | 19% | stopped at 14M |

Batch 2 (A01 s2, A02 s1, A02 s2) was stopped at 12M decisions by Claude Code's memory-pressure guard: Windows ran low
on memory overall, although WSL itself used about 2 GB. The runs were resumed from their 12M checkpoints
(`exp1 --resume`). Weights and optimizer state were restored, but not RNG state.

**Why A02 seeds 1 and 2 failed: the stuck threshold.** Replaying seed 1, the car sits on the road at 64.5 m at
0–3 km/h, cycling through keys until the 34 s race budget runs out. Our env inherited `TmnfVectorEnv`'s default
`stuck_progress_epsilon` of 1 mm of progress per tick; TMNF-C's training recipe uses 2 cm. Dithering moves the car
just over 1 mm per tick, so the episode never ends as "stuck" (500 ticks below the threshold). Failed episodes then
fill the whole budget, and most of the training data is dithering. The option is now exposed
(`--stuck-epsilon`, `make_env(stuck_progress_epsilon=...)`). A02 seeds 1 and 2 are retraining at 0.02. First
evaluation: seed 1 reached 672 m (79%) at 1M decisions, vs 64 m at 14M with 1 mm. **All other results in this doc
used 1 mm**; the successful seeds learned despite it, so their numbers stand, but rerunning the failed seeds with
0.02 is the fair comparison.

**A01's 1711 m wall** (`exp1_a01_s1_n12` replayed): steering right on full gas, the car leaves an elevated section
and flies about 54 m sideways while falling 55 m (y 65 → 10) with no wheels in contact. It ends off track on the
ground below. It is a precision section: getting past it took seed 0 about 9M decisions.

### TM Exp 2 on the 20M policies

Greedy finish and race time (delay-only rows are one deterministic trajectory); sampled finish rate of 8 episodes.

| Condition | A02 s0 (16.22 s) greedy / sampled | A01 s0 (24.99 s) greedy / sampled | A01 s2 (28.07 s) greedy / sampled |
| --- | --- | --- | --- |
| none | 16.22 s / 1.00 | 24.99 s / 0.88 | 28.07 s / 0.38 |
| action delay 10 ms | 16.16 s / 1.00 | fail at 99% / 0.88 | fail at 98% / 0.25 |
| 50 ms | 16.35 s / 1.00 | 25.07 s / 0.75 | 31.76 s / 0.25 |
| 100 ms | 16.55 s / 1.00 | 28.02 s / 0.75 | fail at 81% / 0.38 |
| 150 ms | 18.29 s / 0.62 | 28.09 s / 0.75 | fail at 78% / 0.12 |
| 200 ms | 22.19 s / 1.00 | fail at 86% / 0.25 | fail at 83% / 0.12 |
| 300 ms | 22.11 s / 0.75 | fail at 30% / 0.38 | fail at 78% / 0.00 |
| jitter | 8/8 / 1.00 | 6/8 / 1.00 | 5/8 / 0.12 |
| input loss 20% | 8/8 / 0.88 | 7/8 / 0.88 | 4/8 / 0.25 |
| obs delay 100 ms | 16.42 s / 1.00 | 27.34 s / 1.00 | fail at 90% / 0.12 |
| obs dropout 30% | 8/8 / 1.00 | 7/8 / 1.00 | 6/8 / 0.50 |

The A02 s0 policy here was snapshotted at 10M (`exp1_a02_s0_fast20m_at10M_best.zip`). The A01 s2 column is the
barely-trained 12M checkpoint. The fully trained A01 s2 policy (24.84 s at 20M, `exp2_..._a01_at20M.json`) behaves like
A01 s0:

| Action delay | A01 s0 (24.99 s) | A01 s2 at 20M (24.84 s) greedy / sampled |
| --- | --- | --- |
| 10 ms | fail at 99% | 24.71 s / 1.00 |
| 100 ms | 28.02 s | 27.29 s / 1.00 |
| 150 ms | 28.09 s | 27.79 s / 0.38 |
| 200 ms | fail at 86% | fail at 85% / 0.62 |
| 300 ms | fail at 30% | fail at 83% / 0.00 |
| obs delay 100 ms | 27.34 s | 27.53 s / 0.88 |
| jitter / input loss 20% | 6/8 / 7/8 | 6/8 / 7/8 |

Readings (the s2 at 12M failures at 10 ms and ≥ 100 ms came from under-training):

- **A02 replicates:** a second, faster A02 policy again finishes under every gap. Its time cost above 150 ms is larger
  (+37% at 200 ms vs +6% for the 3M policy), consistent with a faster, higher-gain policy having less delay margin
  (Prop 2.1).
- **A01 does not show the "nearly lossless" behavior beyond 150 ms.** Both fully trained policies finish to 150 ms and
  fail at ≥ 200 ms. A less-trained policy is more fragile: s2 at 12M fails from 100 ms, and s0's greedy run flips
  at 10 ms. Most failures are at 78–99% of the route (the
  exception: A01 s0 at 300 ms fails at 30%), so they likely come from late-track precision sections, not general
  instability.
- **Delay-margin reading:** the car is still stable between decisions, but A01's sections leave little error budget,
  so the effective gain needed is high. In the drone's terms, the track sets g, and g_crit(d) caps the delay. This is
  the clearest place for H2 (latency randomization + action buffer) to show a Trackmania gain.

## What carries over from the drone guardrails

| Drone lesson (AGENTS.md / Exp) | Trackmania implementation | Checked |
| --- | --- | --- |
| Paused lockstep gives a zero gap; the source must use the same hold semantics | `InterfaceGapWrapper` with every gap at zero equals the raw env exactly | Test `test_lockstep_interface_equals_raw_env` |
| Zero-order hold for dropout, never zeros (Lemma 1.1) | Observation dropout repeats the last delivered observation | Test; 30% dropout costs nothing on A02 |
| Action buffer, not just a_{t-1} (Theorem 2.2) | 8-step commanded history | Test; not yet ablated |
| Commanded history beats applied readback as policy input (Exp 29) | History is wrapped outside the interface | Test |
| Delay-aligned residuals, no phantom residual (Theorem 2.5) | Not built yet; the ARM target needs it | — |
| Discrete actions: noise must not corrupt indices | Drone `AsyncWallClockTargetWrapper` corrupted 286/500 ticks; replaced | `code/tmnf/eval_async_wrapper.py` |

## Engineering notes from this round

- Small-batch torch on the Snapdragon X Elite: oneDNN is about 5× slower than the native kernels, and extra threads
  are slower still. Use one thread with oneDNN off (`tm_sim/common.setup_torch`). This took training from about 1.2k
  to 3.5k decisions/s.
- Each TMNF-C env is about 78 MB resident. SB3's `SubprocVecEnv` adds about 290 MB of torch per worker, so the
  torch-free workers in `tm_sim/vec.py` cut a 16-env run from about 5.9 GB to about 1.4 GB (WSL has 7.7 GB).
- Snapshot restore is exact (test `test_snapshot_restore_is_exact`). It raised training return on A01 but not greedy
  progress at 3M decisions.

## Next

1. **Finish the 2 cm stuck-rule runs** (A02 s1–2, in progress). If they learn, make 0.02 the training default and
   rerun A01 s1, which never passed 1711 m.
2. **H2 on A01:** train with latency randomization (0–300 ms) plus the action buffer. The fast trainer needs per-tick
   delay support for this (vectorize `InterfaceGapWrapper`). Compare at ≥ 100 ms, where the nominal A01 policies fail.
3. **Live-game rungs.** Build a `CarState` from TMInterface, then compare paused lockstep (rung a) and real time (rung
   c) on the ARM laptop. Separately, measure the size of the ARM physics divergence over a trajectory. So far it is
   only known to start at tick 1.
4. **H3 and H4** on Trackmania once nominal training is reliable.
