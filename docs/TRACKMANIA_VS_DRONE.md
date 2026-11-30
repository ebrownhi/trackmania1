# Trackmania vs Drone: First Results Against the Drone-Side Ideas

As of 2026-11-29. Trackmania numbers come from `results/tm_sim/` (scripts in `tm_sim/`, design in
`docs/TRACKMANIA_SIM.md`). Drone numbers come from `docs/REAL_SIM_RESULTS.md` and `docs/WORK_WRITEUP.md`. Trackmania so far is
**source-side only**: TMNF-C with a simulated interface. Nothing has run against the live game yet.

## Summary

- **The car shrugs off interface delay that crashes the drone.** On A02, the one Trackmania policy that learned the
  track still finishes with 300 ms of action delay (16.94 → 20.54 s). The drone's nominal policy crashes 100% at 160 ms
  (Exp 4b). This is the clearest cross-domain contrast so far, and it is what the delay-margin theory predicts for a
  stable plant versus a fast, unstable one. It rests on **one policy on one short track**, so it needs replication.
- **Training is the Trackmania bottleneck, not transfer.** At 3M decisions, 3 of 9 PPO runs finished a lap at one or more
  evaluations, and only 1 (A02 seed 0) ended training with a policy that finishes. The drone learned reliably at
  0.55–1.1M steps. Every A01 run stalls near 1711 m (77%).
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
| **H1** nominal PPO: lossless in TM, degrades on drone | Partly: passes all gates in the target but completes cleanly 0.49 vs 0.65 in the source | A02 seed 0 under a simulated interface gap: no loss up to 50 ms, +1% at 100 ms, +21% race time at 300 ms. No live-game rung yet | Supported on one policy; live game pending |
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

1. **Faster training.** Step TMNF-C's native batched env and vectorize the observation builder and interface wrapper,
   then run 20–30M decisions × 3 seeds per track.
2. **Replicate TM Exp 2** on every policy that finishes, including A01. Then test the H2 latency-DR arm on a delay
   range that actually hurts (≥ 200 ms, sampled policy).
3. **Live-game rungs.** Build a `CarState` from TMInterface, then compare paused lockstep (rung a) and real time (rung
   c) on the ARM laptop. Separately, measure the size of the ARM physics divergence over a trajectory. So far it is
   only known to start at tick 1.
4. **H3 and H4** on Trackmania once nominal training is reliable.
