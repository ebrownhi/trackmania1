# One Method, Two Racing Worlds — Trackmania Section (Draft)

Draft 2026-11-30 for merging into `FINAL_REPORT_DRAFT.md`. It follows that draft's conventions: intervals are over
trained seeds, per-seed values are reported, and claims are scoped to what was measured. Detail and file pointers are
in [TRACKMANIA_ROUND3.md](TRACKMANIA_ROUND3.md); earlier rounds in [TRACKMANIA_VS_DRONE.md](TRACKMANIA_VS_DRONE.md).

## Abstract addition

On the ground-racing side, PPO policies trained in TMNF-C, an open re-implementation of the TrackMania Nations Forever
physics, finish two campaign tracks reliably (six of six seeds). A trained policy finished the live game through
TMInterface:

- in 15.85 s with the game paused per decision, against 15.84 s in TMNF-C;
- in 15.90 s at real-time speed, with a measured action delay of about 10 ms.

In the source with simulated delays, nominal policies lose finish rate beyond 100 ms. Latency randomization during
training holds the finish rate at 0.87–1.00 up to 300 ms, against 0.17 for nominal policies, and costs about 6% race
time at zero delay.

## Setup

| Part | Implementation |
| --- | --- |
| Source | TMNF-C (pinned commit), native batched C env, 100 Hz physics |
| Target | The live game, TrackMania Nations Forever, driven through TMInterface 2 on a Windows-on-ARM laptop (Snapdragon X Elite; the game runs under Prism x86 emulation) |
| Physics gap Δf | Zero by design: TMNF-C replays x86 game captures tick for tick. On this laptop it is small but nonzero, because Prism ignores x87 precision control (measured below) |
| Tracks | A01-Race (2213 m) and A02-Race (851 m), single lap |
| Control | 12 discrete key combinations, held for 5 ticks (50 ms policy period) |
| Observation | 61 features (attitude, body-frame velocities, wheels, engine, route lookahead) plus an 8-step commanded-action history |
| Live observation | The same features from TMInterface game state. The route block comes from TMNF-C's own race tracker called on the game's car transform. It matches TMNF-C within 2e-5 per feature on a recorded game capture |
| Training | SB3 PPO, 64 batched envs, 20M decisions per seed, γ = 0.9995 per decision, stuck rule 2 cm/tick over 5 s; 3 seeds per arm |
| Compute | One ARM laptop, WSL2 (7.7 GB); about 30 min per seed |

## Metrics

The **finish rate** is the fraction of sampled-policy episodes (stochastic actions) that finish the race within its
time budget. Greedy runs are single deterministic trajectories and flip between finishing and failing on small timing
changes, so rates use sampled episodes. **Race time** is the mean over finished episodes, so it is conditional on
finishing. Intervals are 95% two-level bootstrap intervals: resample trained seeds, then episodes within each
resampled seed (10,000 resamples). Each cell has 3 seeds × 30 episodes. More episodes do not substitute for more seeds;
per-seed values are given where one seed dominates.

## Results

**Reliability.** All six nominal seeds finish their track, with 10 of 10 sampled episodes finishing at the best
checkpoint (A01: 24.85–27.2 s; A02: 15.84–19.2 s). Two configuration choices were necessary:

- a stuck threshold of 2 cm/tick. At 1 mm/tick, three of six seeds learned to dither in place and never learned the
  track;
- about 20M decisions. At 3M decisions only one of nine runs finished.

**Delay in the source (H1, H2).** Action delay is applied per 10 ms tick, as in the drone experiments. Finish rate,
mean [95% CI]:

| Policies | 0 ms | 100 ms | 150 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- |
| A01 nominal | 0.98 [0.92, 1.00] | 0.84 [0.67, 0.98] | 0.67 [0.46, 0.92] | 0.56 [0.29, 0.86] | 0.17 [0.00, 0.32] |
| A02 nominal | 1.00 [1.00, 1.00] | 0.84 [0.56, 1.00] | 0.76 [0.43, 0.98] | 0.72 [0.53, 0.92] | 0.73 [0.60, 0.87] |
| A01 latency DR (0–300 ms) | 0.92 [0.77, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.96, 1.00] | 0.96 [0.88, 1.00] | 0.87 [0.76, 0.97] |
| A01 latency DR, a_{t-1} only | 0.40 [0.00, 0.96] | 0.37 [0.00, 1.00] | 0.33 [0.00, 1.00] | 0.34 [0.00, 1.00] | 0.29 [0.00, 0.86] |

- **Nominal policies:**
  - They lose 0.16 of finish rate at 100 ms on both tracks, mostly from one seed per track (0.67 and 0.53; the other
    seeds 0.90–1.00).
  - The tracks are indistinguishable up to 200 ms and separate at 300 ms.
  - Race time rises with delay (A01: 26.6 → 46.2 s at 300 ms).
- **Latency-randomized policies:**
  - They exceed nominal from 150 ms on, with non-overlapping intervals.
  - They race at a nearly constant 27.4–28.9 s across all delays.
  - At 0 ms they are 6% slower (28.25 vs 26.61 s) and finish 0.92 vs 0.98. One seed finishes 0.77 at 0 ms; the
    intervals overlap.
  - Both arms use the checkpoint with the best greedy time at 0 ms.
- **Action history (Theorem 2.2 ablation):**
  - With only a_{t-1} in the observation, one of three latency-DR seeds learned the track. That seed is as robust as
    the history policies: 0.87 at 300 ms.
  - The other two finish 0.00–0.23 at every delay.
  - With the 8-step history all three seeds learned.
  - On Trackmania the history's effect appears in learning under randomized delay, not in robustness once learned.
    Three seeds per arm make this suggestive only.
- **Other interface gaps** (8 episodes per policy, one policy per seed):
  - Observation delay up to 100 ms and observation dropout up to 30% (with zero-order hold) cost at most 0.21 of finish
    rate on either track.
  - 20% input loss costs up to 0.21.

**The ARM physics gap (Δf).** The game's own reference drives on this laptop were replayed through TMNF-C open loop.

- Positions are bit-identical for the first 2–3 s.
- Without wall contact they differ by at most 9 cm over 12 s.
- After a wall contact the difference passes 1 m within 2 s and reaches 37 m.

The drone's L2F → PyBullet gap is 0.83 m after 1 s.

**Live game (H1 in the real target).** The A02 s0 policy, one greedy run per rung:

| | TMNF-C | Live, paused per decision | Live, real time |
| --- | --- | --- | --- |
| Race time | 15.84 s | 15.85 s | 15.90 s |
| First decision with different keys | — | 15 of 317 | 25 of 317 |
| Action delay | 0 | 0 | 10 ms for 97% of decisions, max 40 ms |

The paused run isolates the physics gap: the runs take lines up to 2.7 m apart and still finish 10 ms apart. The
real-time run adds the live interface gap. On this setup that gap is about one tick of delay plus scheduling jitter,
well inside the range the source experiments show to be harmless.

**Drone comparison on a common delay grid.** Exp 4c re-runs the Exp 4b drone students on the Trackmania delay grid. It
reproduces Exp 4b where the grids overlap. The like-for-like drone policy is the student trained at d = 0 with a
16-step action buffer, like our nominal Trackmania policies. Finish rate (1 − crash) in each platform's source
simulator. Drone: 3 DAgger seeds × 6 episodes, no intervals. Trackmania: as above.

| | 0 ms | 80 ms | 100 ms | 120 ms | 140–160 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Drone, trained at d = 0 | 1.00 | 0.89 | 0.33 | 0.00 | 0.00 | 0.00 | 0.00 |
| Drone, latency DR 0–160 ms | 1.00 | 0.94 | 0.61 | 0.28 | 0.00 | 0.00 | 0.00 |
| Drone, latency DR 0–300 ms | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Trackmania A01, trained at d = 0 | 0.98 | | 0.84 | | 0.67 (150) | 0.56 | 0.17 |
| Trackmania A01, latency DR 0–300 ms | 0.92 | | 1.00 | | 0.99 (150) | 0.96 | 0.87 |

- The quadrotor's delay limit is 100–140 ms whether or not it is trained for delay.
- A drone student trained on the car's 0–300 ms range does not learn to fly at all.
- The car tolerates 100 ms with some loss when trained at 0 ms, and 300 ms when trained for it.

This matches the scalar stability analysis (Prop 2.1): the open-loop-stable car has a small loss of margin per tick of
delay, the open-loop-unstable quadrotor a large one. With latency DR, the drone's action buffer beats a_{t-1} (0.94 vs
0.22 finish at 80 ms).

## Findings by hypothesis (Trackmania)

| Prediction | Evidence and supported interpretation |
| --- | --- |
| H1: nominal PPO transfers losslessly on Trackmania | Supported for the live game on this setup: one A02 policy finishes within 0.06 s of its source time, paused and in real time. Under simulated delays it degrades from 100 ms (0.84) and sharply at 300 ms on A01. "Lossless" holds at the live game's ~10 ms delay, not at large delays. One policy and one track live |
| H2: latency DR helps | Supported on A01 in the source: 0.87 vs 0.17 at 300 ms, CI-separated from 150 ms, at a 6% race-time cost at 0 ms. On the drone it is unresolved at its 20–30 ms target delays (Exp 31), and on a common grid it extends the drone's limit only from ~100 to ~120 ms (Exp 4c). Latency DR pays off where the plant can be stabilized at the trained delays and the delay exceeds what the nominal policy tolerates |
| H2: dynamics DR helps the drone only | Not testable with intended physics (Δf ≡ 0). The ARM target has a small nonzero Δf, but the live A02 run shows no loss to recover |
| H3: recurrent students under sensor limits | Not run on Trackmania. `ObservationBuilder(mode="sensor")` exists |
| H4: residual fine-tuning; TM residual ≈ 0 | Not run. The ARM gap measurement predicts a residual that is ≈ 0 in free driving and large after contact |

## Limitations

- **Live evidence:** one policy, one track and one greedy run per rung. It is a demonstration, not a rate. Sampled
  live runs, A01 and the DR policies are the next measurements.
- **Target hardware:** the live target is the game under x86 emulation on ARM, so its physics differ slightly from an
  x86 PC. An x86 capture is needed to confirm that TMNF-C replays the intended game exactly on these tracks. Upstream
  validated A01 with a 1,782-tick replay.
- **Sampling:** three seeds per arm. Seed-to-seed variation is as large as the track effect.
- **Source delays are simulated.** The live real-time delay was measured on one machine; other machines, networked
  setups or vision pipelines would add more.
