# Trackmania Round 3: Results for the Next-Steps Recommendations

As of 2026-11-30. This reports the items of `docs/TRACKMANIA_NEXT_STEPS.md` that are finished. Scripts are in `tm_sim/`,
results in `results/tm_sim/`. Items 1–5 are source-side (TMNF-C with a simulated interface). Items 6–8 use the live
game on the Windows-on-ARM laptop.

## Summary for the group

- **Same delay grid, two platforms (item 1).** Policies trained at 0 ms on the drone finish 0.33 at 100 ms and 0.00 from
  120 ms in its source, where the car finishes 0.84 and 0.67 (150 ms). With latency DR the car holds 0.87 at 300 ms.
  The drone's DR student (0–160 ms) reaches 0 at 140 ms, and a drone student trained on the car's 0–300 ms range
  cannot fly even at 0 ms. The delay a policy can tolerate, or learn to tolerate, is a property of the plant.

- **H2 works on Trackmania (A01).** Training with an action delay drawn per episode from 0–300 ms, plus the 8-step
  commanded history, keeps the finish rate at 0.87–1.00 from 100 to 300 ms. The nominal policies fall to 0.17 at 300 ms,
  and the CIs separate from 150 ms on. The price is at 0 ms: finish 0.92 vs 0.98 (CIs overlap) and races about 6%
  slower. That is the same conservatism as the drone's Exp 4b.
- **The H1 track contrast was noise.** With 30 episodes per policy and CIs, A01 and A02 lose the same amount up to
  200 ms (both 0.84 at 100 ms). They separate only at 300 ms: A01 0.17 [0.00, 0.32] vs A02 0.73 [0.60, 0.87]. The earlier
  "A01 0.92 vs A02 0.81 at 100 ms" came from 8 episodes and a mixed set of policies.
- **"Nearly lossless to 100 ms" no longer holds.** With all six policies on one recipe and 30 episodes per cell, the
  finish rate at 100 ms is 0.84 on both tracks, mostly from one weak seed per track. Race time rises by under 10% up
  to 100 ms.
- **The ARM physics gap is small and grows with contact.** The live game on this laptop matches TMNF-C bit for bit
  for the first 2–3 s of a drive. On a smooth drive the position error stays under 9 cm over 12 s. After a wall contact
  it passes 1 m within 2 s of the contact and reaches 37 m. The drone's L2F → PyBullet gap is 0.83 m at 1 s.
- **A trained policy finishes the live game.** The A02 policy (15.84 s in TMNF-C) finishes the real game in 15.85 s
  in paused lockstep and 15.90 s in real time. The measured live action delay is about 10 ms. The observation comes
  from game state through TMNF-C's own route tracker, and matches TMNF-C within 2e-5 on a real game capture.

## Item 1: drone and Trackmania on the same delay grid

`real_sim/exp4c_delay_grid_vs_tm.py` re-runs the Exp 4b drone students (DAgger in L2F, 3 seeds, 6 episodes per seed and
cell, 2 laps of the figure-8) on the Trackmania delay grid; both platforms use 10 ms ticks. Finish rate = 1 − crash
rate, so it reads like the Trackmania finish rate. The like-for-like drone policy for our nominal Trackmania policies is
`nominal_d0_buffer16`: trained at d = 0 with an action buffer. The fixed-d `buffer16` the next-steps doc named was
trained at each test delay. Where the grids overlap (0, 40, 80, 120, 160 ms), the results reproduce Exp 4b on this
laptop's Linux build of the drone simulators.

| Finish rate, source simulator | 0 ms | 60 ms | 80 ms | 100 ms | 120 ms | 140 ms | 160 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Drone, trained at d = 0 (buffer 16) | 1.00 | 1.00 | 0.89 | 0.33 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Drone, DR 0–160 ms (buffer 16) | 1.00 | 0.94 | 0.94 | 0.61 | 0.28 | 0.00 | 0.00 | 0.00 | 0.00 |
| Drone, DR 0–160 ms (a_{t-1} only) | 1.00 | 0.78 | 0.22 | 0.06 | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 |
| Drone, DR 0–300 ms (buffer 32) | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Trackmania A01, trained at d = 0 | 0.98 | | | 0.84 | | 0.67 (150) | | 0.56 | 0.17 |
| Trackmania A01, DR 0–300 ms | 0.92 | | | 1.00 | | 0.99 (150) | | 0.96 | 0.87 |

In the PyBullet target, which has its own motor model, the drone's nominal student flies to 120 ms and fails from
140 ms. The DR-0–160 student flies to 160 ms (0.94) and fails at 200 ms (0.17). Full table:
`results/real_sim/exp4c_delay_grid_vs_tm.json`.

- **The car tolerates about twice the delay before training for it, and learns to tolerate at least 300 ms.** The
  quadrotor's limit is 100–140 ms whether or not it trains for delay. Training on the car's range (0–300 ms) makes
  the drone student fail everywhere, even at 0 ms. In Prop 2.1's terms, the car's effective loop gain per decision is
  small enough that d = 30 ticks is stabilizable, and the quadrotor's is not.
- **Theorem 2.2 on the drone:** with DR, the action buffer beats a_{t-1} (0.94 vs 0.22 at 80 ms). On Trackmania the
  same ablation mainly changes whether latency-DR training succeeds (item 5).
- **Caveats:** the drone students are DAgger students of a geometric expert, not PPO. They have 6 episodes per seed
  and cell, so no CIs. The drone's 0–300 ms student failing means that range is not learnable with this expert and
  budget, not that no controller exists.

## Item 3: one recipe for all six seeds

A01 s0, A01 s2 and A02 s0 were retrained with the 2 cm stuck rule (fast trainer, 20M decisions, recipe v1), so all six
nominal policies now share one recipe (`tm_sim/runs/round3_queue.sh`).

| Run | First finishing evaluation | Evaluations that finished | Best greedy (step) | Sampled finish of best |
| --- | --- | --- | --- | --- |
| A01 s0 | 9M (11M at 1 mm) | 11 / 20 | 25.15 s (20M) | 10 / 10 |
| A01 s2 | 1M (12M at 1 mm) | 14 / 20 | 24.85 s (20M) | 10 / 10 |
| A02 s0 | 2M (3M at 1 mm) | 19 / 20 | 15.84 s (19M) | 10 / 10 |

The final times are about the same as with the 1 mm rule (24.99 s, 24.84 s, 15.90 s); the 2 cm rule mainly makes
learning start earlier.

## Item 2: gap ladder with one policy per seed

`tm_sim/summarize_exp2.py` now uses exactly the six 2 cm policies, three per track (the old set counted A02 seed 0 twice;
it is kept as `results/tm_sim/exp2_summary_mixed_recipes.json`). Sampled finish rate over 8 episodes.

| Condition | A01 finish (mean / worst of 3) | A01 time cost | A02 finish (mean / worst of 3) | A02 time cost |
| --- | --- | --- | --- | --- |
| none | 1.00 / 1.00 | +0% | 1.00 / 1.00 | +0% |
| action delay 50 ms | 1.00 / 1.00 | +2% | 1.00 / 1.00 | +2% |
| 100 ms | 0.75 / 0.38 | +7% | 0.83 / 0.50 | +3% |
| 150 ms | 0.79 / 0.75 | +23% | 0.75 / 0.50 | +14% |
| 200 ms | 0.46 / 0.25 | +41% | 0.71 / 0.50 | +18% |
| 300 ms | 0.25 / 0.00 | +61% | 0.71 / 0.62 | +44% |
| jitter (50 ms + up to 30 ms) | 0.88 / 0.75 | +5% | 0.92 / 0.88 | +3% |
| input loss 20% | 0.79 / 0.62 | +7% | 0.92 / 0.75 | +9% |
| obs delay 100 ms | 0.92 / 0.88 | +7% | 0.79 / 0.38 | +3% |
| obs dropout 30% | 0.92 / 0.75 | +2% | 1.00 / 1.00 | +4% |
| guessed live-game combination | 1.00 / 1.00 | +7% | 0.83 / 0.62 | +2% |

Full table: `results/tm_sim/logs/summarize_exp2.txt`. At 8 episodes per policy these rows are noisy; the cited delay
cells are measured properly in item 4.

## Item 4: the cited delay cells with confidence intervals (TM Exp 3)

`tm_sim/exp3_delay_cells.py`: 30 sampled episodes per policy and delay, 3 seeds, evaluated on the per-env stack with
the lenient 1 mm stuck rule (as in Exp 2 and closer to the live game). Sampled, not greedy: a greedy run is one
deterministic trajectory and flips on small timing changes on A01. 95% CIs are a two-level bootstrap (seeds, then
episodes within seed; `tm_sim/summarize_exp3.py`).

| Finish rate [95% CI] | 0 ms | 100 ms | 150 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- |
| A01 nominal | 0.98 [0.92, 1.00] | 0.84 [0.67, 0.98] | 0.67 [0.46, 0.92] | 0.56 [0.29, 0.86] | 0.17 [0.00, 0.32] |
| A02 nominal | 1.00 [1.00, 1.00] | 0.84 [0.56, 1.00] | 0.76 [0.43, 0.98] | 0.72 [0.53, 0.92] | 0.73 [0.60, 0.87] |

| Race time of finished runs (s) | 0 ms | 100 ms | 150 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- |
| A01 nominal | 26.61 | 28.78 | 32.35 | 37.07 | 46.15 |
| A02 nominal | 17.23 | 18.44 | 19.78 | 20.00 | 25.27 |

Per seed, most of the loss comes from one policy per track: A01 s0 (0.67 at 100 ms) and A02 s0 (0.53 at 100 ms) vs
0.90–1.00 for the others. Seed-to-seed variation is as large as the track difference, which is why the CIs are wide.

## Item 5: H2 on A01 (latency randomization + action history)

`--train-delay-ticks 0 30`: each training episode draws an action delay d ~ U{0..30} ticks (0–300 ms); the policy
sees the 8-step commanded history but not d. Same recipe and budget as the nominal seeds (2 cm, 20M decisions, 3
seeds). The fast trainer gained per-tick delay for this (`tm_sim/fast_vec.py`). Tests check it against
`InterfaceGapWrapper` at 30 and 130 ms, through episode ends inside a hold. Training ran at about 9–11k decisions/s.

| Finish rate [95% CI] | 0 ms | 100 ms | 150 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- |
| A01 nominal | 0.98 [0.92, 1.00] | 0.84 [0.67, 0.98] | 0.67 [0.46, 0.92] | 0.56 [0.29, 0.86] | 0.17 [0.00, 0.32] |
| **A01 latency DR** | 0.92 [0.77, 1.00] | **1.00** [1.00, 1.00] | **0.99** [0.96, 1.00] | **0.96** [0.88, 1.00] | **0.87** [0.76, 0.97] |

| Race time of finished runs (s) [95% CI] | 0 ms | 100 ms | 150 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- |
| A01 nominal | 26.61 [25.15, 29.19] | 28.78 [26.82, 31.11] | 32.35 [30.25, 33.49] | 37.07 [32.82, 39.73] | 46.15 [40.29, 50.86] |
| A01 latency DR | 28.25 [27.69, 28.82] | 27.53 [26.84, 28.18] | 27.41 [26.88, 27.95] | 27.39 [27.21, 27.60] | 28.87 [28.11, 29.86] |

- **Gain:** from 150 ms on, the CIs do not overlap; at 300 ms the finish rate goes from 0.17 to 0.87, and the DR
  policies race at a nearly constant 27.4–28.9 s at every delay, where nominal slows from 26.6 to 46.2 s.
- **Cost at 0 ms:** finish 0.92 vs 0.98 (one DR seed finishes 0.77 at 0 ms, the other two 1.00), and races are 1.6 s
  (6%) slower. The DR policy is tuned for the average delay it trained on, and with no delay it is slightly too early.
  This matches the drone (Exp 4b: latency-randomized students give up some d = 0 performance).
- **Checkpoint choice:** both arms use each run's best checkpoint by greedy race time at 0 ms, which if anything
  favours the nominal arm at 0 ms.
- **Theorem 2.2 ablation** (`_h2dr30_h1`): the same latency DR with only a_{t-1} in the observation, 3 seeds.

  | Finish rate per seed | 0 ms | 100 ms | 150 ms | 200 ms | 300 ms |
  | --- | --- | --- | --- | --- | --- |
  | DR, 8-step history (s0 / s1 / s2) | 1.00 / 0.77 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 0.97 / 1.00 | 1.00 / 0.90 / 0.97 | 0.83 / 0.80 / 0.97 |
  | DR, a_{t-1} only (s0 / s1 / s2) | 0.97 / 0.00 / 0.23 | 1.00 / 0.00 / 0.10 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.03 | 0.87 / 0.00 / 0.00 |

  - With a_{t-1} only, one of three seeds learned the track (s0: best greedy 25.22 s, finish 0.87–1.00 to 300 ms,
    as robust as the history policies). The other two largely failed: s1 never finished a training evaluation, and
    s2's best greedy time is 44.5 s.
  - With the 8-step history, all three seeds learned.
  - Pooled means: 0.29–0.40 for a_{t-1} only vs 0.87–1.00 with the history, with wide CIs (0.29 [0.00, 0.86] at
    300 ms).
  - Reading: on Trackmania the history's effect here is on learning under randomized delay. Without it, the delayed
    effect of past keys is unobservable, which makes the return much noisier to learn from. Once a policy learns, the
    benefit for robustness is not evident (one seed). The drone shows the buffer's benefit as robustness (Exp 4c:
    0.94 vs 0.22 at 80 ms). Three seeds per arm; the learning-failure rate (2 of 3 vs 0 of 3) is suggestive, not
    established.

Drone comparison: the audited report (`docs/FINAL_REPORT_DRAFT.md`) rates the drone's latency-DR benefit as
unresolved. Exp 30 had 0.80 vs 0.49 strict clearance in the nominal target, but the ten-seed Exp 31 gives 0.79 vs
0.64, with a paired interval crossing zero, and the perturbed target reverses. The drone's targets only add 20–30 ms of
delay, though. On Trackmania we test the delay range directly (100–300 ms), where the nominal policy clearly fails,
and there latency DR gives a large, CI-separated gain. So H2's latency half has clear support on Trackmania under
large delays, and remains unresolved on the drone at its small target delays. The dynamics-DR half needs a nonzero
physics gap on Trackmania, which only the ARM live game has.

## Item 7: the ARM physics gap over a trajectory

`tm_sim/analysis/arm_physics_gap.py` replays the two A01 reference drives captured from the live game on this laptop
through TMNF-C, open loop with the same per-tick inputs, from the same start. It reports |p_game − p_TMNF-C|.

| Drive (12–14 s, ~30 km/h mean) | Bit-identical positions until | > 1 mm | > 1 cm | > 10 cm | > 1 m | Max |
| --- | --- | --- | --- | --- | --- | --- |
| mixed (steering, braking, no wall) | ~2 s | 4.6 s | 6.1 s | never | never | 0.09 m |
| wall contact | ~3 s | 3.3 s | 3.4 s | 3.7 s | 5.0 s | 37 m |

For comparison, the drone's open-loop gap (Exp 1, L2F → PyBullet) is 0.21 m at 0.5 s, 0.83 m at 1 s and 4.8 m at 3 s.
Positions agree exactly even though internal wheel state already differs at tick 1 (the earlier finding). Smooth
driving damps the rounding difference; contact amplifies it, as expected of a chaotic collision response. So the ARM
target is a "middle level" of Δf: small during closed-loop driving, but large in any policy that touches walls. For
H4, a residual model on the ARM target has a real but contact-dominated signal to learn.

## Items 6 and 8: a trained policy drives the live game

The A02 s0 policy (2 cm recipe, 15.84 s in TMNF-C) raced the real game on this laptop through TMInterface
(`tm_sim/live_lockstep.py`, launched by `tm_sim/runs/live_rung_a.sh`). The comparison is with the same policy's greedy
run in TMNF-C, results in `results/tm_sim/live_rung_{a,c}_*.json`.

| | TMNF-C | Live, paused lockstep (rung a) | Live, real time (rung c) |
| --- | --- | --- | --- |
| Finished / race time | yes / 15.84 s | yes / 15.85 s | yes / 15.90 s |
| First decision with different keys | — | 15 of 317 | 25 of 317 |
| Position difference at 1 / 2 / 5 / 10 s | — | 0.15 / 0.28 / 0.33 / 2.0 m | 0.33 / 0.86 / 1.6 / 4.7 m |
| Action delay | 0 | 0 (the game waits for each decision) | 1 tick (10 ms) for 310 of 318 decisions, 2–4 ticks for 8 |

- **Rung (a) isolates the ARM physics gap.** The interface is exact, so the only difference from TMNF-C is the game's
  physics under Prism. The rung was run twice with identical results; the run is deterministic. The keys first
  differ after 0.75 s, well before positions diverge in the open-loop replays (2–3 s). The policy reads internal
  wheel state, which already differs at tick 1, and a near-tie between two actions flips. From there the two runs
  take slightly different lines, up to 2.7 m apart, and still finish 10 ms apart. On A02 the closed-loop policy
  absorbs the ARM physics gap almost entirely.
- **Rung (c) measures the live interface gap.**
  - The game ran at 100 Hz wall clock and the policy computed in a worker thread.
  - Measured action delay: one tick for 97% of decisions, at most 4 ticks (40 ms).
  - 389 of about 1,590 ticks started late (WSL scheduling stalls, tick work p99 69 ms) and were caught up, so the
    game clock jitters around wall-clock 100 Hz.
  - Race time cost: 0.06 s (0.4%).
  - On this setup, the real live interface gap is about 10 ms of delay plus some timing jitter. That is far below the
    100–300 ms where TM Exp 3 sees losses.
- **H1 on the live game:** nominal PPO transfers to the live game with no loss on A02 at both rungs, consistent with
  the source-side ladder (lossless at ≤ 50 ms). This is one policy and one run per rung: a demonstration, not a rate.
  Sampled runs, A01 and the DR policies are the natural next runs.

## Item 6: live-game observation from game state

`code/tmnf/live.py` builds the policy observation from TMInterface's `SimStateData`:

- The vehicle block (attitude, velocities, wheels, engine) is read directly from the game state.
- The route block (progress, lateral offset, half-width, centerline lookahead) comes from TMNF-C's own
  `TmnfRace_Reset`/`TmnfRace_Step`, called through ctypes on the game's car transform.

Trigger contacts only gate checkpoints and the finish, which the game reports itself.

Checks:

- `tm_sim/analysis/live_obs_from_capture.py` builds the observation from the bytes of a real game capture over the
  ticks where game and TMNF-C positions are identical. It compares the result with TMNF-C's native observation.
  - The maximum difference over all 61 features is 2e-5 (damper), 1.4e-5 (centerline) and below 5e-6 elsewhere.
  - Progress, lateral offset and half-width are exact.
  - It also confirmed the field mapping: engine rpm is `clamped_rpm`, not `actual_rpm`; wheel speed is
    `real_time_state.field_108`; the quaternion order is the same as TMNF-C's.
- `test_live_route_tracker_matches_native_env`: the tracker reproduces the native race block exactly over a 15 s drive.

The client `tm_sim/live_lockstep.py` and its launcher `tm_sim/runs/live_rung_a.sh` run the same policy greedily in
TMNF-C and then in the live game, paused lockstep by default and real time with `--realtime` (results above).

## Also in this round

- **Merged `codex/report-audit-repairs`** (audited drone report, Exp 31/32, theory repair; no conflicts). Its tests pass
  on Linux too. Note for the report: the audit withdrew the general Theorem 1.2 return-gap bound
  (`docs/THEORY_BOUND_REPAIR.md`). `TRACKMANIA_VS_DRONE.md` cited it in its theory check; that paragraph is now
  marked accordingly.
- **Drone sims on Linux/ARM:** `code/tools/setup_drone_sims_linux.sh` installs l2f, gym-pybullet-drones, PyBullet and
  MuJoCo into a uv venv on this laptop (pinned commits as in `setup_sims.sh`).
- **Operational lessons:**
  - Three fast-trainer runs plus a drone evaluation exceeded WSL's 7.7 GB and the kernel OOM killer stopped a run.
    The drone evaluation leaks a PyBullet client per episode; Exp 4c now closes them.
  - Background jobs in WSL are stopped when no `wsl.exe` client is attached (the distro is shut down), so long runs
    now go through a held session (`tm_sim/runs/round3_all.sh`).
  - Runs resumed from their per-evaluation checkpoints (`--resume`); the laptop also slept for about 10 hours mid-run.

## Not started

- Live rungs on A01, with sampled runs and the DR policies; item 9 (H3, H4) not started.
