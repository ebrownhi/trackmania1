# Trackmania: Recommended Next Steps

As of 2026-11-30, after `bf3e9eb`. This file is a review of `docs/TRACKMANIA_VS_DRONE.md` and `results/tm_sim/`, with a
ranked list of what to do next. Nominal training (TM Exp 1) and the source-side interface gap (TM Exp 2) are done. Nothing
has run on the live game, and H2–H4 have not started on Trackmania.

> **Superseded by `docs/TRACKMANIA_NEXT_STEPS_ROUND4.md`** (after `cc33616`) for what to do next.

## Status (updated 2026-11-30)

Results for finished items are in `docs/TRACKMANIA_ROUND3.md`.

| # | Status |
| --- | --- |
| 1 | Done (Exp 4c): drone trained at d = 0 finishes 0.33 at 100 ms and 0 from 120 ms; Trackmania 0.84 at 100 ms; drone DR cannot learn the car's 0–300 ms range. Correction to the text below: the like-for-like drone policy is `nominal_d0_buffer16`, not the fixed-d `buffer16` |
| 2 | Done |
| 3 | Done (all six seeds at 2 cm; gap ladder rerun) |
| 4 | Done: tracks indistinguishable to 200 ms, separate at 300 ms |
| 5 | Done: latency DR 0.87 vs nominal 0.17 finish at 300 ms; 6% slower at 0 ms. Ablation with a_{t-1} only: 1 of 3 seeds learns (that one is as robust); history matters for learning under DR |
| 6 | Done (A02, one greedy run): live game 15.85 s vs TMNF-C 15.84 s in paused lockstep |
| 7 | Done: bit-identical for 2–3 s; ≤ 9 cm over 12 s without contact; 37 m after a wall contact |
| 8 | Done (A02, one greedy run): 15.90 s in real time; measured action delay 10 ms (max 40 ms) |
| 9 | Not started |
| Housekeeping | `codex/report-audit-repairs` merged; stale `TRACKMANIA_VS_DRONE.md` items marked |

## Summary

Fix two things in the H1 comparison before anything else, because the report's headline rests on it. Then run H2 on A01,
the one Trackmania experiment that can answer a hypothesis in a day. Then run one live-game rung. Leave H3 and H4 as
future work unless time remains. Compute is no longer a constraint (six seeds trained overnight), so renting AWS is only
worth it for an x86 machine to run the live game.

## Ranked actions

| # | Action | Why | Effort | Done when |
| --- | --- | --- | --- | --- |
| 1 | Compare with the drone's buffer policy, not its `a_{t-1}` policy | The headline contrast is not like-for-like (below) | ~1 h, writing plus one drone eval | H1 row cites drone buffer16 vs TM history-8, both as finish rate |
| 2 | Count seeds, not checkpoints | A02 "worst of 4" includes seed 0 twice (3M v1 and 20M) | ~15 min | `summarize_exp2.py` uses 3 seeds per track |
| 3 | Retrain the three 1 mm seeds at 2 cm | A01 s0, A01 s2 and A02 s0 used the old stuck rule; the others used 2 cm | ~40 min of compute | All six policies on one recipe; gap ladder rerun |
| 4 | Bigger evaluation on the cited cells | 8 episodes × 3 policies has no CIs; 0.92 vs 0.81 may be noise | ~1 h of compute | 30 episodes per cell at 0, 100, 150, 200, 300 ms; seed-bootstrap 95% CIs as in drone Exp 30 |
| 5 | **H2 on A01:** latency randomization + action history | Nominal A01 policies fail at 150–300 ms, so there is room to show a gain; A02 has none | ~0.5 day: per-tick delay in `fast_vec.py`, 3 seeds × 20M | DR vs nominal finish rate at 150–300 ms, and cost at 0 ms, with CIs |
| 6 | **Live game, rung (a):** paused lockstep on the ARM laptop | Without it every Trackmania claim is "simulated interface only" | ~1 day: `CarState` from TMInterface, then A02 | Same policy finishes in TMNF-C and in the paused live game; time difference reported |
| 7 | Measure the ARM physics gap over a trajectory | Only known to start at tick 1; sizes the "middle level" of Δf for H4 | ~2 h | Position divergence vs time on one replay, next to drone Exp 1 |
| 8 | Live game, rung (c): real time | Tests the live interface gap itself | after 6 | Same metrics as TM Exp 2 at the measured live latency |
| 9 | H3 (sensor students) and H4 (residuals) | Cross-domain halves of the proposal | multi-day each | Report as future work unless 1–8 finish early |

## Details

### 1. The drone comparison is not like-for-like

`TRACKMANIA_VS_DRONE.md` compares Trackmania policies with an 8-step commanded history against the drone's `a_{t-1}`
policies (Exp 4b: crash 0.67 at 80 ms, 1.00 at 120 ms in the source). The drone's equivalent is the buffer16 policy, which
crashed 0.00 at 80 ms and 0.11 at 120 ms in the source and 0 in the target. Against that baseline both platforms tolerate
delay up to about 120 ms; they separate only at 150–300 ms. The "car keeps rolling, quadrotor diverges" explanation may
still hold, but it needs this baseline. Report both platforms with the same metric (finish rate), and ideally run the drone
buffer policy over the same delay grid (10–300 ms).

### 3–4. One recipe, enough episodes

The fast trainer runs a 20M-decision seed in about 25 minutes, so a uniform rerun is cheap. Evaluate each cited cell with
30 episodes per policy. Greedy runs are deterministic and knife-edge on A01, so either keep the sampled policy or add small
random start perturbations; say which in the doc.

### 5. H2 design

- Train: delay d ~ U{0..30} ticks (0–300 ms) per episode, 8-step commanded history, same 2 cm recipe, 3 seeds, A01.
- Compare against the nominal A01 seeds at 0, 100, 150, 200 and 300 ms.
- Expect a small cost at 0 ms (the drone's Exp 4b conservatism: d = 0 gates 1.00 → 0.73). Report it.
- Optional ablation: history 8 vs `a_{t-1}` only, which tests Theorem 2.2 on Trackmania.

### 6. Live-game rung (a)

Start on A02, which is short and robust. The first check is that `CarState` from TMInterface matches TMNF-C's in paused
lockstep (TMInterface stores rotation as a 3×3 matrix). On the ARM laptop the physics differ slightly (x87 precision under
Prism), so a small time difference is expected. Report it as the ARM physics gap, not an interface gap.

## Housekeeping

- Update the stale middle of `TRACKMANIA_VS_DRONE.md`: the setup table ("not reached in 3M decisions"), the H1 row of the
  hypothesis table ("4 policies"), and "Next" item 1 (done).
- Merge `codex/report-audit-repairs` (revised report draft, audit, post-audit experiments) with this branch before writing
  the report's Trackmania section; neither branch contains the other.
- Run at most two trainings in parallel on the ARM laptop (batch 2 was stopped by memory pressure), or move some to the
  15-CPU Mac, where TMNF-C also builds.

## On renting AWS

Not for compute: the 2 cm fix and the fast trainer made a seed about 25 minutes. Worth it only for a Windows x86 GPU
instance (D3D9 needs a GPU), for two things: an A01 capture that checks TMNF-C replays the real game tick-for-tick, and
live-game rungs with intended physics (Δf ≡ 0). Keep the ARM laptop's small physics gap as a third condition for H4 either
way.
