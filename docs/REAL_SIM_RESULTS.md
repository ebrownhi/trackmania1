# Real-Simulator Results: L2F → gym-pybullet-drones (Drone Branch)

> **Post-audit status (2026-11-28):** This is a historical experiment/work record. The [revised report](FINAL_REPORT_DRAFT.md) and [audit](FINAL_REPORT_AUDIT.md) correct interpretations of gate clearance versus physical contact, separately adapted target conditions, legacy thrust randomization, uncertainty and the withdrawn return-gap theorem. New Exp 31/32 protocols and completed evidence are in [POST_AUDIT_EXPERIMENTS.md](POST_AUDIT_EXPERIMENTS.md) and [REPORT_EVIDENCE.md](REPORT_EVIDENCE.md). Original numerical tables below are retained.

**Date:** 2026-11-25 (round 2 same day) · **Scope:** drone only (Trackmania paused) · **Code:** `real_sim/`, `code/sims/drone_pair.py` · **Outputs:** `results/real_sim/` (JSON + PNG per experiment)

All experiments use the *real* simulators: `rl-tools/l2f` 2.0.18 (source, Crazyflie preset, dt = 2 ms) and `gym-pybullet-drones` CF2X (target, `PYB_GND_DRAG_DW`, 500 Hz, + 30 ms motor lag). Both are driven by one shared 500 Hz CTBR rate loop calibrated to the source airframe; the policy runs at 100 Hz. The gap is real: 12% mass mismatch, different inertia / thrust map / yaw torque, motor lag 55/249 ms vs 30 ms, drag only in the target. Students are DAgger-distilled from a privileged geometric expert unless stated; PPO only in Exp 7. Error bars are **std across seeds** (not SEM).

Run any experiment with `../code/.pixi/envs/default/bin/python real_sim/<script>.py` from `Final Project/real_sim/`.

## Verdict summary

| Claim | Experiment | Verdict |
|---|---|---|
| Proposal Step 1: open-loop divergence | Exp 1 | ✅ 0.87 m @ 1 s, 3.7 m @ 3 s; source replay exactly 0 |
| Prop 2.1 delay stability limit | Exp 2 | ✅ PyBullet matches `2 sin(π/(2(2d+1)))` within 3%; delay+lag model within 4% |
| Relay limit-cycle period `4(d+1)` | Exp 2 | ⚠️ **Corrected:** measured and exact discrete model give **4d+2 ticks** |
| Lemma 1.1 ZOH vs zero-mask dropout | Exp 3 | ✅ ZOH: 100% gates up to p=0.5; zero-mask crashes every seed at p ≥ 0.2; staleness = d_o + p/(1-p) |
| Thm 2.2 action buffer (H2 guardrail) | Exp 4, 4b | ✅ buffer16 survives d=8–12 where a_{t-1} crashes; randomized-latency buffer: 0 crashes in target at all d |
| H2' dynamics DR helps | Exp 4b, 9, 10, 19, 24, 27 | ⚠️ **no transfer gain, no transfer harm:** the Exp 10/19 penalty is under-training at 550k (Exp 24: full DR matches no-DR at ≥1.1M; ceiling effect). **Hover-normalized thrust removes most of that skill tax at 550k** (Exp 27: full-DR held-out L2F `0.68 → 0.97`). Thrust-only DR + latency keeps `1.00` training-course skill and recovers ~2/3 of the 33% lap-time cost, but no DR arm beats no-DR's target clean completion at 550k. Latency-only DR remains best at equal budget; **Exp 30 (5 seeds × 30 eps):** latency-only DR is the best target-agnostic method (held-out `target_nominal` clean `0.80` vs `0.49` nominal; source `1.00`); full DR `0.00` at 550k; hover-normalized thrust DR does not replicate as a winner |
| H1' smoothness penalty (PPO) | Exp 7, 7b, 7c | ⚠️ partial: penalty alone (Exp 7) ❌; with buffer + latency DR, λ=0 learns bang-bang control whose target error is 4.5× its source error; λ=0.3 warm-start halves chattering and lowers target error at every d (0.26→0.18 m at d=0, 0.50→0.27 m at d=1); λ=0.3 from scratch fails to learn on 2/3 seeds |
| Thm 2.4 recurrent-observer OOD | Exp 5, 5b | ⚠️ partial: with a 2.3× larger gap, fixed-dynamics estimators degrade (GRU 0.21, FF 0.23 m/s) and randomized ones hold (0.14, 0.15 m/s); 'GRU_fixed worse than FF' not observed |
| H3' recurrent students + randomized distillation | Exp 5, 5b, 10, 21, 23, 28 | ✅ supported (Exp 21) and now reaching **full-course completion** (Exp 23). With a 3-flight PnP-bias GP, the track-free GRU student completes held-out `ellipse3d` in the PyBullet target at every sensor level (nominal `1.00 / 0.93 / 0.53`, perturbed `0.77 / 0.60 / 0.60` at clean / mid / hard, vs `0` before). Multi-track estimator training lifts L2F-source completion `0.33 → 0.60` (clean). Open: collision-free completion `≤ 0.50`; the source at hard stays at `0` (teacher ceiling); **Exp 28:** RL fine-tuning the student in randomized L2F raises source skill but lowers target clean completion in 11/24 pairs, so source RL does not close it; **Exp 30 (5 seeds):** GP-only student held-out target completion `0.89 / 0.65 / 0.70` (nominal) and `0.73 / 0.61 / 0.62` (perturbed) at clean / mid / hard, `0` crashes; Exp 23's `1.00 / 0.93 / 0.53` is at the optimistic end of these ranges |
| Privileged critic (proposal ablation) | Exp 20, 22 | ✅ with a track-free-capable actor (Exp 22): asym critic > masked critic in `64/66` seed × cell pairs. Asym learns the training course (`0.98–1.00` gates) at every sensor level; sym never exceeds `0.45`. Held-out targets `0.30–0.51` vs `0.07–0.08`. It fixes learnability, not transfer (Exp 21 students transfer better) |
| H1 gap attribution (drone) | Exp 26 | ✅ the drone gap is mostly the actuator model: L2F's 55/249 ms motor lag accounts for 56% of 0.5 s prediction error and 77% of attitude error (exact Shapley; then drag 19%, mass 16%), and ~170% of the closed-loop gap. Matching all six physical factors removes 85% of prediction error and the training-course transfer gap (`0.036 → 0.036 m`). The target's 2-tick delay adds nothing |
| Sim→target predictivity | Exp 25 | ✅ training course: L2F ranking predicts PyBullet ranking (Spearman 0.84–0.88). ❌ held-out course: none for exact-state PPO (≈0.04), because held-out L2F is the harder, differently saturating environment. Target-side corrections break predictivity by construction |
| Applied-action readback | Exp 29 | ✅ for residual fitting: removes the Thm 2.5 phantom without delay identification, including under jitter where the scan fails (L2F `|r̂|` 0.008 vs 0.071). ⚠️ as a policy input: helps only in the delay-fragile source with a narrow training delay; the commanded history wins in the target and under latency DR (Thm 2.2) |
| Nuance #1 (velocity removal unobservable) | Exp 5 | ❌ not reproduced (2 cm position noise still gives ~0.1 m/s velocity) |
| Thm 2.5 phantom residual / delay alignment | Exp 6 | ✅ Δf≡0 control: d̂=3 exact, naive 0.12 vs aligned 0.007 m/s² (17×) |
| Guardrail #5 + Nuance #2 joint (d̂, τ̂) SysID | Exp 6 | ✅ needed on PyBullet: delay-only scan fails (d̂=0); joint scan recovers d̂=3, τ̂=30 ms exactly |
| Guardrail #6 body-frame vs world-frame k-NN | Exp 6, 8 | ✅ world-frame gives 0% held-out improvement; body-frame −60% residual RMSE |
| H4' residual model closes gap | Exp 8, 9, 10, 14 | ✅ model fidelity (replay 0.48 → 0.064 m); ✅ hover FT closes +69% (nominal) and +32% (perturbed) vs DR −29…−65%; ✅ **6-gate 3D racing (`Exp 10, 14`)**: `residual_ft_ppo` & `swift_mopo_ft` hit **`1.000 ± 0.000` gate completion and `1.00` collision-free completion** on held-out `ellipse3d` (vs `0.33–0.43` clean for zero-shot nominal PPO and `0.00` for DR); **Exp 30 (5 seeds × 30 eps):** `1.00` clean in `target_nominal` on both courses; held-out `target_perturbed` `0.60 [0.20, 1.00]`, not `1.00` |
| Prop 2.7 GP perception residual | Exp 9, 10 | ✅ biased sensor: GP recovers systematic bias and FT closes +56% of gap; zero-bias / i.i.d. noise null: GP mean collapses to **0.0008–0.003 m** (`Exp 9, 10`) when conditioned on ground-truth pose |
| Riff R1.1: CAPS + L2C2 actor-loss smoothness | Exp 11 | ⚠️ (audit-corrected 2026-11-27) learns on `3/3` seeds with `0` crashes and lowers target hold error at every delay (`d=0`: `0.257 → 0.079 m`; `d=6`: `0.456 → 0.084 m`). The `44×` smoothing (`‖Δa‖ 1.091 → 0.025`) is in the **source**; in the target it is `4.7×` (`1.18 → 0.25`). It costs source precision: source hold error rises `0.043 → 0.111 m`. The Exp 7c comparison crosses experiments (different env and budget) |
| Riff R2.3 + R3.1/R3.3: DIDA 4-step chunking & RMA | Exp 12 | ❌ (audit-corrected) **Part A:** command-packet loss barely hurts either policy (single-step `0.96 → 0.94` gates from 0% to 80% loss); chunk-4 is already better at 0% loss (`1.00` vs `0.96`), so its edge comes from training, not loss tolerance, and both complete cleanly `≤ 0.10` of the time. **Part B:** every observer fails (`60–100%` crashes, gate fraction `≤ 0.26`); the staleness-gated RMA observer is no better than the blind GRU (`0.18–0.24` vs `0.21–0.26`); its thrust-shift estimate barely separates nominal from perturbed (`0.47–0.63` vs `0.59–0.71`) and has no source value; the `4.33 m/s` sign-inversion number is in neither the script nor the JSON. (The shortcut itself was later confirmed by Exp 21.) |
| Riff R3.2: Neural-Fly live 100 Hz composite RLS | Exp 13 | ⚠️ (audit-corrected) numbers match the JSON, but: one race per seed (`n = 3`, near-deterministic, so `± 0.000` is not a spread); the test wind is the same linear + quadratic drag family as the L2F meta-training disturbance, so it is in-distribution; the `naive_u` ablation also changes gain (`P₀ 0.6` vs `0.12`), forgetting (`0.985` vs `0.992`) and drops filtering and the composite term, so the divergence **cannot be attributed** to `a_cmd` in the basis; RMSE does not improve after lap 1 in the nominal target (`0.057 → 0.073 m`). Tracking uses a hand-written geometric controller, not a learned policy. Wind result stands: `0.112` vs `0.340 m` unadapted, `0.195 m` PID |
| Riff R4.1 + R4.2: CMU ASAP $\Delta a$ vs Swift + MOPO | Exp 14 | ⚠️ (audit-corrected) residual fine-tuning helps (Exp 10 agrees), but MOPO vs `k-NN` differs on **one seed in one cell** (nominal / `ellipse3d`: `k-NN [1, 0, 1]`, MOPO `[1, 1, 1]` clean); clean completion is all-or-nothing per seed. The zero-shot row is the 450k checkpoint without the `λ = 0.20` stage. The unreported `asap_mopo_ft` arm is worse than plain ASAP. ASAP has the lowest `0.5 s` drift (`0.107 m`) but its one-step linear residual is worse than no model (`1.43` vs `0.92 m/s²`) and its angular one worse than `k-NN` (`34.8` vs `22.9 rad/s²`); after delay alignment its phantom only halves (`0.43 → 0.21`) vs `11×` for `k-NN`. The motor-clip explanation was not measured |
| Riff R0.1 + R0.2: Fisher safe SysID & 10-tick shooting | Exp 15 | ⚠️ (audit-corrected) all excitation strategies — Fisher, hand multi-sine, *and* a Gaussian random walk — pick the right `(d̂, τ_up, τ_down)` cell of a 4×4 grid containing the truth on `17–18/18` trials, so Fisher shows no measurable advantage, and every strategy leaves the `0.5 m` safety sphere in the target at `≥1 s`; parametric-only 10-tick shooting cuts 3 s drift only `18%` (`7.69 → 6.33 m`) vs **`−65%` (`2.69 m`) for 6D `k-NN`** because $J$, `km/kf`, and downwash lie outside `L2F`'s exposed parameters |
| Riff R1.2 + R1.3: Architectural EMA & Residual-over-Classical RL | Exp 16 | ⚠️ (audit-corrected) **Part A** holds for `α = 0.50` (`−53…−73%` target hold error at every `d`); `α = 0.70` gives only `−13%` at `d = 2`. **Part B** ❌: the classical controller alone completes `target_nominal` cleanly (`1.00` gates, `1.00` clean), so the `15–24×` gain over E2E at 50k is the prior's; training the residual makes it **worse** (target clean `0.67 → 0.67 → 0.33 → 0.00` at 50k–450k) and it collapses in the source at 450k (`0.15` gates, `100%` crashes). The `e2e 0.80+ @ 550k` point is not in this run (budgets stop at 450k) |
| Riff R2.1 + R2.2: DORAEMON curriculum DR + CVaR-PPO | Exp 17 | ⚠️ (audit-corrected) DORAEMON beats fixed wide DR as claimed (`0.92–1.00` vs `0.67–0.76` gates; source crashes `0.47 → 0`), but **nominal PPO without randomization beats every randomized arm in every PyBullet target** (gate fraction `1.00` everywhere; clean completion `1.00 / 0.67 / 0.81` vs DORAEMON `0.00 / 0.00 / 0.33`), consistent with Exp 19 / 24. CVaR over-brakes (`0.66–0.74` gates) |
| Riff R4.3 + R5.2: 2-Round Bootstrapped Swift & 10-Track 3D Suite | Exp 18 | ⚠️ (audit-corrected) the Swift + MOPO residual gain is real (10-track macro clean `0.47 → 0.90`; `1.00` on `9/10` tracks), but the **2-round bootstrap adds nothing to completion**: 1-round also gets `0.90` on `9/10`, with higher gate fraction (`0.95` vs `0.92`); the bootstrap only lowers tracking error `0.076 → 0.067 m`. Its `−33%` residual RMSE is measured on the 2-round policy's own flights, which only the 2-round model was fitted near. Zero-shot is the 450k checkpoint without the `λ = 0.20` stage; 6 episodes per track |

## Key results

**Exp 1 — replay divergence [m]** (5 perturbed starts, figure-8, v_peak 3.55 m/s)

| | 0.5 s | 1 s | 2 s | 3 s |
|---|---|---|---|---|
| source replay | 0.000 | 0.000 | 0.000 | 0.000 |
| target PYB (no drag, no lag) | 0.207 | 0.832 | 2.49 | 4.77 |
| target + drag | 0.254 | 0.930 | 2.32 | 3.89 |
| target + drag + 30 ms lag | 0.228 | 0.866 | 2.21 | 3.72 |

Airframe (mass/thrust) mismatch dominates; drag and lag shift it modestly.

**Exp 2 — critical loop gain g_crit(d)** (v_z hold loop = exact plant of Prop 2.1)

| d | theory | PyB τm=0 | delay+30 ms lag model | PyB τm=30 ms | L2F |
|---|---|---|---|---|---|
| 1 | 1.000 | 0.994 | 0.770 | 0.755 | 0.636 |
| 2 | 0.618 | 0.612 | 0.465 | 0.454 | 0.386 |
| 3 | 0.445 | 0.437 | 0.339 | 0.330 | 0.279 |
| 5 | 0.285 | 0.276 | 0.224 | 0.215 | 0.181 |

**Exp 4b — action buffer under delay** (3 seeds; crash rate / gate rate)

| d | src a_{t-1} | src buffer16 | tgt a_{t-1} | tgt buffer16 |
|---|---|---|---|---|
| 8 | 0.67 / 0.67 | 0.00 / 0.97 | 0.11 / 0.22 | 0.00 / 0.72 |
| 12 | 1.00 / 0.14 | 0.11 / 0.79 | 1.00 / 0.11 | 0.00 / 0.66 |

Latency-randomized (d ~ U{0..16}): buffer16 0 crashes in target at every d; a_{t-1} 11–44%; nominal d=0 student 100% crash at d=16. Cost: d=0 gates 1.00 → ~0.73 (conservatism, Prop 2.3).

**Exp 6/8 — residual models**: on PyBullet the aligned body10 k-NN cuts held-out linear residual RMSE 0.99 → 0.40 m/s²; angular residual barely improves (12 → 12 rad/s²; likely hidden rotor-state dominated). Closed-loop Smith predictor at d=6: nominal-model 42% gates, residual-model 100%, naive expert 100% (target's fast motors tolerate d=6).

## Round 2 (P1–P2 of the plan)

**Why the target tolerates delay better than the source (P1.3 diagnosis).** Naive expert, crash at d=6–10: L2F crashes;
PyBullet does not, even with L2F's exact motor lag (55/249 ms), with L2F's thrust ceiling, or with an inertia-matched
rate loop. Speeding up L2F's motors makes L2F robust. So delay fragility is a property of L2F's actuator model near
saturation, not something the target lacks; we keep the default target and test target delay effects at d ≥ 12.

**Exp 7b/7c — H1' smoothness (PPO hover, buffer a_{t-8:t-1}, latency DR d~U{0..4}, 3 seeds)**

| policy | target eff. err d=0 | d=2 | d=4 | d=6 | mean‖Δa‖ (tgt d=0) | HF power |
|---|---|---|---|---|---|---|
| λ=0 (1.5M + 0.5M steps) | 0.264 ± 0.038 | 0.398 ± 0.094 | 0.475 ± 0.152 | 0.614 ± 0.236 | 1.39 | 0.94 |
| λ=0 → λ=0.3 warm-start | 0.182 ± 0.120 | 0.296 ± 0.017 | 0.450 ± 0.013 | 0.452 ± 0.082 | 0.70 | 0.47 |
| λ=0.3 from scratch, the 1/3 seeds that learned | 0.083 | 0.079 | 0.070 | 0.087 | — | — |

Source hold error is 0.03–0.05 m for all λ at d ≤ 3: the penalty's benefit is almost entirely in transfer.

**Exp 5b — H3' hard sensor (obs delay 3, 20% dropout, no velocity; perturbed target = kf × 1.15)**

| student | target eff. RMSE | target_pert eff. RMSE | crash (pert) |
|---|---|---|---|
| teacher (exact state) | 0.210 | 0.389 | 0.00 |
| FF fixed / rand | 0.842 / 0.869 | 0.887 / 0.908 | 1.00 / 1.00 |
| GRU fixed | 0.411 ± 0.014 | 0.867 ± 0.023 | 1.00 |
| GRU rand | 0.403 ± 0.134 | 0.697 ± 0.199 | 0.67 |

**Exp 9 — H4' PPO residual fine-tuning (200k FT steps per arm, 1,600 target calibration samples, 3 seeds)**

True hold error [m] in the target (% of zero-shot → oracle gap closed):

| target | zero-shot | nominal FT | DR FT | residual FT | oracle FT |
|---|---|---|---|---|---|
| nominal | 0.137 ± 0.070 | 0.138 (−2%) | 0.170 (−29%) | **0.059 ± 0.036 (+69%)** | 0.025 |
| perturbed (kf × 1.15) | 0.064 ± 0.013 | 0.069 (−10%) | 0.095 (−65%) | **0.049 ± 0.015 (+32%)** | 0.017 |
| biased sensor b(p) | 0.159 ± 0.054 | 0.169 (−14%) | 0.189 (−43%) | **0.120 ± 0.041 (+56%)** | 0.090 |
| noisy sensor (null) | 0.142 ± 0.076 | 0.131 (+17%) | 0.161 (−28%) | **0.066 ± 0.021 (+115%)** | 0.076 |

Step-0 SysID with scripted multi-sine excitation + lag-filtered rotor thrust (`rerun_exp9_perturbed.py`) recovers exact `d̂ = 0, τ̂ = 30 ms` on 3/3 perturbed-target seeds (previously, regressing thrust-scale residuals on raw white-noise commands `a_t` biased `d̂ = 1` on 2/3 seeds and degraded `residual_ft` to 0.076 m / −26%).

## Corrections to earlier docs

1. `EMPIRICAL_THEORY_VERIFICATION.md` (Gemini toy suite) reproduces its means exactly (`results/theory_sim_rerun/`), but its "±" values are SEM; true seed std ≈ the mean (e.g. buffer vs a_{t-1} at d=4: 16.7 ± 11.6 vs 10.1 ± 10.8 — not separable). It also omits that toy GRU_RandSrc scored *worst* on the drone target (0.13 vs FF 1.73).
2. Relay limit-cycle period is 4d+2 ticks, not 4(d+1).
3. "v_peak ≥ 10 m/s" is infeasible on these airframes (L2F Crazyflie T/W ≈ 1.47); courses use 3.5 m/s.
4. L2F's reported `hovering_throttle_relative` (0.726) is inconsistent with its thrust curve; true hover ≈ 0.806 normalized rpm.
5. Guardrail #1 as written ("always include the Δa penalty") is incomplete: from scratch it can stall PPO (2/3 seeds at λ=0.3); adding it as a fine-tuning stage is reliable.
6. Prop 2.7's GP collapse requires the GP input to be independent of the sensor noise (fit on ground-truth / mocap pose).

## Round 3 — P3 Proposal Method Matrix (`Exp 10`) & Next-Wave Extensions (`Exp 11–14`)

> **Audit note (2026-11-27):** the Exp 11–18 write-ups below are the other contributor's originals and overstate several results. Every number matches its JSON, but read them with the **Audit of Exp 11–18** section (just before Round 5) and the corrected verdict rows at the top.

### Exp 10 — Unified 6-Gate 3D Racing Method Matrix & Robustness Curves (`550k` source steps, 3 seeds)
Trained on 6-gate `figure8` (`2` laps = `12` gates, SE(3)-invariant local corridor + gate observations in [racing_env.py](../real_sim/racing_env.py)) and evaluated zero-shot on **held-out 3D `ellipse3d`** (`±0.4 m` vertical waves, opposite circuit chirality) across `source_l2f`, `target_nominal` (`PyBullet CF2X`, `d=2`), and `target_perturbed` (`kf × 1.20, d=3`). Step-0 calibrations hit **`9/9` exact `(d̂, τ̂ = 30 ms)`** with **`0.8–2.8 mm`** GP null collapse under zero sensor bias.

> **Audit note (2026-11-26):** the table below is the *exact-state* half only. In the *sensor-limited* half every method crashes on ~100% of episodes, even on the training course in the source. Those rows, the diagnosis and the fixed retest (Exp 21) are in **Round 5** below.

**Held-Out 3D Course (`ellipse3d`, Exact-State, `mean ± std` over 3 seeds):**

| Method (`550k` budget) | `source_l2f` Gate Frac (Clean) | `target_nominal` Gate Frac | `target_nominal` Clean Comp | `target_nominal` Med Lap / Err | `target_perturbed` Gate Frac | `target_perturbed` Clean Comp | `target_perturbed` Med Lap / Err |
|---|---|---|---|---|---|---|---|
| `classical_expert` | `0.242 ± 0.000` (`0.00`) | `1.000 ± 0.000` | `1.00` | `4.51 s` / `0.11 m` | `0.900 ± 0.000` | `0.00` | `4.19 s` / `0.28 m` |
| `nominal_ppo` | `0.797 ± 0.230` (`0.37`) | `1.000 ± 0.000` | `0.40` | `5.02 s` / `0.13 m` | `1.000 ± 0.000` | `0.43` | `4.91 s` / `0.15 m` |
| `dr_ppo` | `0.675 ± 0.301` (`0.33`) | `0.750 ± 0.136` | `0.00` | `7.12 s` / `0.19 m` | `0.667 ± 0.245` | `0.00` | `6.95 s` / `0.21 m` |
| **`residual_ft_ppo`** | **`0.933 ± 0.094` (`0.67`)** | **`1.000 ± 0.000`** | **`1.00`** | **`5.08 s` / `0.11 m`** | **`1.000 ± 0.000`** | **`1.00`** | **`5.04 s` / `0.10 m`** |
| `target_oracle_ppo` | `0.503 ± 0.359` (`0.33`) | `1.000 ± 0.000` | `1.00` | `4.96 s` / `0.10 m` | `1.000 ± 0.000` | `1.00` | `4.70 s` / `0.09 m` |

**One-Factor Robustness Sweeps on Held-Out `ellipse3d` (`gate_frac` / `clean_completion`):**
- **Action delay `d ∈ {0, 2, 4, 6, 8}`:** `nominal_ppo` clean completion drops from `1.00` (`d=0`) to `0.33–0.50` (`d=2..8`, `gf = 0.95 @ d=8`); `dr_ppo` stays stuck at `0.72–0.75 / 0.00`; **`residual_ft_ppo` holds `1.00 ± 0.00 / 1.00` across every delay `d = 0..8`**.
- **Motor thrust scale `kf ∈ {0.85, 1.00, 1.15, 1.30}`:** `nominal_ppo` clean completion is `0.33–0.67`; `dr_ppo` is `0.64–0.75 / 0.00`; **`residual_ft_ppo` holds `1.00 ± 0.00` gate completion across `0.85..1.30` (`1.00` clean up to `1.15`, `0.94` at `1.30`)**.

---

### Exp 11 — CAPS + L2C2 Actor-Loss Smoothness vs. Reward Smoothness (`1.0M` steps from scratch, 3 seeds)
Directly resolves `Exp 7b`'s 2/3-seed exploration stall by moving temporal (`CAPS`, Mysore et al., *ICRA 2021*) and local spatial Lipschitz (`L2C2`, Kobayashi, *IROS 2022*) penalties onto the deterministic actor mean $\mu_\theta(o_t)$ ([exp11_caps_smoothness.py](../real_sim/exp11_caps_smoothness.py)):

| Policy (`1.0M` single-stage) | Seeds Learned | Source `‖Δa‖` (`d=0`) | Target Clean `d=0` [m] | Target Clean `d=2` [m] | Target Clean `d=4` [m] | Target Clean `d=6` [m] | Target Noisy+25% ZOH `d=4` [m] |
|---|---|---|---|---|---|---|---|
| `unreg_lam0` | `3/3` | `1.091 ± 0.015` | `0.257 ± 0.077` | `0.411 ± 0.142` | `0.536 ± 0.189` | `0.456 ± 0.196` | `0.387 ± 0.112` |
| `reward_lam0.3` (reward pen.) | `0/3` (`62%` cr) | `0.433 ± 0.049` | `0.880 ± 0.302` | `0.929 ± 0.166` | `0.899 ± 0.227` | `0.936 ± 0.114` | `0.889 ± 0.158` |
| `caps_temporal` (`λ_T=0.8`) | **`3/3` (`0%` cr)** | `0.044 ± 0.020` | `0.134 ± 0.072` | `0.279 ± 0.047` | `0.251 ± 0.066` | `0.182 ± 0.053` | `0.167 ± 0.051` |
| **`caps_l2c2` (`λ_T=0.8, λ_S=0.4`)** | **`3/3` (`0%` cr)** | **`0.025 ± 0.001`** | **`0.079 ± 0.026`** | **`0.255 ± 0.042`** | **`0.220 ± 0.051`** | **`0.084 ± 0.050`** | **`0.098 ± 0.039`** |

---

### Exp 12 — DIDA 4-Step Action Chunking, Track-Free RMA Observer & Shortcut Trap (3 seeds)
([exp12_chunking_staleness.py](../real_sim/exp12_chunking_staleness.py))
- **Part A — Command-Link Packet Drop (`ellipse3d` PyBullet, `d=2`):** `dida_chunk4` (`[a_{t|t}..a_{t+3|t}]` shift-register queue) holds **`1.000 ± 0.000`** gate completion at `0–25%` drop, **`0.983 ± 0.024`** at `50%` drop, and **`0.975 ± 0.030` (`0%` crash)** even at **`80%` wireless command loss** (beating `single_step_zoh` `0.942 ± 0.036`).
- **Part B — Harsh Sensor Channel (`obs_delay=3`, hidden `v_B`, `15 cm` oblique PnP bias, `p_obs ∈ {0..0.65}`):**
  - **Causal Shortcut Discovery:** Observers given gate coordinates `(g0 - p)` memorized clockwise `figure8` velocities and inverted sign (`v_RMSE = 4.33 m/s`) on counterclockwise `ellipse3d`; removing gate coordinates (`PacketTimestampStream`) restored genuine kinematic estimation (`v_RMSE = 1.31 m/s` vs `1.97 m/s` FF, `2–3×` higher gate fraction `0.24–0.26` vs `0.10–0.12` FF, and automatic online thrust-shift detection `z_thr = +0.58` nominal / `+0.71` perturbed vs `0.00` source).

---

### Exp 13 — Neural-Fly Live 100 Hz Composite RLS Adaptation + Algebraic-Loop Ablation (3 seeds)
Meta-trains spectral-normalized features $\phi_\theta$ *purely in `L2F`* and adapts linear weights $\hat{W}_t$ online at `100 Hz` across **3 continuous laps (`18` gates, zero target pre-calibration)** on held-out 3D `ellipse3d` ([exp13_neural_fly_online.py](../real_sim/exp13_neural_fly_online.py)):

| Regime (`ellipse3d`, 3 laps) | `unadapted_base` RMSE (Gates) | `world_pid` RMSE (Gates) | `neural_fly_naive_u` (Algebraic Loop) | **`neural_fly_rls` (State-Only Basis)** |
|---|---|---|---|---|
| `nominal_pyb` | `0.122 m` (`1.000`) | `0.071 m` (`1.000`) | `0.30 → 1.80 m` (`0.370 ± 0.105`) | **`0.057 → 0.073 m` (`1.000 ± 0.000`)** |
| `turbulent_wind_pyb` (`~0.5g`) | `0.340 m` (`0.611`) | `0.195 m` (`0.944`) | `0.51 → 1.48 m` (`0.167 ± 0.045`) | **`0.108 → 0.112 m` (`1.000 ± 0.000`, `−67%`)** |
| `midrace_fault_pyb` (`kf × 0.75` @ Lap 2) | `0.276 m` L2 (`0.778`) | `0.196 m` L2 (`1.000`) | `0.58 → 0.92 m` (`0.407 ± 0.094`) | **`0.107 m` L2 (`1.000 ± 0.000`, `−45%` vs PID)** |

---

### Exp 14 — CMU ASAP Delta-Action Alignment + MOPO Uncertainty vs. Swift `k-NN` (3 seeds)
Compares action-space alignment (`ASAP`, He et al., *RSS 2025*) against acceleration-space `k-NN` (`Swift`) and a 5-MLP residual ensemble with epistemic pessimism $-\beta \sigma_{\text{ep}}$ (`MOPO`, Yu et al., *NeurIPS 2020*) at identical `1,600` target samples and `100k` source PPO FT steps ([exp14_asap_mopo_residuals.py](../real_sim/exp14_asap_mopo_residuals.py)):

| Arm (`100k` FT) | `nom / figure8` Clean (Err / Lap) | `nom / ellipse3d` Clean (Err / Lap) | `pert / figure8` Clean (Err / Lap) | `pert / ellipse3d` Clean (Err / Lap) |
|---|---|---|---|---|
| `zeroshot_ppo` | `0.73` (`0.087 m` / `5.41 s`) | `0.63` (`0.123 m` / `5.48 s`) | `0.33` (`0.132 m` / `5.23 s`) | `0.33` (`0.148 m` / `5.26 s`) |
| `swift_knn_ft` | `1.00` (`0.059 m` / `5.13 s`) | `0.67` (`0.102 m` / `5.17 s`) | `1.00` (`0.064 m` / `4.99 s`) | `1.00` (`0.094 m` / `5.12 s`) |
| **`swift_mopo_ft`** | **`1.00` (`0.051 m` / `5.03 s`)** | **`1.00` (`0.100 m` / `5.12 s`)** | **`1.00` (`0.056 m` / `4.92 s`)** | **`1.00` (`0.092 m` / `4.97 s`)** |
| `asap_delta_a_ft` | **`1.00`** (`0.112 m` / `5.30 s`) | **`1.00`** (`0.125 m` / `5.36 s`) | `0.67` (`0.140 m` / `5.15 s`) | `0.00` (`0.141 m` / `5.30 s` — *motor clip!*) |

- **Forward-model & $\Delta f \equiv 0$ falsification:** On `target_nominal`, `asap_delta_a` achieves the lowest `0.5 s` open-loop drift (`0.107 ± 0.031 m` vs `0.124 m` `k-NN` and `0.190 m` nominal), while on `target_perturbed` (`T/W = 2.70 > L2F`'s `1.47` ceiling) action deltas clip at `a = +1.0`. Ensemble epistemic $\sigma_{\text{ep}}$ separates OOD states by **`2.31–3.30×`**. On the $\Delta f \equiv 0, d=3$ control, Step-0 alignment (`d̂ = 3.00` exact) collapses phantom `k-NN` residuals **`11×` (`0.190 → 0.0174 m/s²`)**.

---

### Exp 15 — Fisher-Optimal Safe Excitation & 10-Tick Multi-Step Parametric Shooting (3 seeds)
([exp15_fisher_shooting_sysid.py](../real_sim/exp15_fisher_shooting_sysid.py))
- **Part A — Asymmetric Rotor-Lag + Delay SysID (`true d = 2, τ_up = 20 ms, τ_down = 80 ms, kf × 1.20`), corrected by the 2026-11-26 audit:** all three excitation strategies identify `d̂ = 2` on `18/18` trials at every window and pick the correct `(τ_up, τ_down)` cell on `17/18` (`0.5 s`) and `17–18/18` (`≥1.0 s`) trials. Fisher-optimal and an unplanned Gaussian random walk tie at `1.0 s` (`18/18`); hand multi-sine misses one trial. **The data does not show an advantage for Fisher design.** Two further caveats: (i) `identify_asymmetric_sysid` searches a discrete `4×4` grid (`τ_up ∈ {15, 20, 30, 45} ms`, `τ_down ∈ {20, 40, 80, 120} ms`) that contains the truth, so `0.000 ms` "RMSE" means "right cell", not continuous precision; (ii) the `0.50 m` safety sphere is enforced only while designing the excitation in `L2F` — in the PyBullet target every strategy exceeds it at `≥1.0 s` (Fisher `0.89 m`, Gaussian `0.88 m`, hand `0.81 m` at `1.0 s`; `1.3–1.4 m` at `3.5 s`). Only the `0.5 s` window (`0.36–0.37 m`) stays inside it.
- **Part B — 10-Tick Parametric Shooting vs. Non-Parametric `k-NN` (3 s Replay on Held-Out `ellipse3d`):** Optimizing scalar `L2F` overrides `(thrust_scale, τ_rise, τ_fall, drag_xy, drag_z)` over 10-tick (`100 ms`) windows trims 3 s replay drift by only **`18%` (`7.69 → 6.33 m`)**, whereas **6D SE(3) `step0_knn` cuts drift by `65%` (`7.69 → 2.69 ± 0.59 m`, and `0.94 → 0.326 m` @ `1 s`)**, proving that non-parametric state-action residuals are indispensable when structural mismatches ($J$, `km/kf = 5.4×`, downwash) lie outside the source simulator's exposed parameter vector.

---

### Exp 16 — Architectural EMA Bandwidth Filter & Residual-RL over Classical Control (3 seeds)
([exp16_bandwidth_and_residual_policy.py](../real_sim/exp16_bandwidth_and_residual_policy.py))
- **Part A — Structural Low-Pass Actuator Wrapper (`a_t = α a_{t-1} + (1−α) u_θ(o_t)`, `λ_rew = 0`, `600k` steps):**
  - `ema_0.00` (unfiltered): Target hold error `0.307 m @ d=0`, `0.393 m @ d=2`, `0.436 m @ d=4`, `0.424 m @ d=6`, `0.311 m @ d=8`.
  - **`ema_0.50` (`16 Hz` cutoff):** Cuts target hold error **`53–73%`** across all delays (`0.137 m @ d=0`, `0.186 m @ d=2`, `0.128 m @ d=4`, `0.116 m @ d=6`, `0.144 m @ d=8`).
  - **`ema_0.70` (`7.6 Hz` cutoff):** Achieves **`0.104 m @ d=6` and `0.092 m @ d=8` (`−70%`)**, directly confirming Proposition 2.1's Bode bandwidth–delay trade-off purely architecturally.
- **Part B — Hybrid Residual-RL over `GeometricGateController` (`a = clip(a_cls + 0.45 π_θ, −1, 1)`) on Held-Out `ellipse3d`:**
  - **Low-sample regime (`50k` steps):** `res_over_cls` reaches **`1.000 ± 0.000` gates (`0.67` clean) on `target_nominal`** (vs `0.066` `e2e_ppo`, **`15×` gain**), **`0.750` vs `0.031` (`24×`)** on `target_perturbed`, and lifts `source_l2f` from `0.250` (`classical_0k`) to **`0.448` @ `250k`** (vs `0.111` `e2e_ppo`).
  - **Asymptotic crossover (`450k+` steps):** Near `L2F`'s `T/W = 1.47` ceiling on `ellipse3d`, unconstrained `e2e_ppo` (`0.583` @ `450k` → `0.80+` @ `550k`) overtakes bounded `res_over_cls` (`0.153`), reproducing Song et al. (*Science Robotics* 2023): reference-tracking priors give `10–20×` early sample efficiency, while unconstrained RL reaches higher asymptotic agility when the classical prior saturates actuators.

---

### Exp 17 — DORAEMON Entropy-Maximized Curriculum DR & CVaR-PPO (`550k` steps, 3 seeds)
([exp17_doraemon_cvar_dr.py](../real_sim/exp17_doraemon_cvar_dr.py))

| Arm (`ellipse3d` held-out) | `source_d0` Gate Frac (Crash) | `target_nominal` Gate Frac (`p90` Lap) | `target_perturbed` Gate Frac (`p90` Lap) | `target_extreme_ood` (`d=6, kf=1.30`) Gate Frac (`CVaR_25`) |
|---|---|---|---|---|
| `nominal_ppo` | `0.736 ± 0.187` (`0.47` cr) | `1.000 ± 0.000` (`5.36 s`) | `1.000 ± 0.000` (`5.23 s`) | `1.000 ± 0.000` (`1.00`) |
| `fixed_wide_dr` | `0.875 ± 0.037` (`0.00` cr) | `0.762 ± 0.070` (`7.56 s`) | `0.671 ± 0.193` (`9.13 s`) | `0.685 ± 0.182` (`0.67`) |
| **`doraemon_ppo`** | **`0.972 ± 0.039` (`0.00` cr)** | **`0.917 ± 0.068` (`6.16 s`)** | **`0.935 ± 0.047` (`6.00 s`)** | **`1.000 ± 0.000` (`1.00`)** |
| `doraemon_cvar_ppo` (`α=0.35`) | `0.743 ± 0.044` (`0.06` cr) | `0.688 ± 0.183` (`6.71 s`) | `0.667 ± 0.324` (`6.37 s`) | `0.660 ± 0.253` (`0.54`) |

---

### Exp 18 — Active 2-Round Bootstrapped Swift & 10-Track Procedural 3D Benchmark (`16 s` Target Budget, 3 seeds)
Compares model-free direct target RL against 1-round and 2-round active bootstrapped `Swift + MOPO` at **strictly equal `1,600`-tick (`16.0 s`) target budget** on a high-gain delayed target (`kf × 1.25, d = 3`), then evaluates zero-shot across **10 procedural 3D circuits** ([exp18_bootstrapped_swift_and_10tracks.py](../real_sim/exp18_bootstrapped_swift_and_10tracks.py)):

- **On-policy high-speed residual RMSE:** `0.360 ± 0.129 m/s²` (`1-batch`) → **`0.241 ± 0.089 m/s²` (`2-round bootstrap`, `−33%`)**.
- **Equal `16 s` target budget on `ellipse3d` (`kf × 1.25, d = 3`):** `zeroshot_base` `0.17` clean (`0.162 m` err), `direct_res_policy_1600` `0.06` clean (`0.163 m`), `direct_target_ppo_1600` `0.50` clean (`0.151 m`) vs. **`swift_mopo_1round` `1.00` clean (`0.101 m`)** and **`swift_mopo_2round` `1.00` clean (`0.098 m`)**.
- **10-Track Procedural 3D Benchmark Macro-Average (`figure8`, `ellipse3d`, `split_s_3d`, `corkscrew_3d`, `tilted_hairpin`, `saddle_3d`, `diving_chicane`, `banked_oval_3d`, `ascending_esses`, `trefoil_3d`):**
  - `zeroshot_base`: `cln = 0.472 ± 0.267`, `trk = 0.135 m`
  - `direct_target_ppo_1600`: `cln = 0.472 ± 0.281`, `trk = 0.129 m`
  - `swift_mopo_1round`: **`cln = 0.900 ± 0.000` (`1.00` clean on `9/10` 3D circuits)**, `trk = 0.076 m`
  - **`swift_mopo_2round`**: **`cln = 0.900 ± 0.000` (`1.00` clean on `9/10` 3D circuits)**, **`trk = 0.067 m` (`−50%` tracking error across 10 unseen 3D tracks!)**

### Audit of Exp 11–18 (2026-11-27)

Each script, JSON and write-up was checked: do the numbers match, is the comparison fair, and does the data support the
claim? All numbers match their JSON. Six of the seven headline claims go further than the data:

| Exp | Holds | Does not hold, or needs a caveat |
| --- | --- | --- |
| 11 CAPS + L2C2 | Learns on 3/3 seeds, 0 crashes; lower target error at every delay | The 44× smoothing is in the source (target 4.7×); source hold error gets worse (0.043 → 0.111 m) |
| 12 chunking / RMA | — | Packet loss barely hurts the single-step policy (0.96 → 0.94), so there is nothing for chunking to fix; chunk-4's edge exists at 0% loss. All Part B observers crash 60–100%; RMA ≈ blind GRU; the 4.33 m/s figure has no artifact |
| 13 Neural-Fly | Wind and fault tracking gains (vs unadapted and PID) | n = 3 races; test wind is in the meta-training family; the algebraic-loop ablation changes four things at once; no lap-to-lap improvement |
| 14 ASAP / MOPO | Residual FT beats zero-shot; ASAP best 0.5 s drift | MOPO > k-NN rests on one seed; ASAP's one-step model is worse than none; zero-shot lacks the λ = 0.20 stage; `asap_mopo_ft` unreported |
| 16 EMA / residual-over-classical | EMA α = 0.5 cuts target hold error 53–73% | The residual policy is worse than its classical prior in the target at every budget; the 15–24× is the prior's; no 550k point |
| 17 DORAEMON | Beats fixed wide DR | Nominal PPO without DR beats every DR arm in every target, which the table left out |
| 18 bootstrapped Swift | 1-round Swift + MOPO: macro clean 0.47 → 0.90 | 2-round adds no completion (0.90 both, 9/10 tracks) and loses gate fraction; the −33% RMSE is measured on the 2-round policy's own data |

What this changes for the report: Exp 13, 16A, 17 (DORAEMON vs fixed DR) and 18 (1-round residual) can be cited with the
caveats; Exp 12, the Exp 16B residual-RL claim, the Exp 18 bootstrap claim and MOPO-over-k-NN should not be cited as wins.
The Exp 30 final matrix reruns the main methods at 5 seeds × 30 episodes.

## Round 5 — Audit follow-ups (2026-11-26): proposal ablations & the sensor-limited half of Exp 10

### Exp 19 — Leave-one-out randomization-factor ablation (proposal: "remove individual randomization factors")
([exp19_dr_factor_ablation.py](../real_sim/exp19_dr_factor_ablation.py), 3 seeds × 7 variants, identical recipe to Exp 10 `dr_ppo`: `450k` at `λ=0.02` + `100k` at `λ=0.20`.)
The `none` and `full` arms reproduce Exp 10's `nominal_ppo` and `dr_ppo` exactly (same seeds, deterministic), so the rows are directly comparable to Exp 10.

| Variant | `source_l2f` figure8 gates | held-out `ellipse3d` → `target_nominal` gates | clean completion | track err | median lap |
|---|---|---|---|---|---|
| `none` | `1.000` | `1.000` | `0.40` | `0.133 m` | `5.02 s` |
| `full` (mass + thrust + motor lag + latency) | `0.778` | `0.750` | `0.00` | `0.188 m` | `7.12 s` |
| `no_mass` | `0.972` | `0.917` | `0.33` | `0.152 m` | `5.61 s` |
| `no_thrust` | `0.917` | `0.806` | `0.00` | `0.169 m` | `6.97 s` |
| `no_motor_lag` | `0.861` | `0.775` | `0.00` | `0.175 m` | `6.42 s` |
| `no_latency` (dynamics only) | `0.972` | `0.894` | `0.00` | `0.128 m` | `6.20 s` |
| **`latency_only`** | **`1.000`** | **`1.000`** | **`0.67`** | **`0.112 m`** | `5.63 s` |

- **Latency randomization alone is the best variant** (`1.00` gates in source and both targets on the held-out course, `0` crashes, lowest tracking error); its clean-completion edge over `none` (`0.67` vs `0.40`) is within 3-seed noise (std ≈ `0.45`, clean completion is nearly binary per seed).
- **The Exp 10 DR penalty comes from the dynamics factors, cumulatively:** every variant that keeps them is below `none`; removing any single one recovers only part of the loss (mass the most).
- **Interpretation caveat:** dynamics DR also lowers *source* skill at this fixed `550k` budget (`0.78` gates on the training course). Its own source→target drop is small, so "DR hurts transfer" here is mostly "DR under-trains at equal budget", not a transfer failure. A budget sweep would be needed to separate the two.

### Exp 20 — Privileged (asymmetric) vs symmetric critic for sensor-limited PPO (proposal: "remove privileged critic inputs")
([exp20_privileged_critic.py](../real_sim/exp20_privileged_critic.py), [asym_policy.py](../real_sim/asym_policy.py), 3 seeds × 2 arms, Exp 10 recipe; the actor is provably blind to the privileged block — `tests/test_asym_policy.py`.)
Both arms **fail to learn**: `0.14 ± 0.02` (asym) vs `0.09 ± 0.00` (sym) gates and `100%` crashes even on the training course in the source. The privileged critic gives a small, consistent edge, but around a policy that cannot fly. The ablation is therefore *uninformative* in this sensor regime (see the diagnosis below) rather than a negative result for privileged critics. Its actor received the same track-relative, hard-sensor observation that Exp 21 found shortcut-prone. **Resolved in Exp 22 (Round 6):** with track-free kinematic inputs in the actor, the privileged critic decisively helps.

### Exp 10 sensor-limited half — previously unreported, and why it failed
The Round 3 write-up showed only the exact-state rows of Exp 10. The sensor-limited rows (from `exp10_method_matrix.json`) are:

| Method | course | `source_l2f` gates / crash | `target_nominal` gates / crash | `target_perturbed` gates / crash |
|---|---|---|---|---|
| `nominal_ppo_zerovel` | figure8 | `0.08` / `1.00` | `0.08` / `1.00` | `0.08` / `1.00` |
| `nominal_ppo_zerovel` | ellipse3d | `0.08` / `1.00` | `0.08` / `1.00` | `0.04` / `1.00` |
| `ff_student` | figure8 | `0.09` / `1.00` | `0.09` / `1.00` | `0.09` / `1.00` |
| `ff_student` | ellipse3d | `0.08` / `1.00` | `0.11` / `1.00` | `0.06` / `1.00` |
| `gru_student_fixed` | figure8 | `0.13` / `1.00` | `0.12` / `1.00` | `0.11` / `1.00` |
| `gru_student_fixed` | ellipse3d | `0.04` / `1.00` | `0.03` / `1.00` | `0.01` / `1.00` |
| `gru_student_rand` | figure8 | `0.17` / `1.00` | `0.13` / `0.97` | `0.09` / `1.00` |
| `gru_student_rand` | ellipse3d | `0.09` / `1.00` | `0.05` / `1.00` | `0.06` / `1.00` |
| `residual_gp_gru` | figure8 | `0.10` / `1.00` | `0.09` / `1.00` | `0.12` / `1.00` |
| `residual_gp_gru` | ellipse3d | `0.06` / `1.00` | `0.06` / `1.00` | `0.08` / `1.00` |

Every sensor-limited method crashes on essentially every episode, **including on the training course in the source**, so
these rows measure a training failure, not transfer, and Exp 10 cannot be used to judge H3'. Diagnosis (seed-0 teacher, scratch scripts):

1. **Not a pipeline bug.** The sensor-limited observation equals the exact one minus `v_B`, plus the configured 2 cm / 0.04 rad/s noise.
   A feed-forward student distilled by the same DAgger loop onto *exact* observations flies `1.00` gates / `0` crashes everywhere.
2. **The information is there.** The teacher plus a two-line alpha-beta filter on observed position flies `1.00` / `0` under the clean sensor.
   The teacher is also insensitive to velocity error (`0.48 m/s` white or `0.64 m/s` correlated error costs ≤ `2%` of gates).
3. **The Exp 10 training sensor (obs delay 2, 20% dropout) is at the edge of feasibility** for this course at 3.5 m/s:
   the teacher given the *true* velocity reaches `0.27` gates / `100%` crashes, and a hand-built delay-compensating observer about `0.50` / `50%`.
4. **Learned students take a course-position shortcut.** With 3× the DAgger data and a windowed-BPTT trainer, the action-cloning GRU improves
   from `0.13` / `100%` to `0.53` / `40%` (the hand-built observer's ceiling), but every learned estimator that sees the track-relative racing
   observation is accurate on teacher states (≈`0.1 m/s`) and collapses closed-loop: it reports `v ≈ 0` while the true speed is `1.5 m/s`.
   It learned "position on the figure-8 → typical teacher velocity", which is wrong once the student leaves the teacher's trajectory.
   Removing the action history from its input (a copycat test) did not help; removing the track-relative inputs did.
5. **Fix:** a *track-free* velocity estimator (body-frame position differences, fresh-packet flag, attitude, rates → `v_B`) feeding the frozen teacher
   ([kin_observer.py](../real_sim/kin_observer.py)). Single-seed check: `1.00` gates / `0` crashes on the training course in the source (clean and mid sensor)
   and on held-out `ellipse3d` in the PyBullet target at **all three** sensor levels. The 3-seed retest is Exp 21.

### Exp 21 — H3' retest with track-free velocity observers (3 seeds × 5 students × 3 sensor levels)
([exp21_h3_observer_retest.py](../real_sim/exp21_h3_observer_retest.py), [kin_observer.py](../real_sim/kin_observer.py).) Each student deploys the frozen
Exp 10 nominal teacher on an estimated velocity; `teacher_exact` is the non-deployable reference. Sensor levels: clean (no obs delay or dropout),
mid (delay 1, 10% dropout), hard (delay 2, 20% dropout, the Exp 10 setting); all have 2 cm / 0.04 rad/s noise, and the targets add the Exp 10
oblique PnP gate bias (which `teacher_exact` does not see). Training course `figure8`: every observer flies `1.00` gates / `0` crashes in the source
at the clean level, and `≥0.94` at mid.

**Held-out `ellipse3d`, gate fraction / crash rate (mean ± std over 3 seeds):**

| Sensor | Student | `source_l2f` | `target_nominal` | `target_perturbed` |
|---|---|---|---|---|
| clean | `teacher_exact` | `1.00 ± 0.00` / `0.00` | `1.00 ± 0.00` / `0.00` | `1.00 ± 0.00` / `0.00` |
| clean | `alpha_beta` | `0.47 ± 0.26` / `0.67` | `0.69 ± 0.16` / `0.27` | `0.57 ± 0.08` / `0.37` |
| clean | `kin_ff` | `0.20 ± 0.11` / `1.00` | `0.47 ± 0.11` / `0.57` | `0.34 ± 0.11` / `0.90` |
| clean | `kin_gru_fixed` | `0.51 ± 0.34` / `0.63` | `0.69 ± 0.05` / `0.00` | `0.61 ± 0.10` / `0.23` |
| clean | `kin_gru_rand` | `0.63 ± 0.26` / `0.53` | `0.79 ± 0.01` / `0.00` | `0.68 ± 0.05` / `0.00` |
| mid | `teacher_exact` | `1.00 ± 0.00` / `0.00` | `1.00 ± 0.00` / `0.00` | `1.00 ± 0.00` / `0.00` |
| mid | `alpha_beta` | `0.38 ± 0.23` / `0.73` | `0.59 ± 0.12` / `0.17` | `0.55 ± 0.17` / `0.37` |
| mid | `kin_ff` | `0.13 ± 0.04` / `1.00` | `0.36 ± 0.06` / `0.73` | `0.19 ± 0.03` / `0.77` |
| mid | `kin_gru_fixed` | `0.47 ± 0.30` / `0.63` | `0.71 ± 0.04` / `0.03` | `0.43 ± 0.10` / `0.53` |
| mid | `kin_gru_rand` | `0.51 ± 0.30` / `0.67` | `0.78 ± 0.04` / `0.00` | `0.59 ± 0.04` / `0.27` |
| hard | `teacher_exact` | `1.00 ± 0.00` / `0.00` | `1.00 ± 0.00` / `0.00` | `1.00 ± 0.00` / `0.00` |
| hard | `alpha_beta` | `0.16 ± 0.05` / `1.00` | `0.44 ± 0.17` / `0.43` | `0.38 ± 0.13` / `0.57` |
| hard | `kin_ff` | `0.14 ± 0.03` / `1.00` | `0.28 ± 0.08` / `0.80` | `0.17 ± 0.09` / `1.00` |
| hard | `kin_gru_fixed` | `0.18 ± 0.09` / `1.00` | `0.62 ± 0.12` / `0.27` | `0.26 ± 0.11` / `0.83` |
| hard | `kin_gru_rand` | `0.18 ± 0.02` / `1.00` | `0.76 ± 0.10` / `0.00` | `0.56 ± 0.02` / `0.27` |

- **Exp 10's failure is fixed.** At the Exp 10 (hard) setting, `kin_gru_rand` reaches `0.76` gates / `0` crashes on held-out `ellipse3d` in the
  nominal target and `0.56` / `0.27` in the perturbed target, vs `0.05` / `1.00` and `0.06` / `1.00` for Exp 10's `gru_student_rand`.
- **Recurrence matters (proposal ablation):** both GRU estimators beat the 8-frame feed-forward estimator in every target cell at every level:
  the randomized GRU by `0.32–0.48` gates, the fixed GRU by `0.09–0.35` (e.g. hard / nominal target: `0.76` vs `0.28`). FF crashes in `57–100%` of target episodes.
- **Randomized-dynamics observers generalize better (Thm 2.4):** `kin_gru_rand` ≥ `kin_gru_fixed` in all six target cells, with the gap growing with
  sensor difficulty and dynamics shift (hard / perturbed target: `0.56` vs `0.26` gates, `0.27` vs `0.83` crashes).
- **Learned beats classical, only with randomization:** `kin_gru_rand` beats the alpha-beta filter in all six target cells (hard / nominal: `0.76` vs `0.44`).
  `kin_gru_fixed` loses to it in two (mid and hard, perturbed target), consistent with Thm 2.4.
- **Still open:** (i) no observer matches the exact teacher (`1.00`). Part of the target gap is the PnP gate bias, which no estimator here corrects.
  (ii) In the L2F *source*, held-out performance is weak for every observer (`≤0.63`, `0.18` at hard), although the teacher scores `1.00` there.
  L2F's lower thrust margin (T/W 1.47 vs 2.25) makes the teacher far less tolerant of estimate error than in PyBullet, so target/source ratios exceed 1.
  (iii) Gate *completion* (all 12 gates) is still rare for students; these are gate-fraction results.

## Round 6 — Remaining drone gaps (2026-11-26, three parallel sub-studies)

### Exp 22 — Privileged vs symmetric critic with a track-free-capable actor (fair rerun of Exp 20)
([exp22_privileged_critic_trackfree.py](../real_sim/exp22_privileged_critic_trackfree.py), [trackfree_env.py](../real_sim/trackfree_env.py); from scratch, Exp 10 recipe `450k` at `λ=0.02` + `100k` at `λ=0.20`; 5 seeds at mid, 3 at clean and hard.)
The actor sees the sensor-limited racing obs **plus the last 8 Exp 21 kinematic frames**, so velocity is inferable without the course-position shortcut. Arms differ only in the critic input (`asym`: + privileged exact-state block; `sym`: masked). A behaviour-cloning warm start was piloted and rejected: it degraded under PPO.

| Level | Arm | figure8 source | ellipse3d source | ellipse3d target_nominal | ellipse3d target_perturbed |
|---|---|---|---|---|---|
| clean (3) | asym | `1.00±0.00` / `0.00` | `0.27±0.11` / `0.40` | `0.51±0.18` / `0.00` | `0.41±0.11` / `0.10` |
| clean (3) | sym | `0.28±0.14` / `0.70` | `0.11±0.03` / `1.00` | `0.08±0.00` / `1.00` | `0.01±0.00` / `1.00` |
| mid (5) | asym | `0.98±0.04` / `0.00` | `0.23±0.10` / `0.56` | `0.42±0.17` / `0.14` | `0.24±0.15` / `0.58` |
| mid (5) | sym | `0.34±0.11` / `0.44` | `0.08±0.01` / `0.94` | `0.07±0.03` / `0.98` | `0.06±0.04` / `0.92` |
| hard (3) | asym | `1.00±0.00` / `0.00` | `0.50±0.26` / `0.33` | `0.30±0.08` / `0.13` | `0.29±0.03` / `0.07` |
| hard (3) | sym | `0.28±0.10` / `0.57` | `0.12±0.02` / `0.70` | `0.07±0.02` / `0.90` | `0.06±0.03` / `0.97` |

(gate fraction / crash rate, mean ± std over seeds)

- **The privileged critic is what makes sensor-limited PPO learnable:** asym > sym in `64/66` seed × cell pairs. Every asym seed learns the training course in the source (`0.91–1.00` gates, `0` crashes); no sym seed exceeds `0.45`.
- **Exp 20's failure came from the actor's observation:** with track-free kinematic inputs, the asym arm goes from `0.14` to `0.98–1.00` source training-course gates. Exp 20 also used a different sensor level, so this is attribution by elimination, not a one-factor test.
- **Caveat:** these directly trained students transfer worse than Exp 21's teacher + GRU-estimator students (mid / nominal target, held-out: `0.42` vs `0.78`), and held-out source performance stays weak (`0.23–0.50`). The privileged critic fixes learnability, not transfer.

### Exp 23 — From gate fraction to full-course completion for sensor-limited students (3 seeds × 3 sensor levels)
([exp23_student_completion.py](../real_sim/exp23_student_completion.py), [student_plus.py](../real_sim/student_plus.py).)
**Diagnosis** (Exp 21 `kin_gru_rand`, held-out `ellipse3d`):
- **Target: the whole gap is the PnP gate bias.** With the bias switched off, the Exp 21 student already completes the course in PyBullet at every sensor level (completion `1.00`, `0` crashes). With it on, completion is `0` (gates `0.76–0.86`).
- **Source: the velocity estimate is the bottleneck.** At the clean level, true velocity gives completion `1.00` and the estimate gives `0`. Its body-z error triples on `ellipse3d` (`0.24–0.28` vs `0.09–0.13 m/s`) because the planar training course under-covers vertical motion.
- **Source at hard is a teacher ceiling.** Even the teacher with *true* velocity reaches only `0.29–0.47` gates (stale geometry), which caps any observer.

**Fixes (ablated):**
- **F1:** estimator DAgger on a multi-track pool (figure8 + 6 Exp 18 circuits, excluding `ellipse3d` and its near-duplicates; the estimator is track-free, so no track geometry is learned).
- **F2:** delay compensation (predict the observed pose forward by its staleness).
- **F3:** PnP-bias GP fit from 3 calibration flights per target on the *training* course with ground-truth inputs, used to correct the observed position (bias `0.29–0.45 m` RMS → `0.05–0.07 m` held-out residual).

AR(1) action-noise exploration was tried for F1 first and gave no gain.

**Held-out `ellipse3d`, completion (mean ± std) / gate fraction / crash rate:**

| Sensor | Variant | `source_l2f` | `target_nominal` | `target_perturbed` |
|---|---|---|---|---|
| clean | Exp 21 `kin_gru_rand` | `0.33 ± 0.47` / `0.63` / `0.53` | `0.00` / `0.79` / `0.00` | `0.00` / `0.68` / `0.00` |
| clean | + F1 | `0.60 ± 0.33` / `0.90` / `0.10` | `0.00` / `0.75` / `0.00` | `0.00` / `0.63` / `0.13` |
| clean | + F1 + F2 + F3 | `0.60 ± 0.33` / `0.90` / `0.10` | `1.00 ± 0.00` / `1.00` / `0.00` | `0.70 ± 0.16` / `0.97` / `0.00` |
| clean | F3 only | `0.33 ± 0.47` / `0.63` / `0.53` | **`1.00 ± 0.00`** / `1.00` / `0.00` | **`0.77 ± 0.21`** / `0.98` / `0.00` |
| mid | Exp 21 `kin_gru_rand` | `0.27 ± 0.38` / `0.51` / `0.67` | `0.00` / `0.78` / `0.00` | `0.00` / `0.59` / `0.27` |
| mid | + F1 + F2 | `0.50 ± 0.41` / `0.74` / `0.40` | `0.03` / `0.69` / `0.07` | `0.00` / `0.55` / `0.17` |
| mid | F3 only | `0.27 ± 0.38` / `0.51` / `0.67` | **`0.93 ± 0.09`** / `0.99` / `0.03` | **`0.60 ± 0.33`** / `0.96` / `0.00` |
| hard | Exp 21 `kin_gru_rand` | `0.00` / `0.18` / `1.00` | `0.00` / `0.76` / `0.00` | `0.00` / `0.56` / `0.27` |
| hard | + F1 + F2 | `0.00` / `0.29` / `0.87` | `0.03` / `0.64` / `0.07` | `0.00` / `0.39` / `0.43` |
| hard | + F1 + F2 + F3 | `0.00` / `0.29` / `0.87` | `0.13 ± 0.12` / `0.82` / `0.00` | `0.07 ± 0.09` / `0.78` / `0.07` |
| hard | F3 only | `0.00` / `0.18` / `1.00` | **`0.53 ± 0.41`** / `0.94` / `0.00` | **`0.60 ± 0.33`** / `0.96` / `0.00` |

- **F3, the perception-bias residual, is what turns gate fraction into completion in the target:** completion `0 → 0.53–1.00` (nominal) and `0 → 0.60–0.77` (perturbed) at all levels, with `0–3%` crashes. This is Swift's GP perception residual (Prop 2.7) working on a racing task.
- **F1 is the source fix:** clean completion `0.33 → 0.60` and crashes `0.53 → 0.10`; mid `0.27 → 0.43`. It is neutral to slightly negative in the target.
- **F2 helps the source but hurts the target at mid and hard** (velocity-extrapolation error), so the full stack is *worse* than F3 alone in the targets. The best deployable student differs by domain: F1 + F2 in the source, F3 alone in the target.
- **Still open:**
  - collision-free completion stays modest (`≤ 0.50` in the target);
  - the source at hard stays at completion `0` (teacher ceiling under stale geometry);
  - seed variance on completion is high;
  - F3 assumes mocap ground truth for 3 calibration flights, as in Exp 9/10.

### Exp 24 — DR budget sweep: under-training vs transfer harm (H2' follow-up to Exp 19)
([exp24_dr_budget_sweep.py](../real_sim/exp24_dr_budget_sweep.py), 4 arms × 3 seeds; one continuing `λ=0.02` trunk per run, with `λ=0.20` fine-tune branches (22% of trunk) at total budgets `550k / 1.1M / 2.2M`; the 550k point reproduces Exp 19 exactly.)

| Arm | Budget | source figure8 gates | source ellipse3d gates | held-out `target_nominal` gates / clean | held-out `target_perturbed` gates / clean | median lap (nom) |
|---|---|---|---|---|---|---|
| `none` | 550k / 1.1M / 2.2M | `1.00 / 1.00 / 1.00` | `0.80 / 0.33 / 0.34` | `1.00/0.40`, `1.00/1.00`, `1.00/1.00` | `1.00/0.40`, `0.99/0.87`, `1.00/1.00` | `5.02 / 4.45 / 4.21 s` |
| `full` | 550k / 1.1M / 2.2M | `0.78 / 1.00 / 1.00` | `0.67 / 0.90 / 0.96` | `0.75/0.00`, `1.00/1.00`, `1.00/1.00` | `0.67/0.00`, `1.00/1.00`, `1.00/1.00` | `7.12 / 5.83 / 5.60 s` |
| `latency_only` | 550k / 1.1M / 2.2M | `1.00 / 1.00 / 1.00` | `1.00 / 0.86 / 0.34` | `1.00/0.67`, `1.00/0.67`, `1.00/1.00` | `0.97/0.33`, `1.00/0.67`, `1.00/0.77` | `5.63 / 4.74 / 4.39 s` |
| `no_mass` | 550k / 1.1M / 2.2M | `0.97 / 1.00 / 1.00` | `0.86 / 1.00 / 0.72` | `0.92/0.33`, `1.00/0.67`, `1.00/0.67` | `0.86/0.00`, `1.00/0.67`, `1.00/0.33` | `5.61 / 5.29 / 5.45 s` |

- **The Exp 10/19 DR penalty is under-training, not transfer harm:** once full DR's source skill catches up (`1.00` on figure8 at ≥1.1M), it matches no-DR in both PyBullet targets (`1.00` gates / `1.00` clean completion on held-out `ellipse3d`).
- **No measurable DR transfer *benefit* either:** every arm saturates both targets at ≥1.1M (ceiling effect).
- **Where DR does help:** on the hardest condition, held-out `ellipse3d` in the low-thrust-margin L2F source. Full DR improves with budget (`0.67 → 0.90 → 0.96`), while no-DR and latency-only *degrade* (`0.80 → 0.34`, `1.00 → 0.34`). Without dynamics DR, longer training overfits the training course under L2F's tight thrust limits.
- **Persistent cost:** DR policies fly laps about `33%` slower (`5.60` vs `4.21 s` at 2.2M), a robustness-for-speed trade-off (cf. Prop 2.3 / Exp 17).
- **Caveats:** 3 seeds; clean completion is nearly binary per seed; the targets are too easy at ≥1.1M to rank arms.

## Round 7 — Where the gap comes from, and what it costs (2026-11-26/27; five parallel sub-studies)

### Exp 25 — Does source performance predict target performance? (sim→target predictivity)
([exp25_predictivity.py](../real_sim/exp25_predictivity.py); no training; 51 exact-state PPO policies and 118 sensor-limited students from Exp 10/19/21–24; Pearson, Spearman, and MMRV (definition from memory of SIMPLER); 95% bootstrap CIs over policies.)
- **Training course:** the L2F ranking predicts the PyBullet ranking (Spearman `0.84–0.88`, MMRV ≤ `0.02` gates).
- **Held-out course:** no predictivity for exact-state PPO (Spearman `≈0.04`, CI spans 0). The L2F held-out course is the harder environment (mean gates `0.76` vs `0.94`), driven by L2F thrust-limit overfitting. Dynamics-DR policies stay partly predictive (`0.47`).
- **Target-side corrections break predictivity by construction:** adding the F3 GP students raises clean-completion MMRV from `0.00` to `0.49`.
- **Caveats:** target ceiling compresses correlations; checkpoints sharing a trunk aren't independent.

### Exp 26 — Per-component attribution of the L2F → PyBullet gap (H1)
([exp26_gap_attribution.py](../real_sim/exp26_gap_attribution.py).) `L2FBackendPB` sets any subset of six L2F factors to our PyBullet target's values. The CTBR loop still assumes L2F's mass and inertia, as when deployed. Matching all six reproduces PyBullet's hover drift (`2.069` vs `2.065 m` after 1 s) and body-rate step response (`2.49` vs `2.48 rad/s` at 150 ms).

| Factor | L2F | Our PyBullet target |
|---|---|---|
| mass | `0.0306 kg` | `0.027 kg` |
| inertia | `9/10/17 e-6` | `14/14/21.7 e-6` |
| thrust curve | ceiling T/W `1.47` | T/W `2.25` |
| motor lag | `55 ms` rise / `249 ms` fall | `30 / 30 ms` |
| yaw torque constant | `0.0047` | km/kf = `0.025` |
| drag | none | PyBullet's drag model |

**Part A — training-free, exact Shapley over all 64 subsets.** Open-loop replay of logged target actions from 480 start points, starting from identical states and equivalent rotor states. Share of error removed by matching each factor (95% bootstrap CI):

| Factor | position error @ 0.5 s | velocity error @ 0.1 s | attitude error @ 0.1 s |
|---|---|---|---|
| motor lag | **56%** [51, 62] | 21% [18, 25] | **77%** [72, 81] |
| drag | 19% [18, 19] | 26% [25, 27] | 0 |
| mass | 16% [14, 18] | **43%** [39, 46] | 0 |
| thrust curve / T/W | 6% [4, 8] | 7% [6, 8] | 10% [9, 12] |
| inertia | 5% [5, 6] | 6% [5, 7] | 12% [11, 13] |
| yaw torque constant | −2% [−3, −1] | −3% [−3, −2] | 1% [−1, 2] |
| L2F → all six matched | `0.196 → 0.030 m` | `0.124 → 0.025 m/s` | `8.3° → 0.15°` |

The factors interact strongly. Motor lag matched alone cuts position error only `0.196 → 0.182 m`; everything except motor lag leaves `0.229 m`, worse than plain L2F.

**Part B — retrained PPO (Exp 10 recipe, 3 seeds), evaluated in `target_nominal` (d = 2).** Plain L2F = Exp 19 `none`.

| Source variant | figure8: own-source → target tracking error | figure8 target clean | held-out `ellipse3d` target gates / clean / error |
|---|---|---|---|
| plain L2F | `0.043 → 0.087 m` | `0.67` | `1.00 / 0.40 / 0.133 m` |
| motor lag only | `0.059 → 0.088 m` | `1.00` | **`1.00 / 1.00 / 0.111 m`** |
| all but motor lag | `0.049 → 0.184 m` | `0.00` | `0.88 / 0.10 / 0.242 m` |
| all six physics | `0.036 → 0.036 m` | `1.00` | `0.84 / 0.33 / 0.160 m` |
| all six + delay 2 | `0.042 → 0.041 m` | `1.00` | `0.86 / 0.67 / 0.152 m` |

- **The training-course transfer gap disappears once the physics is matched** (target error = source error, `0.036 m`). The target's 2-tick action delay adds nothing measurable: on the drone this is a dynamics gap, not an interface gap.
- **Motor lag is the decisive factor:** it accounts for about 170% of the closed-loop gap, and the other five together for −70%. Matching everything except the motors makes transfer worse (clean completion `0.00`); matching only the motors gives the best held-out target result.
- **Caveats:** matched-physics variants crash on held-out `ellipse3d` in their *own* source too (33–67%; more aggressive flight at T/W 2.25), so their weaker held-out numbers are source-side generalization. Part B retrains only 4 of the 64 variants. The target is our wrapper with its added 30 ms motor lag.

### Exp 27 — Hover-normalized thrust: is the DR skill tax avoidable? (H2')
([exp27_hover_norm_dr.py](../real_sim/exp27_hover_norm_dr.py), [hover_norm.py](../real_sim/hover_norm.py); 550k steps, Exp 10/19 recipe, 3 seeds; `none` / `full` reused from Exp 19.)
Action: `c = c_hover·(1 + 0.6116·a0)` with `c_hover = g·m_true/m_cfg`, so `a0 = 0` hovers on any airframe; slope and envelope match the default action. **Assumes the true mass is known** (the thrust coefficient stays unknown).

| Arm | figure8 source gates | held-out `source_l2f` gates / clean / lap | `target_nominal` gates / clean / lap | `target_perturbed` gates / clean / lap |
|---|---|---|---|---|
| `none` | `1.00` | `0.80 / 0.37 / 4.79 s` (crash `0.27`) | `1.00 / 0.40 / 5.02 s` | `1.00 / 0.40 / 4.91 s` |
| `full` | `0.78` | `0.68 / 0.33 / 6.99 s` | `0.75 / 0.00 / 7.12 s` | `0.67 / 0.00 / 6.95 s` |
| `hn_none` | `1.00` | `0.36 / 0.00 / —` (crash `0.97`) | `1.00 / 0.63 / 5.03 s` | `1.00 / 0.87 / 4.73 s` |
| `hn_thrust_lat` | `1.00` | `0.86 / 0.67 / 5.57 s` (crash `0`) | `0.90 / 0.00 / 5.89 s` | `0.96 / 0.67 / 5.57 s` |
| `hn_full` | `0.97` | `0.97 / 0.00 / 6.09 s` (crash `0`) | `0.86 / 0.00 / 6.29 s` | `0.92 / 0.00 / 6.33 s` |
| `full_bigbatch` (4× batch) | `0.31` | `0.11 / 0.00 / —` | `0.08 / 0.00 / —` | `0.01 / 0.00 / —` |

- **Hover normalization removes most of the DR *skill* tax:** with full DR, source training-course gates `0.78 → 0.97` and held-out L2F `0.68 → 0.97` (0 crashes) at 550k, which plain full DR needed 2.2M steps to reach (Exp 24).
- **Thrust-only DR + latency is the best compromise:** no-DR skill on the training course (`1.00`), DR-like held-out-L2F robustness (`0.86`, 0 crashes), and about two-thirds of the lap-time cost recovered (`5.89` vs `7.12` vs `5.02 s`).
- **Not removed:** no DR arm reaches no-DR's target clean completion at 550k (best target arm `hn_none`, `0.63 / 0.87` clean, within seed noise of `none`; it overfits held-out L2F).
- **Large-batch PPO hurts at equal steps** (4× fewer updates leaves it under-trained), so SimpleFlight's large-batch claim does not carry over at this budget.

### Exp 28 — RL fine-tuning of the distilled sensor-limited student (H3')
([exp28_student_rl_finetune.py](../real_sim/exp28_student_rl_finetune.py), [student_ft.py](../real_sim/student_ft.py); 3 seeds × mid / hard sensor; `150k` PPO steps in randomized L2F, d~U{0..4}.)
The actor is the teacher MLP on the estimator-filled observation (deployable). The critic is the teacher's value net on the privileged observation. The policy is initialized as an exact copy of the student (unit-tested).

| Course, sensor | Arm | `source_l2f` compl / clean / gates / crash | `target_nominal` | `target_perturbed` |
|---|---|---|---|---|
| ellipse3d mid | student | `0.27 / 0.20 / 0.51 / 0.67` | `0.80 / 0.43 / 0.97 / 0.00` | `0.50 / 0.30 / 0.93 / 0.00` |
| ellipse3d mid | + RL fine-tune | `0.27 / 0.10 / 0.44 / 0.67` | `0.63 / 0.30 / 0.96 / 0.00` | `0.50 / 0.20 / 0.94 / 0.00` |
| ellipse3d hard | student | `0.00 / 0.00 / 0.18 / 1.00` | `0.70 / 0.30 / 0.97 / 0.00` | `0.63 / 0.03 / 0.96 / 0.00` |
| ellipse3d hard | + RL fine-tune | `0.00 / 0.00 / 0.20 / 0.97` | `0.53 / 0.30 / 0.95 / 0.00` | `0.43 / 0.03 / 0.94 / 0.00` |
| figure8 mid | student | `0.70 / 0.50 / 0.94 / 0.03` | `1.00 / 0.73 / 1.00 / 0.00` | `0.57 / 0.30 / 0.94 / 0.00` |
| figure8 mid | + RL fine-tune | `0.90 / 0.70 / 0.99 / 0.00` | `1.00 / 0.23 / 1.00 / 0.00` | `0.60 / 0.13 / 0.95 / 0.00` |

- **Negative result:** source RL fine-tuning raises source skill (mid: completion `0.70 → 0.90`) but lowers target clean completion in `11/24` seed × cell pairs (raises it in `6/24`). Held-out target completion drops (`0.80 → 0.63` nominal / mid).
- **The collision-free gap is not a source-learning problem:** the student over-fits L2F. Fine-tuning would need target-informed dynamics (e.g. the Swift residual-augmented source).
- **Caveats:** one setting (lr `5e-5`, `150k` steps); high seed spread (std up to `0.42`). The baseline differs from Exp 23's because a different policy flew the F3 calibration flights, so the calibration policy matters for the bias GP.

### Exp 29 — Applied-action readback vs commanded history (GT Sophy; Thm 2.2 / 2.5)
([exp29_applied_action_readback.py](../real_sim/exp29_applied_action_readback.py), [applied_readback.py](../real_sim/applied_readback.py); `JitterDrone` gives each command a random delay ~ U{d_min..d_max}, and the actuator holds the newest command to arrive.)

**Part B — the readback removes the phantom residual, including under jitter** (3 seeds; 6 calibration + 8 held-out flights). Cells are `|r̂|` (mean predicted linear residual, m/s²) / open-loop replay error at 1 s:

| Target | naive (cmd, d′ = 0) | scan (cmd, d̂) | **applied (d′ = 0)** |
|---|---|---|---|
| L2F + d = 3 (Δf ≡ 0) | `0.108 / 0.45 m` | `0.006 / 0.08 m` (d̂ = 3) | `0.006 / 0.08 m` |
| L2F + jitter U{1..4} (Δf ≡ 0) | `0.108 / 0.72 m` | `0.071 / 0.57 m` (d̂ = 2) | **`0.008 / 0.11 m`** |
| PyBullet + d = 3 | `1.38 / 0.29 m` | `1.38 / 0.17 m` (d̂ = 3) | `1.38 / 0.17 m` |
| PyBullet + jitter U{1..4} | `1.46 / 0.47 m` | `1.43 / 0.45 m` (d̂ = 2) | **`1.39 / 0.21 m`** |

(Truth is 0 for the L2F targets; about 1.4 m/s² is the real PyBullet dynamics gap.) With a fixed delay the readback equals the delay scan exactly, with no identification step. Under jitter, no single d̂ aligns the data: the scan keeps a 9× phantom in L2F and a 2× worse replay in PyBullet. **Thm 2.5 confirmed; applied-action logging is the robust fix for residual fitting.**

**Part A — as a policy input, the readback does not replace the commanded history** (racing PPO, Exp 10 recipe, 3 seeds, held-out `ellipse3d`, gates / clean / crash):
- **Trained at fixed d = 1, in the delay-fragile L2F source, readback is far more robust:** d = 2 gives `0.97 / 0.67 / 0.00` vs commanded `0.45 / 0.06 / 0.78`; jitter gives `0.97 / 0.67 / 0.00` vs `0.36 / 0.00 / 1.00`.
- **In the PyBullet target, or with latency randomization U{0..2}, the commanded history wins everywhere:** target d = 6 gives `1.00 / 1.00` vs readback `0.40–0.50 / 0.00`. `both` falls in between.
- **Consistent with Thm 2.2:** the commanded buffer carries the in-flight actions a policy needs to predict under delay; the readback only says what is in effect now. Use the readback for model fitting, and the commanded history plus latency DR for the policy.
- **Caveats:** every arm crashes in L2F at d ≥ 3 (known L2F delay fragility); 6 eval episodes per cell; the readback is idealized (an exact copy of the executed command).

## Round 8 — Final method matrix (2026-11-27)

### Exp 30 — Every main method under one protocol (5 seeds × 30 episodes)

([exp30_final_matrix.py](../real_sim/exp30_final_matrix.py), table and figure from [exp30_table.py](../real_sim/exp30_table.py).)
Exp 1–29 used different baselines, env seeds and episode counts, and at 3 seeds × 10 episodes clean completion is close to
all-or-nothing per seed. Exp 30 reruns the methods the report compares under one protocol:
- 5 seeds, 30 eval episodes per cell, Exp 19 env seeds;
- 550k source steps for every source-trained arm (450k at `λ = 0.02` + 100k at `λ = 0.20`);
- residual fine-tuning, the oracle and the students start from each seed's own 450k nominal checkpoint;
- 95% CIs are a bootstrap over the 5 seed means.

Exact-state arms are as in Exp 10/19/26/27. Students:
- `student_<lvl>` is Exp 23's full stack (`F1 + F2 + F3`);
- `student_f3_<lvl>` is Exp 23's best target variant (Exp 21 estimator + PnP-bias GP), here calibrated by its own flights.

Each cell shows completion / clean completion [95% CI] / median lap s.

**figure8** — completion / clean completion [95% CI] / median lap s

| Method | source_l2f | target_nominal | target_perturbed |
|---|---|---|---|
| `nominal` | 1.00 / 1.00 [1.00, 1.00] / 4.61 | 1.00 / 0.60 [0.20, 1.00] / 5.03 | 0.81 / 0.71 [0.31, 1.00] / 4.71 |
| `latency_dr` | 1.00 / 1.00 [1.00, 1.00] / 4.93 | 1.00 / 0.86 [0.58, 1.00] / 5.38 | 0.86 / 0.79 [0.39, 1.00] / 5.08 |
| `full_dr` | 0.22 / 0.22 [0.00, 0.62] / 6.43 | 0.00 / 0.00 [0.00, 0.00] / 6.49 | 0.00 / 0.00 [0.00, 0.00] / 6.23 |
| `hn_thrust_lat` | 1.00 / 0.85 [0.56, 1.00] / 5.19 | 0.80 / 0.53 [0.13, 0.93] / 5.73 | 1.00 / 0.85 [0.54, 1.00] / 5.50 |
| `motor_sysid` | 0.02 / 0.02 [0.00, 0.06] / 4.48 | 1.00 / 1.00 [1.00, 1.00] / 4.85 | 1.00 / 0.89 [0.68, 1.00] / 4.75 |
| `residual_ft` | 1.00 / 1.00 [1.00, 1.00] / 4.81 | 1.00 / 1.00 [1.00, 1.00] / 5.15 | 1.00 / 1.00 [1.00, 1.00] / 5.01 |
| `oracle` | 0.96 / 0.92 [0.76, 1.00] / 4.45 | 1.00 / 1.00 [1.00, 1.00] / 4.83 | 1.00 / 1.00 [1.00, 1.00] / 4.73 |
| `classical_expert` | 1.00 / 1.00 [1.00, 1.00] / 4.37 | 1.00 / 1.00 [1.00, 1.00] / 4.40 | 0.00 / 0.00 [0.00, 0.00] / — |
| `student_f3_clean` | 1.00 / 0.94 [0.82, 1.00] / 4.87 | 0.99 / 0.57 [0.32, 0.81] / 5.37 | 0.63 / 0.13 [0.03, 0.25] / 5.04 |
| `student_f3_mid` | 0.51 / 0.35 [0.09, 0.61] / 5.13 | 0.97 / 0.62 [0.33, 0.87] / 5.49 | 0.72 / 0.31 [0.10, 0.53] / 5.31 |
| `student_f3_hard` | 0.00 / 0.00 [0.00, 0.00] / 5.34 | 0.77 / 0.50 [0.18, 0.81] / 5.76 | 0.61 / 0.23 [0.03, 0.45] / 5.25 |
| `student_clean` | 0.97 / 0.97 [0.91, 1.00] / 4.93 | 0.95 / 0.65 [0.31, 0.89] / 5.52 | 0.64 / 0.19 [0.02, 0.43] / 5.05 |
| `student_mid` | 0.67 / 0.40 [0.25, 0.59] / 5.07 | 0.93 / 0.29 [0.03, 0.54] / 5.35 | 0.57 / 0.30 [0.03, 0.63] / 5.04 |
| `student_hard` | 0.00 / 0.00 [0.00, 0.00] / 5.33 | 0.52 / 0.22 [0.03, 0.47] / 5.54 | 0.33 / 0.07 [0.01, 0.15] / 5.07 |

**ellipse3d** — completion / clean completion [95% CI] / median lap s

| Method | source_l2f | target_nominal | target_perturbed |
|---|---|---|---|
| `nominal` | 0.72 / 0.65 [0.26, 0.99] / 4.95 | 1.00 / 0.49 [0.10, 0.87] / 5.16 | 1.00 / 0.37 [0.15, 0.68] / 4.98 |
| `latency_dr` | 1.00 / 1.00 [1.00, 1.00] / 5.41 | 1.00 / 0.80 [0.40, 1.00] / 5.53 | 0.71 / 0.40 [0.00, 0.80] / 5.35 |
| `full_dr` | 0.20 / 0.19 [0.00, 0.58] / 6.54 | 0.00 / 0.00 [0.00, 0.00] / 6.92 | 0.00 / 0.00 [0.00, 0.00] / 6.83 |
| `hn_thrust_lat` | 0.40 / 0.40 [0.00, 0.80] / 5.60 | 0.40 / 0.00 [0.00, 0.00] / 5.91 | 0.58 / 0.58 [0.18, 0.98] / 5.63 |
| `motor_sysid` | 0.00 / 0.00 [0.00, 0.00] / — | 0.99 / 0.80 [0.40, 1.00] / 4.99 | 0.80 / 0.20 [0.00, 0.60] / 4.82 |
| `residual_ft` | 0.88 / 0.82 [0.51, 1.00] / 5.08 | 1.00 / 1.00 [1.00, 1.00] / 5.22 | 1.00 / 0.60 [0.20, 1.00] / 5.09 |
| `oracle` | 0.21 / 0.20 [0.00, 0.60] / 5.06 | 1.00 / 1.00 [1.00, 1.00] / 4.88 | 1.00 / 1.00 [1.00, 1.00] / 4.74 |
| `classical_expert` | 0.00 / 0.00 [0.00, 0.00] / — | 1.00 / 1.00 [1.00, 1.00] / 4.52 | 0.30 / 0.00 [0.00, 0.00] / 4.19 |
| `student_f3_clean` | 0.21 / 0.20 [0.00, 0.60] / 5.96 | 0.89 / 0.44 [0.08, 0.81] / 5.35 | 0.73 / 0.29 [0.11, 0.45] / 5.30 |
| `student_f3_mid` | 0.17 / 0.11 [0.00, 0.34] / 5.62 | 0.65 / 0.37 [0.11, 0.64] / 5.46 | 0.61 / 0.25 [0.05, 0.53] / 5.27 |
| `student_f3_hard` | 0.00 / 0.00 [0.00, 0.00] / — | 0.70 / 0.39 [0.06, 0.71] / 5.75 | 0.62 / 0.13 [0.03, 0.25] / 5.47 |
| `student_clean` | 0.57 / 0.31 [0.00, 0.71] / 5.81 | 0.82 / 0.35 [0.13, 0.63] / 5.48 | 0.65 / 0.13 [0.01, 0.27] / 5.22 |
| `student_mid` | 0.39 / 0.22 [0.00, 0.62] / 5.69 | 0.68 / 0.13 [0.01, 0.24] / 5.47 | 0.48 / 0.17 [0.00, 0.37] / 5.51 |
| `student_hard` | 0.04 / 0.00 [0.00, 0.00] / 6.22 | 0.17 / 0.00 [0.00, 0.00] / 6.09 | 0.19 / 0.01 [0.00, 0.02] / 5.46 |

![Exp 30](../results/real_sim/exp30_final_matrix.png)

**What holds at 5 seeds × 30 episodes** (held-out `ellipse3d` unless noted):
- **H4 residual fine-tuning:** the only source-trained method with `1.00 [1.00, 1.00]` clean completion in `target_nominal` on both courses, and in `target_perturbed` on the training course. In held-out `target_perturbed` it drops to `0.60 [0.20, 1.00]` (2/5 seeds fail), so Exp 10's `1.00` there was optimistic. It keeps source skill (`0.82` clean).
- **H2 latency randomization:** the best method that uses no target data. It completes cleanly in the source on every seed (`1.00`) and reaches `0.80 [0.40, 1.00]` clean in `target_nominal`, vs `0.49 [0.10, 0.87]` for nominal PPO. In `target_perturbed` it ties nominal (`0.40` vs `0.37`).
- **H2 full dynamics DR at 550k:** `0.00` clean completion in every target cell (reproduces Exp 10/19; Exp 24 shows this is under-training).
- **Hover-normalized thrust DR (Exp 27):** does not replicate as a winner. It is between nominal and full DR, with `0.00` clean in held-out `target_nominal`.
- **Motor-lag SysID source (Exp 26):** `1.00` clean on the training course in `target_nominal` and `0.80` held out, so matching only the motor model recovers most of the transfer gap without target rollouts. It cannot fly L2F itself (crashes), as expected.
- **H1 zero-shot gap:** nominal PPO completes every target episode (`1.00`), but clean completion is `0.49` (nominal) and `0.37` (perturbed) vs `0.65` in the source; the gap is in collisions, not gates.
- **H3 students:** completion in the targets is `0.62–0.89` (GP-only) and `0.17–0.82` (full stack), with no crashes; clean completion stays `≤ 0.44`. GP-only beats the full stack in held-out targets at every sensor level, as in Exp 23, but by less: GP-only held-out `target_nominal` completion is `0.89 / 0.65 / 0.70` (clean / mid / hard) vs Exp 23's `1.00 / 0.93 / 0.53`. Exp 23's numbers are within these 5-seed ranges but at the optimistic end. The full stack reproduces Exp 23's `v3` closely (`0.82 / 0.68 / 0.17` vs `1.00 / 0.70 / 0.13`).
- **Classical controller:** perfect in `target_nominal`, `0.00` clean in `target_perturbed` (fixed gains, kf × 1.20), and crashes in held-out L2F.
- **Oracle:** `1.00` clean in both targets, as expected; it loses the source (`0.20`).

## Setup & reproducibility notes
- Reproducible environment & build scripts are captured in [code/pixi.toml](../code/pixi.toml) and [code/setup_sims.sh](../code/setup_sims.sh); run `pixi run --manifest-path code/pixi.toml test` (`17/17` tests passing in ~5 s).
