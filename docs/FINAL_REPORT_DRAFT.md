# One Method, Two Racing Worlds — Final Report Draft

Revised 2026-11-28 after an independent numerical and implementation audit, and 2026-11-30 to add the Trackmania
experiments and the cross-domain synthesis. The pre-repair draft is preserved in [the archive](archive/FINAL_REPORT_DRAFT_2026-11-28_before_repair.md). This local revision does not update the previously linked external Claude document.

## Abstract

We study quadrotor racing transfer from L2F to a gym-pybullet-drones target wrapper. In the historical five-seed Exp 30 matrix, residual fine-tuning achieved strict gate-clearance completion in all 150 nominal-target episodes on the held-out course. Latency DR had an observed mean of 0.80 versus 0.49 for nominal PPO; uncertainty across trained seeds is wide. Legacy full DR achieved 0.00 at the fixed requested 550k-step budget, and a separate three-seed budget sweep showed recovery with longer training. These results concern clearance thresholds, not physically simulated gate contacts. Sensor-limited GP-corrected students achieved 0.61–0.89 completion across held-out target conditions using a programmed synthetic sensor model. Target-informed methods were separately adapted to each known target condition.

On the ground side, PPO policies trained in TMNF-C, an open re-implementation of the TrackMania Nations Forever
physics, raced the live game through TMInterface, which is our Trackmania target.
- The same policy finished in 15.84 s in TMNF-C, in 15.85 s in the paused live game and in 15.90 s in real time.
  The measured live action delay is about 10 ms.
- Over sampled real-time episodes, the live finish rate and race time match TMNF-C's in every tested cell: two
  tracks, 0–300 ms of injected delay. At 0 ms, nominal policies finish 0.93–0.97 live.
- Under simulated action delay, nominal Trackmania policies keep 0.84 of their finish rate at 100 ms.
- Latency randomization: over six training seeds it finishes 0.69 at 300 ms, against 0.17 for nominal policies.
  One of the six seeds never learned the track; the five that did average 0.83. In the live game, three seeds
  finish 0.83 vs 0.20 nominal. The race-time cost at zero delay is about 5%.

The clearest cross-domain result comes from evaluating both platforms on one delay grid. The car tolerates about
twice the untrained delay and learns to tolerate 300 ms. The quadrotor collapses between 100 and 160 ms whether or not it is
trained for delay. This is consistent with a stabilizability bound: under memoryless feedback, an open-loop-unstable
plant has a maximum stabilizable delay, and a stable one does not.

The audit reproduced the principal table and selected underlying experiments, but found that the legacy source thrust randomization compensates steady-state gain changes below saturation. New experiments therefore test uncompensated plant-side thrust randomization and freeze nominal-target adaptations before evaluating unseen perturbations. Their completed results, configurations and per-seed uncertainty are generated in the [evidence appendix](REPORT_EVIDENCE.md); incomplete or smoke runs are not scientific results.

<!-- BEGIN UPDATED RESULT ABSTRACT -->
The ten-seed follow-up qualifies the earlier latency-DR interpretation: nominal-target strict clearance is 0.79 versus nominal PPO 0.64, with paired difference +0.14 [-0.24,+0.51]. In the perturbed target its mean is lower (0.32 versus 0.59). Corrected full DR has no ordinary or strict-clearance completions in either held-out target at this budget.
<!-- END UPDATED RESULT ABSTRACT -->

## Project and setup

The proposal asks whether the same recipe improves racing transfer in an aerial and a ground domain. Both pairs now
supply evidence. The drone pair is described here. The Trackmania pair (TMNF-C → live game) is described with its
results in *Trackmania results* below.

| Part | Implementation |
| --- | --- |
| Source | L2F Crazyflie preset; approximately 1.47 thrust/weight, 55 ms rise / 249 ms fall motor model |
| Target | gym-pybullet-drones CF2X, 27 g, with our added 30 ms symmetric motor lag and PYB_GND_DRAG_DW physics |
| Known targets | Nominal: 2-tick action delay. Perturbed: plant kf ×1.20 and 3-tick delay |
| Control | Same source-calibrated CTBR allocator and body-rate loop, 100 Hz policy / 500 Hz inner stepping |
| Courses | Six gates, two laps. figure8 for PPO training; ellipse3d held out from calibration and PPO training |
| Exact observation | Body-frame course/gate geometry, velocity, gravity direction, rates and **8-action** history |
| Student sensors | No measured linear velocity; 2 cm position and 0.04 rad/s rate noise; observation delay/dropout clean=(0,0), mid=(1,0.1), hard=(2,0.2), with ZOH |
| Perception perturbation | Analytic gate-relative pose bias motivated by PnP; no rendered camera, corner detector or PnP solver |
| Calibration ground truth | Privileged simulator pose/state, not physical mocap |
| Compute | Local macOS arm64 laptop, dedicated Python 3.12 pixi environment |

“Clean sensor” names the lowest delay/dropout level; it still has noise and target bias. Motor-matched source training uses the target's motor specification. Hover normalization reads the true airframe mass. Neither should be described as having no target information merely because it uses no target flights.

## Metrics

**Ordinary completion** requires all 12 gate crossings within 0.35 m of each gate center and no crash-threshold failure. **Strict gate-clearance completion** additionally requires every crossing within 0.25 m. The implementation's historical JSON key `clean_completion` is retained for compatibility. It is a clearance proxy: gate collision bodies, drone-frame contact and collision response are not simulated.

The crash flag detects track deviation >1.6 m, altitude <0.08 m, inversion or nonfinite position. It is distinct from exceeding the strict clearance radius. We report completion, strict clearance, gate fraction, crash, tracking error and speed together. Lap-time summaries are means across finite **per-seed lap medians**, conditional on completed laps, rather than a pooled median over completed full-course episodes. The appendix reports the number of finite seed lap summaries.

Intervals are percentile bootstrap intervals over trained seed means, with 10,000 resamples. A degenerate [1.00,1.00] interval reflects identical observed seed scores and is not a population success guarantee. More evaluation episodes cannot replace additional training seeds.

## Theory and hypotheses

Mechanics, actuator memory, interface timing and sensor errors are four useful sources of mismatch. The general four-term return-gap expression formerly called Theorem 1.2 is withdrawn: its lag estimate omitted initial actuator error, and its visible-state formulation did not account for the source's rotor memory. It is not a proved return guarantee for these racing policies.

[THEORY_BOUND_REPAIR.md](THEORY_BOUND_REPAIR.md) gives an algebraic proof of an initialized first-order actuator tracking bound and a separate policy-induced Markov return-gap identity on a common augmented state. The latter requires explicit state/reward/initial-law assumptions. Connecting it quantitatively to the racing system's four mechanisms remains open. Numerical tests supplement these scoped proofs and do not establish a universal bound.

The drone predictions are: H1, nominal PPO degrades in transfer; H2, dynamics and latency randomization improve transfer; H3, recurrent students improve sensor-limited transfer; and H4, target-informed residual fine-tuning outperforms randomization at equal source budget. The proposal's cross-domain phrasings are judged in *Cross-domain synthesis*.

**Delay margin and open-loop stability.** Prop 2.1 analyses a pure integrator, `x_{t+1} = x_t − g·u_{t−d}` with
`u = x`. There every delay is stabilizable by lowering the gain below g_crit(d) = 2 sin(π/(2(2d+1))). It says nothing
about open-loop instability. Its extension `x_{t+1} = a·x_t − g·u_{t−d}` has characteristic polynomial
`z^{d+1} − a·z^d + g`. A numerical sweep over gains (`theory_sim/delay_margin_open_loop_pole.py`) gives:

| Open-loop pole a | Largest delay any gain stabilizes (ticks) |
| --- | --- |
| ≤ 1.01 | 60 or more (the full range checked) |
| 1.02 | 49 |
| 1.05 | 18 |
| 1.10 | 9 |
| 1.20 | 4 |
| 1.50 | 1 |

This is approximately 1/ln a, the discrete form of the rule that delay must stay below the unstable time constant.
So, for memoryless proportional feedback:
- a stable or integrating plant trades gain, and with it speed, for delay without limit;
- an unstable plant has a hard delay limit that no gain removes.

This is a scalar model, not a model of either racing system. Controllers with prediction can exceed the limit:
Exp 4b's Smith predictor with an exact source model flies at every tested delay.

## Methods and budgets

| Method family | Actual training/data use |
| --- | --- |
| Historical nominal / latency DR / legacy full DR / hover-normalized / motor-matched source | 450,560 source transitions at λ=0.02, then 102,400 at λ=0.20; requested 450k+100k PPO schedule |
| Residual FT | Same seed's nominal base; one 3.5 s scripted flight plus three racing flights **per target condition**, joint delay/lag SysID, body-frame k-NN residual, 100k requested source fine-tuning transitions |
| Target oracle (source-pretrained reference) | Same nominal source base, then 100,352 target transitions per known condition; not target training from scratch |
| GP-only student | Frozen nominal base teacher plus randomized DAgger training of a track-free GRU velocity estimator, 6×10 rollouts; three synthetic-bias calibration flights per known target |
| Full-stack student | Multi-course estimator training, 6×16 rollouts, delay compensation and the same type of GP correction |
| Classical expert | Fixed-gain geometric controller; no learned policy |

Students have additional estimator interaction and optimization costs and do not share the exact-state arms' 550k PPO budget. Their training data contain no ellipse3d track geometry. The estimator sees body-frame position differences, packet freshness, gravity direction and rates; the frozen teacher separately receives course geometry and commanded action history.

Legacy source thrust DR randomizes a thrust polynomial and also recalibrates the inverse used to command it. Thus it changes authority and transients but cancels steady-state gain changes below clipping. Exp 31 explicitly keeps a **nominal firmware inverse** while randomizing the plant. Legacy behavior remains the default for reproducing the historical experiments.

## Main results: Exp 30

Historical matrix: five trained seeds, 30 episodes per seed/cell, both courses and three domains. The target-informed residual policies, oracle policies and student GPs are **separately adapted per known target condition**. Held-out course transfer is tested; unseen-target-condition robustness is not established by this table.

Strict gate-clearance completion on held-out ellipse3d, mean [95% seed-bootstrap interval]. Student rows use the GP-only variant. An asterisk marks target flights or target training; other target-specification knowledge is described above. “Target oracle” below denotes the source-pretrained target fine-tuning reference.

| Method | Nominal target (2-tick delay) | Perturbed target (kf × 1.2, 3-tick delay) |
| --- | --- | --- |
| Residual fine-tuning * | **1.00** [1.00, 1.00] | 0.60 [0.20, 1.00] |
| Target oracle * | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| Classical expert | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| Latency DR | 0.80 [0.40, 1.00] | 0.40 [0.00, 0.80] |
| Motor-matched source | 0.80 [0.40, 1.00] | 0.20 [0.00, 0.60] |
| Nominal PPO | 0.49 [0.10, 0.87] | 0.37 [0.15, 0.68] |
| Student, clean sensor * | 0.44 [0.08, 0.81] | 0.29 [0.11, 0.45] |
| Student, hard sensor * | 0.39 [0.06, 0.71] | 0.13 [0.03, 0.25] |
| Student, mid sensor * | 0.37 [0.11, 0.64] | 0.25 [0.05, 0.53] |
| Hover-normalized DR | 0.00 [0.00, 0.00] | 0.58 [0.18, 0.98] |
| Full DR | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

![Historical Exp 30 strict gate-clearance results](../results/report_evidence/exp30_clearance.png)

All printed table values and intervals reproduce from the saved per-job results. Residual FT is the only learned policy trained entirely in source simulators to score 1.00 in the nominal target across these five seeds, after target calibration. The classical expert and target-trained reference also score 1.00. Latency DR ties motor-matched source training at 0.80; a paired five-seed bootstrap difference from nominal PPO is +0.313, interval [−0.147,+0.787], so the advantage is not statistically resolved. Its perturbed score of 0.40 versus nominal's 0.37 is not a demonstrated equivalence.

In held-out L2F, residual FT has strict-clearance completion 0.82 and latency DR 1.00; the target-pretrained reference has 0.20 and the motor-matched source and classical expert 0.00. These are deployment into the original L2F source, which is no longer the training physics for the motor-matched arm. Full-stack students score lower than GP-only students in all held-out target **strict-clearance** cells, but not all ordinary-completion cells: mid/nominal completion is 0.68 versus 0.65.

## Findings by hypothesis (drone)

| Prediction | Evidence and supported interpretation |
| --- | --- |
| H1: nominal PPO degrades sharply | Exp 30: mixed. Held-out completion improves 0.72→1.00 in both targets and crash rate falls 0.12→0.00, while strict-clearance completion falls 0.65→0.49/0.37. Source gate fraction is 0.89, not 1.00. Transfer changes the completion/clearance trade-off |
| H2: latency DR improves transfer | Exp 30 has a higher nominal-target mean, but Exp 31's ten-seed comparison is unresolved: strict clearance 0.79 versus 0.64, with paired interval crossing zero; perturbed-target means reverse (0.32 versus 0.59). No consistent benefit is established |
| H2: dynamics DR improves transfer | Legacy full DR loses at the fixed budget. Exp 24 shows recovery with more training; it does not prove no harm or isolate under-training as the only cause. Exp 31 tests the corrected gain perturbation |
| H3: recurrence improves sensor-limited transfer | Exp 21 GRU exceeds FF gate fraction in all six held-out target cells by 0.32–0.47. This is not true in every training-course cell. GP-corrected Exp 30 students complete nominal target courses at 0.89/0.65/0.70; full-course performance combines recurrence with target calibration |
| H4: residual FT outperforms randomization | Exp 30 separately adapted residual FT has 1.00 nominal and 0.60 perturbed held-out strict-clearance completion, versus 0.00 legacy full DR. This does not establish one adapted policy's robustness to an unseen target shift; Exp 32 freezes the adaptation |

Additional findings, with their scope:

- **Gap attribution (Exp 26).** The reproduced 64-subset Shapley calculation assigns motor lag 56.3% of the **removable** 0.5 s position-error gap, or 47.7% of total error. Total error is 0.1959 m, falling to 0.0298 m when all six factors are matched. The quoted 76.8% attitude share is removable error at **0.1 s**. Matching only the motor reduces open-loop position error only to 0.1819 m; interactions matter. The approximately 170% closed-loop motor contribution is a separate two-group, four-configuration attribution on retrained **training-course tracking-error gaps**, not the 64-subset calculation. Delay findings are local to those policies and comparisons. Its start-window bootstrap does not capture independent-flight uncertainty.
- **Longer-budget DR (Exp 24).** At 1.1M requested steps, full DR scores 1.00/1.00 strict clearance and no-DR scores 1.00/0.87. At 2.2M both score 1.00/1.00. Full DR's nominal-target held-out laps are 5.60 versus 4.205 s, 33.2% slower. Other DR variants do not all saturate; no_mass reaches only 0.67/0.33 at 2.2M. Three seeds limit inference.
- **Privileged critic (Exp 22).** It exceeds its symmetric-critic ablation in 64/66 seed×cell gate-fraction comparisons, including transfer cells. The separately constructed Exp 21 observer students transfer better; that cross-method result does not negate the critic's within-ablation benefit.
- **Student source fine-tuning (Exp 28).** Target strict clearance worsens in 11/24 seed×course×target pairs, improves in six and ties in seven, across mid/hard sensors. These are not 24 independent training seeds.
- **Source predictivity (Exp 25).** Gate-fraction Spearman correlation over pooled exact-state policy/seed/budget observations is about 0.84–0.88 on figure8 and 0.04 held out. Clean-completion correlations differ, and observations in this pooled analysis are dependent.
- **Smoothness (Exp 7c).** Warm-started λ=0.3 approximately halves action chattering and lowers zero-delay target hold error 0.264→0.182 m. This is a hover experiment; it does not prove the general return-gap assertion.
- **Scalar theory checks (Exp 2, 3, 6).** The no-motor-lag delay stability limit agrees within 3% over tested delays. Ideal relay period is exactly 4d+2; PyBullet measurements are approximate. ZOH passes all measured gates up to 50% dropout in the scripted task while zero-masking crashes at ≥20%. Delay alignment reduces the body7 training-course predicted linear phantom residual 0.1197→0.00685 m/s² (17.49×), without making it identically zero.

## Post-audit additions

Exp 31 trains nominal PPO, latency DR, legacy full DR and corrected full DR on the predetermined seed set 0–9. All arms use the same requested source schedule and evaluation protocol, retain failures, log actual interactions and report paired seed differences. Seeds 0–4 repeat known historical identities; this is not a blinded confirmatory study. The primary endpoint is held-out nominal-target strict clearance; other endpoints and unadjusted contrast intervals are descriptive.

Exp 32 evaluates frozen nominal-source and target-adapted residual policies. Student estimators and GPs are serialized and reloaded before deployment. Nominal calibration is reused unchanged for perturbed, delay-4 and reduced-thrust conditions. A separately condition-calibrated student comparison is included only for the two known conditions with actual calibration flights. No fitting occurs during evaluation or on unseen courses/conditions. Here “unseen” means absent from target calibration; parameter values can lie within a source randomization prior.

Completed production results and their numeric evidence references are in [REPORT_EVIDENCE.md](REPORT_EVIDENCE.md). The archived Exp 30 table remains historical and is not silently replaced by a different protocol.

<!-- BEGIN MEASURED POST-AUDIT RESULTS -->
## Measured post-audit results

**Exp 31 (10 training seeds, 7,200 evaluation episodes).** On the held-out nominal target, latency DR has strict-clearance completion 0.79 versus nominal PPO 0.64. The paired mean difference is +0.14, 95% seed-bootstrap interval [-0.24,+0.51], so these seeds do not resolve an advantage. Ordinary completion is 0.90 versus 1.00. In the perturbed target, latency DR's strict-clearance mean is 0.32 versus nominal PPO 0.59. Thus a consistent latency-DR benefit is not supported by this expanded comparison.

Corrected full DR has zero ordinary and strict-clearance completion in both held-out targets at this requested budget. Fixing the gain cancellation did not rescue this configuration; this does not establish that dynamics DR is universally harmful or that longer training cannot help. The legacy full-DR arm also remains at zero strict clearance. All ten seeds, including unsuccessful ones, are retained.

**Exp 32 (five training seeds, frozen adaptations).** The nominal-target residual policy, evaluated unchanged, scores strict clearance 1.00 in the nominal target, 0.60 in the perturbed target, 1.00 with four-tick delay and 0.80 at kf×0.85. Unlike Exp 30's separately adapted columns, these are directly measured frozen-policy transfers. The nominal-frozen and perturbed-adapted policies both average 0.60 in the perturbed target; separate adaptation does not improve that mean in these seeds, and equality of means is not an equivalence result.

The student comparison separately reports uncorrected, nominal-frozen GP and known-condition-calibrated GP variants. Its estimator and calibration arrays are saved, reloaded for deployment and held fixed. Individual seed scores and full completion/clearance/crash tables are in the linked appendices; no condition-specific GP score is reported for an unseen condition.

Across the 12 held-out student sensor×condition cells, nominal-frozen GP completion ranges from 0.19 to 0.89, versus 0.00–0.02 without the GP. Strict clearance remains only 0.03–0.44. The analytic sensor-bias function is unchanged across conditions: this tests transfer under changed dynamics/timing within that sensor family, not robustness to a new real-world perception-error distribution.

These are measured outcomes for fixed protocols, not demonstrations that a particular mechanism uniquely explains a failure. See [the generated evidence appendix](REPORT_EVIDENCE.md) for all metrics and intervals, and [per-seed tables](POST_AUDIT_SEED_RESULTS.md) for the individual scores.

<!-- END MEASURED POST-AUDIT RESULTS -->

## Trackmania results

Detail, per-seed tables and file pointers are in [TRACKMANIA_ROUND3.md](TRACKMANIA_ROUND3.md) and
[TRACKMANIA_ROUND4.md](TRACKMANIA_ROUND4.md).

| Part | Implementation |
| --- | --- |
| Source | TMNF-C (pinned commit), native batched C env, 100 Hz physics |
| Target | The live game, TrackMania Nations Forever, driven through TMInterface 2 on a Windows-on-ARM laptop (Snapdragon X Elite; the game runs under Prism x86 emulation) |
| Physics gap Δf | Zero by design: TMNF-C replays x86 game captures tick for tick. On this laptop it is small but nonzero, because Prism ignores x87 precision control (measured below) |
| Tracks | A01-Race (2213 m) and A02-Race (851 m), single lap |
| Control | 12 discrete key combinations, held for 5 ticks (50 ms policy period) |
| Observation | 61 features (attitude, body-frame velocities, wheels, engine, route lookahead) plus an 8-step commanded-action history |
| Live observation | The same features from TMInterface game state. The route block comes from TMNF-C's own race tracker called on the game's car transform. It matches TMNF-C within 2e-5 per feature on a recorded game capture |
| Training | SB3 PPO, 64 batched envs, 20M decisions per seed, γ = 0.9995 per decision, stuck rule 2 cm/tick over 5 s |
| Compute | One ARM laptop, WSL2 (7.7 GB); about 30 min per seed |

**Metrics.** The *finish rate* is the fraction of sampled-policy episodes (stochastic actions) that finish within the
race budget (A01 88.5 s, A02 34.1 s). Greedy runs are single deterministic trajectories and flip between finishing and
failing on small timing changes, so rates use sampled episodes. *Race time* is the mean over finished episodes, so it
is conditional on finishing. Where finish rates are low it comes from few runs. Intervals are 95% two-level
bootstrap intervals: resample trained seeds, then episodes within each resampled seed (10,000 resamples). Source cells
have 3 seeds × 30 episodes unless stated. More episodes do not substitute for more seeds.

**Reliability.** All six nominal seeds finish their track, with 10 of 10 sampled episodes finishing at the best
checkpoint (A01: 24.85–27.2 s; A02: 15.84–19.2 s). Two configuration choices were necessary:
- a stuck threshold of 2 cm/tick. At 1 mm/tick, three of six seeds learned to dither in place and never learned the
  track;
- about 20M decisions. At 3M decisions only one of nine runs finished.

**Delay in the source (H1, H2).** Action delay is applied per 10 ms tick, as in the drone experiments. Finish rate,
mean [95% CI]:

<!-- TM-SOURCE-TABLE -->
| Policies | 0 ms | 100 ms | 150 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- |
| A01 nominal | 0.98 [0.92, 1.00] | 0.84 [0.67, 0.98] | 0.67 [0.46, 0.92] | 0.56 [0.29, 0.86] | 0.17 [0.00, 0.32] |
| A02 nominal | 1.00 [1.00, 1.00] | 0.84 [0.56, 1.00] | 0.76 [0.43, 0.98] | 0.72 [0.53, 0.92] | 0.73 [0.60, 0.87] |
| A01 latency DR (0–300 ms), 6 seeds | 0.75 [0.43, 0.97] | 0.79 [0.47, 1.00] | 0.81 [0.47, 0.99] | 0.76 [0.44, 0.96] | 0.69 [0.40, 0.89] |
| — the 5 seeds that learned the track | 0.90 | 0.95 | 0.97 | 0.91 | 0.83 |
<!-- /TM-SOURCE-TABLE -->

Nominal arms have 3 seeds; the latency-DR arm has 6. The DR seed that never learned the track (s5) finishes 0.00 in
every cell and is included in the six-seed row. The "learned" row is given for context and has no interval.

Race time of finished runs on A01: nominal rises from 26.6 s at 0 ms to 46.2 s at 300 ms, where only 0.17 of runs
finish. Latency DR stays at 27.1–29.3 s at every delay.

- **Nominal policies:**
  - They lose 0.16 of finish rate at 100 ms on both tracks, mostly from one seed per track (0.67 and 0.53; the other
    seeds 0.90–1.00).
  - The tracks are indistinguishable up to 200 ms and separate at 300 ms.
- **Latency randomization** (d ~ U{0..30} ticks per training episode; the policy sees the commanded history, not d):
  - Over six seeds it exceeds nominal at 300 ms with non-overlapping intervals (0.69 [0.40, 0.89] vs
    0.17 [0.00, 0.32]). At 150–200 ms the means favour DR but the intervals overlap. With three seeds (s0–s2) the
    intervals separated from 150 ms; seeds 3–5 include the failed seed and two weaker ones.
  - At 0 ms it is about 5% slower (27.87 vs 26.61 s). Its finish rate there (0.75 over six seeds, 0.90 over the
    seeds that learned) is below nominal's 0.98: part of the cost is the failed seed.
  - Both arms use the checkpoint with the best greedy time at 0 ms. With each run's final 20M checkpoint instead
    (seeds 0–2), DR vs nominal at 300 ms is 0.77 [0.67, 0.86] vs 0.11 [0.00, 0.23], so the conclusion does not
    depend on the choice. <!-- TM-CKPT-CHECK -->
- **Other interface gaps** (8 episodes per policy, one policy per seed): observation delay up to 100 ms, observation
  dropout up to 30% (with zero-order hold) and 20% input loss each cost at most 0.21 of finish rate.

**Action history (Theorem 2.2 ablation).** <!-- TM-ABLATION -->
Six latency-DR seeds per arm; learning failure (the seed's best greedy evaluation in training never finished) is
the primary number.

| A01 latency DR arm | Seeds whose best greedy run finishes | Seeds that finish ≥ 0.5 of sampled runs at 0 ms | Finish at 300 ms, 6 seeds [95% CI] |
| --- | --- | --- | --- |
| 8-step history | 5 of 6 | 5 of 6 | 0.69 [0.40, 0.89] |
| a_{t-1} only | 4 of 6 | 2 of 6 | 0.18 [0.00, 0.47] |

- With only a_{t-1}, two of the "learned" seeds are marginal: s3 finishes its best greedy run in 33.9 s but never
  a sampled run; s2 finishes at most 0.23.
- The robustly learned a_{t-1} seed (s0) is as delay-robust as the history policies (0.87 at 300 ms); s4 reaches
  0.20.
- The history's main effect is on learning reliably under randomized delay. Six seeds per arm; the difference in
  robust learning (5 vs 2 of 6) is suggestive, not established.
- **Control arm: nominal training (d = 0) with a_{t-1} only.**
  - All three seeds learned.
  - Delay robustness is the same as with the history: 0.94 / 0.82 / 0.69 / 0.47 / 0.19 at 0 / 100 / 150 / 200 /
    300 ms, against 0.98 / 0.84 / 0.67 / 0.56 / 0.17.
  - So the history helps learning *under randomized delay*, where in-flight keys make an a_{t-1}-only observation
    non-Markov (Theorem 2.2). It does not help learning in general. <!-- /TM-ABLATION -->

**The ARM physics gap (Δf).** The game's own reference drives on this laptop were replayed through TMNF-C open loop.
- Positions are bit-identical for the first 2–3 s.
- Without wall contact they differ by at most 9 cm over 12 s.
- After a wall contact the difference passes 1 m within 2 s and reaches 37 m.

For comparison, the drone's L2F → PyBullet gap (Exp 1) is 0.83 m after 1 s.

**Live game.** One greedy run of the A02 s0 policy per rung:

| | TMNF-C | Live, paused per decision | Live, real time |
| --- | --- | --- | --- |
| Race time | 15.84 s | 15.85 s | 15.90 s |
| First decision with different keys | — | 15 of 317 | 25 of 317 |
| Action delay | 0 | 0 | 10 ms for 97% of decisions, max 40 ms |

The paused run isolates the physics gap: the runs take lines up to 2.7 m apart and still finish 10 ms apart.

<!-- TM-LIVE-RATES -->
**Live finish rates and live delay ladder.** The live game was run in real time with sampled episodes, 3 seeds × 10
episodes per cell. Delay was injected on top of the live loop's own, and the delay of every decision was measured.
Failure rules are the source's (race budget, stuck rule). The source columns are TM Exp 3 on the same policies:
seeds 0–2 of each arm. The live runs predate latency-DR seeds 3–5.

| Arm | Delay (measured) | Live finish [95% CI] | Source finish [95% CI] | Live race time (s) | Source race time (s) |
| --- | --- | --- | --- | --- | --- |
| A02 nominal | 11 ms | 0.97 [0.87, 1.00] | 1.00 [1.00, 1.00] | 17.36 | 17.23 |
| A01 nominal | 10 ms | 0.93 [0.77, 1.00] | 0.98 [0.92, 1.00] | 26.68 | 26.61 |
| A01 nominal | 150 ms | 0.80 [0.57, 1.00] | 0.67 [0.46, 0.92] | 33.87 | 32.35 |
| A01 nominal | 300 ms | 0.20 [0.00, 0.43] | 0.17 [0.00, 0.32] | 46.46 | 46.15 |
| A01 latency DR | 10 ms | 0.90 [0.73, 1.00] | 0.92 [0.77, 1.00] | 27.77 | 28.25 |
| A01 latency DR | 150 ms | 0.90 [0.70, 1.00] | 0.99 [0.96, 1.00] | 27.30 | 27.41 |
| A01 latency DR | 300 ms | 0.83 [0.63, 1.00] | 0.87 [0.76, 0.97] | 29.75 | 28.87 |

- Every live interval overlaps the source's, so TMNF-C with a simulated delay predicts the live game on these
  tracks. On this laptop the ARM physics gap is too small to change a finish rate or race time.
- Latency DR's advantage holds in the real target: 0.83 vs 0.20 at 300 ms.
- The live loop runs in WSL and fell behind wall clock while other jobs used the CPU. The game is stepped tick by
  tick and delays are counted in game ticks, so neither the physics nor the delays are affected.
<!-- /TM-LIVE-RATES -->

## Cross-domain synthesis

**Common delay grid.** Exp 4c re-evaluates the drone students on the Trackmania delay grid (both platforms use 10 ms
ticks). The like-for-like drone policy is the student trained at d = 0 with an action buffer, like the nominal
Trackmania policies. Finish rate (drone: 1 − crash rate) in each platform's source simulator, mean [95% two-level bootstrap CI], 30 episodes per seed and cell; 3 seeds per arm, except 6 for the Trackmania latency-DR arm:

<!-- GRID-TABLE -->
| | 0 ms | 80 ms | 100 ms | 120 ms | 140 ms | 160 ms | 200 ms | 300 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Drone, trained at d = 0 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.71 [0.54, 0.87] | 0.02 [0.00, 0.08] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Drone, latency DR 0–160 ms | 1.00 [1.00, 1.00] | 0.79 [0.63, 0.93] | 0.64 [0.40, 0.89] | 0.39 [0.20, 0.58] | 0.14 [0.06, 0.24] | 0.08 [0.01, 0.18] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Drone, latency DR 0–160 ms, a_{t-1} only | 1.00 [1.00, 1.00] | 0.14 [0.01, 0.34] | 0.03 [0.00, 0.08] | 0.01 [0.00, 0.04] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Drone, latency DR 0–300 ms | 0.12 [0.02, 0.24] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Trackmania A01, trained at d = 0 | 0.98 [0.92, 1.00] | | 0.84 [0.67, 0.98] | | 0.67 [0.46, 0.92] (150 ms) | | 0.56 [0.29, 0.86] | 0.17 [0.00, 0.32] |
| Trackmania A01, latency DR 0–300 ms (6 seeds) | 0.75 [0.43, 0.97] | | 0.79 [0.47, 1.00] | | 0.81 [0.47, 0.99] (150 ms) | | 0.76 [0.44, 0.96] | 0.69 [0.40, 0.89] |
<!-- /GRID-TABLE -->

![Finish rate vs action delay on both platforms](../results/report_evidence/delay_grid_drone_vs_trackmania.png)

The drone students are DAgger students of a geometric expert, not PPO policies. The drone student trained on the
car's 0–300 ms range finishes only 0.12 even at 0 ms in its source (0.99 at 0 ms in the PyBullet target, falling to
0.37 at 100 ms). The drone students were retrained for this 30-episode run, so cells differ from the earlier
6-episode run by more than sampling noise (e.g. trained at d = 0, 100 ms: 0.71 here vs 0.33). With latency DR, the
16-step buffer beats a_{t-1} only (0.79 vs 0.14 at 80 ms), the drone analogue of the Trackmania history ablation. Read with the delay-margin analysis in *Theory and hypotheses*:
- the car behaves like a stable plant that trades speed for delay;
- the quadrotor behaves like an unstable plant whose finish rate collapses between 100 and 160 ms whether or not
  it trains for delay.

**The proposal's cross-domain hypotheses:**

| Hypothesis | Drone | Trackmania | Verdict on the cross-domain phrasing |
| --- | --- | --- | --- |
| H1: nominal PPO "transfers almost losslessly in TM (small latency loss) and degrades sharply on Drone" | Mixed: held-out completion improves in the target while strict clearance falls 0.65 → 0.49/0.37 (Exp 30) | Live game at ~10 ms delay: finish 0.93–0.97 vs 0.98–1.00 in the source, race times within 0.15 s (3 seeds per track). Simulated or injected 100–300 ms: 0.84 → 0.17–0.20 on A01 | **Supported at the live game's small delay; not at large delays.** The drone half is mixed, not "sharp" |
| H2: "dynamics DR improves Drone and leaves TM unchanged; latency DR improves both" | Latency DR unresolved at 20–30 ms target delays (Exp 31); extends the source delay limit only from ~100 to ~140 ms (Exp 4c: 0.39 vs 0.02 at 120 ms, 0.14 vs 0.00 at 140 ms). Corrected full DR fails at the fixed budget | Latency DR at 300 ms: 0.69 vs 0.17 in the source (6 vs 3 seeds; one DR seed never learned) and 0.83 vs 0.20 in the live game (3 seeds each); about 5% slower at 0 ms. Dynamics DR not testable (Δf ≡ 0 by design) | **Latency DR helps where the trained delays are stabilizable and exceed what the nominal policy tolerates**: clearly on Trackmania, marginally on the drone. The dynamics-DR half is untested on Trackmania |
| H3: recurrent students improve sensor-limited transfer "by a similar fraction in both domains" | Supported (Exp 21, 23, 32) | Not run | **Untested** on Trackmania; future work |
| H4: residual fine-tuning closes more drone gap than DR, and "its TM dynamics residual is near zero" | Supported with per-condition adaptation (Exp 30, 32) | Measured physics gap on the ARM live target: zero for 2–3 s, ≤ 9 cm without contact over 12 s, 37 m after a wall contact. No residual trained | **Near zero in free driving, not after contact**, on the ARM target. With intended x86 physics, zero by construction |

## Audit, provenance and limitations

The [audit](FINAL_REPORT_AUDIT.md) independently reproduced 3,600 exact-state/controller evaluation episodes and 540 seed-0 student episodes, all 64 open-loop attribution subsets, and full Experiments 1,2,3,6. It checked 924 final-matrix summaries and all 22 printed target table cells. This supports the tested results; it does not authenticate every historical file or causal explanation. The original episode logs, student GP artifacts and calibration traces were not saved and cannot be reconstructed as historical originals.

New runs save immutable configuration/runtime/source manifests, input hashes, code snapshots, hashed job inventories, actual step counts, training/evaluation episode records, estimator training data, calibration transitions and deployable fitted artifacts. Cache reuse validates configuration identity and artifact contents. Original outputs are preserved; newly generated logs are labeled as new evidence.

- **Trackmania:**
  - Three seeds per arm; seed-to-seed variation is as large as the track effect.
  - Source delays are simulated. The live target is the game under x86 emulation on one ARM laptop, whose physics
    differ slightly from an x86 PC. Upstream TMNF-C validated A01 tick for tick against an x86 replay; we have no x86
    capture of our own.
  - The live real-time loop runs inside WSL and falls behind wall clock under load. The game is still stepped one
    tick at a time, and delays are measured in game ticks.
  - H3 and H4 were not run on Trackmania.
- **Sensor scope:** all sensor bias, delay, dropout and noise are programmed simulator effects. GP success does not establish real PnP or vision fidelity. Calibration “ground truth” is simulator state.
- **Contact scope:** strict clearance is geometric, not physical collision-free racing. A contact-enabled benchmark would change the environment and requires separate validation and evaluation.
- **Source generalization:** GP-only hard-sensor students complete no held-out source episodes; the full-stack variant reaches 0.04. The precise causes are not uniquely identified by these comparisons.
- **Sampling:** seed-bootstrap intervals remain uncertain with few trained seeds. Lap times are conditional on completed laps, and no universal ranking or equivalence follows from overlapping intervals.
- **Attribution:** the motor/delay findings apply to our chosen wrappers, including the added target motor lag, policies and excitation distribution.
- **Theory:** no measured constants turn the conceptual four-way decomposition into a quantitative racing return guarantee.
- **Hardware:** none used. Posterior DR, real-image perception, physical gate contacts and student fine-tuning in a residual-augmented source remain possible extensions.

## Reproduction

From the project root, install the dedicated environment with `cd code`, `pixi install` and `pixi run setup-sims`. Return to the project root for the commands below. Do not use sibling homework environments.

```bash
code/.pixi/envs/default/bin/python -m pytest -q tests
code/.pixi/envs/default/bin/python real_sim/exp31_corrected_thrust_dr.py --workers 8
code/.pixi/envs/default/bin/python real_sim/exp32_frozen_adaptation.py --workers 4
code/.pixi/envs/default/bin/python real_sim/report_evidence.py
```

The new experiment runners place each configuration/code/runtime identity in its own directory under `results/exp31/` or `results/exp32/`; smoke outputs have separate identities and pointers. Original Exp 30 reproduces from the project root with `code/.pixi/envs/default/bin/python real_sim/exp30_final_matrix.py`. Its legacy cache is not provenance-validated; use a clean output area when regenerating it. Its table command prints Markdown to stdout and saves the figure, so writing a Markdown file requires redirection.

A fresh clone lacks ignored binary weights, so published result directories are not valid executable caches on that clone. Use the separate-output reproduction commands in [POST_AUDIT_EXPERIMENTS.md](POST_AUDIT_EXPERIMENTS.md), which also describe regenerating Exp 30 inputs for Exp 32.

Trackmania runs use the TMNF-C build's venv (`code/external/TMNF-C/build/venv`) from WSL or Linux. The commands are
in `tm_sim/runs/` (`round3_queue.sh`, `eval_round3.sh`, `round4_queue.sh`, `live_round4_all.sh`), and their
README maps each script to its result. The drone side of the common grid is `real_sim/exp4c_delay_grid_vs_tm.py`
(Linux setup: `code/tools/setup_drone_sims_linux.sh`).

Training code is in `real_sim/`, the shared simulator wrapper in `code/sims/drone_pair.py`, and report evidence includes JSON-pointer-level claims in `results/report_evidence/claims.csv`. New binary PPO/estimator weights retain the repository's local-only ignore convention; code, numerical summaries, calibration data and hashes support reproduction. The pre-repair report and audit preserve the record of corrections.
