# One Method, Two Racing Worlds — Final Report Draft (Drone Branch)

Revised 2026-11-28 after an independent numerical and implementation audit. The pre-repair draft is preserved in [the archive](archive/FINAL_REPORT_DRAFT_2026-11-28_before_repair.md). This local revision does not update the previously linked external Claude document.

## Abstract

We study quadrotor racing transfer from L2F to a gym-pybullet-drones target wrapper. In the historical five-seed Exp 30 matrix, residual fine-tuning achieved strict gate-clearance completion in all 150 nominal-target episodes on the held-out course. Latency DR had an observed mean of 0.80 versus 0.49 for nominal PPO; uncertainty across trained seeds is wide. Legacy full DR achieved 0.00 at the fixed requested 550k-step budget, and a separate three-seed budget sweep showed recovery with longer training. These results concern clearance thresholds, not physically simulated gate contacts. Sensor-limited GP-corrected students achieved 0.61–0.89 completion across held-out target conditions using a programmed synthetic sensor model. Target-informed methods were separately adapted to each known target condition. The Trackmania transfer experiments remain unrun.

The audit reproduced the principal table and selected underlying experiments, but found that the legacy source thrust randomization compensates steady-state gain changes below saturation. New experiments therefore test uncompensated plant-side thrust randomization and freeze nominal-target adaptations before evaluating unseen perturbations. Their completed results, configurations and per-seed uncertainty are generated in the [evidence appendix](REPORT_EVIDENCE.md); incomplete or smoke runs are not scientific results.

<!-- BEGIN UPDATED RESULT ABSTRACT -->
The ten-seed follow-up qualifies the earlier latency-DR interpretation: nominal-target strict clearance is 0.79 versus nominal PPO 0.64, with paired difference +0.14 [-0.24,+0.51]. In the perturbed target its mean is lower (0.32 versus 0.59). Corrected full DR has no ordinary or strict-clearance completions in either held-out target at this budget.
<!-- END UPDATED RESULT ABSTRACT -->

## Project and setup

The proposal asks whether the same recipe improves racing transfer in an aerial and a ground domain. Only the drone pair currently supplies transfer evidence. The proposal's working-platform fallback does not verify the cross-domain hypotheses.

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

The drone predictions are: H1, nominal PPO degrades in transfer; H2, dynamics and latency randomization improve transfer; H3, recurrent students improve sensor-limited transfer; and H4, target-informed residual fine-tuning outperforms randomization at equal source budget. The proposal's comparisons between both domains remain untested.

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

## Findings by hypothesis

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

## Audit, provenance and limitations

The [audit](FINAL_REPORT_AUDIT.md) independently reproduced 3,600 exact-state/controller evaluation episodes and 540 seed-0 student episodes, all 64 open-loop attribution subsets, and full Experiments 1,2,3,6. It checked 924 final-matrix summaries and all 22 printed target table cells. This supports the tested results; it does not authenticate every historical file or causal explanation. The original episode logs, student GP artifacts and calibration traces were not saved and cannot be reconstructed as historical originals.

New runs save immutable configuration/runtime/source manifests, input hashes, code snapshots, hashed job inventories, actual step counts, training/evaluation episode records, estimator training data, calibration transitions and deployable fitted artifacts. Cache reuse validates configuration identity and artifact contents. Original outputs are preserved; newly generated logs are labeled as new evidence.

- **Trackmania:** the configured local synthetic CTest suite passes 6/6; no live-game transfer experiments or cross-domain hypothesis tests were performed.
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

Training code is in `real_sim/`, the shared simulator wrapper in `code/sims/drone_pair.py`, and report evidence includes JSON-pointer-level claims in `results/report_evidence/claims.csv`. New binary PPO/estimator weights retain the repository's local-only ignore convention; code, numerical summaries, calibration data and hashes support reproduction. The pre-repair report and audit preserve the record of corrections.
