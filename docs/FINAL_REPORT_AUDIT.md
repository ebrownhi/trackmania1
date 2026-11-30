# Audit of the final report draft

> **Disposition:** These findings refer to the archived pre-repair draft. Corrections and new measurements are implemented in [FINAL_REPORT_DRAFT.md](FINAL_REPORT_DRAFT.md), with completed Exp 31/32 evidence in [REPORT_EVIDENCE.md](REPORT_EVIDENCE.md). The original audit observations below remain part of the record.

Audit date: 2026-11-28. Reviewed local HEAD `2d3dbd8` and the previously untracked draft, now preserved at `docs/archive/FINAL_REPORT_DRAFT_2026-11-28_before_repair.md`. Draft line references below refer to that archived version. Original-path input hashes in the preserved `results/report_audit/initial_artifact_checks.json` describe the files at audit time, before the subsequent implementation repairs; they are not assertions that the revised draft and code still have their old hashes.

## Verdict

**The principal Exp 30 table is numerically correct and substantially reproducible. The report should not be submitted unchanged.** I found incorrect interpretations, an inadequately specified mathematical bound, an implementation mismatch in thrust randomization, and several factual or scope errors. I found no evidence of manually invented headline results in the experiments independently rerun here. That finding does not authenticate every historical experiment or establish how every original file was created.

All flights in this project are simulated. In particular, the perception bias is an explicitly programmed synthetic sensor model, not measured camera/PnP data. This is legitimate for a simulation experiment when disclosed; it must not be presented as empirical perception or hardware evidence.

## What was actually verified

| Check | Result | Saved evidence |
| --- | --- | --- |
| Existing fast regression suite, `cd code && pixi run test` | **31 passed**, 6.81 s | Existing tests; command rerun during this audit |
| TMNF-C's configured CTest suite | **6/6 passed** | Existing `code/external/TMNF-C/build`; tests include synthetic assets, not live-game transfer |
| Exp 30 aggregate against all 70 per-job JSON files | **924 metric summaries agree** in mean, population std, sample count and per-seed values | `results/report_audit/artifact_checks.json` |
| Main report table, including bootstrap intervals | **22 target cells agree** to the printed precision; independently recomputed 10,000 seed-bootstrap draws | Same file, `report_table_cells_checked` and `clean_completion_bootstrap` |
| All stored `{mean, std, n, values}` summaries found in original experiment JSONs | **10,882 summaries; no finite-array mean/std inconsistencies** | `results/report_audit/secondary_claim_checks.json` |
| Fresh Exp 30 evaluation from saved policies, bypassing result caches | **120 held-out cells, 3,600 episodes; no metric discrepancies** at absolute tolerance `1e-10` | `results/report_audit/reevaluation_summary.json` and `reevaluation_*_s*.json` |
| GP-only student regeneration | Retrained seed 0's estimator and refit its target GPs for **clean, mid and hard**; reevaluated both courses and all three domains, **18 cells / 540 episodes; no metric discrepancies** | `results/report_audit/student_regeneration_summary.json` and individual files |
| Full Exp 1, 2, 3 and 6 reruns | **No numerical discrepancies** at tolerance `1e-10` | `results/report_audit/theory_reruns_summary.json` and `theory_reruns/` |
| Exp 26 Part A regeneration | Logged six target flights, reran **all 64 physics subsets**, recomputed attributions and bootstrap intervals; **no numerical discrepancies** | `results/report_audit/gap_attribution_rerun_summary.json` and `gap_attribution_rerun/` |
| Other headline calculations | Recomputed privileged-critic win count, student fine-tuning win/loss count, budget results, recurrence comparisons and thrust-map behavior | `secondary_claim_checks.json`, `mechanism_checks.json` |

The fresh Exp 30 evaluation covers nominal, latency DR, full DR, hover-normalized thrust DR, motor-matched source, residual FT, target oracle and classical expert, all five seeds, on `ellipse3d` in source / nominal target / perturbed target. It loads 35 learned policies plus the classical controller. The original evaluator was reused, and its definitions were separately inspected; agreement with that evaluator does not validate an inaccurate label such as physical collision-free racing.

This audit **did not** retrain all PPO policies or independently rerun all 30 experiments. Student regeneration covers three of the 30 student jobs, all GP-only, not every seed or the full-stack variant. Exp 26 Part B and Exp 24 were checked against code and artifacts, not retrained.

## Findings requiring correction

### 1. [P1] “Collision-free” and “touching a gate” describe a clearance proxy as physical contact

**Draft:** lines 9, 24, 85, 111, 149–151, 164.

`real_sim/racing_env.py:328` measures the drone center's distance from a gate center when crossing its plane. A crossing counts as passed at radius ≤ 0.35 m and clean at radius ≤ 0.25 m. `collision_free` is `completed and frame_grazes == 0` (`:377`). The racing task does not install gate collision bodies or query gate contacts. Its crash flag is a separate threshold on track deviation, altitude, inversion and finite position (`:359`).

Thus “clean completion” means all 12 gate crossings over two laps meet the tighter clearance criterion, without triggering those failure thresholds. It does **not** demonstrate zero physical contact, account for the drone's collision geometry, or model the consequences of hitting a frame. The values are genuine outputs of this proxy; their physical interpretation is overstated.

**Correction:** define it as “strict gate-clearance completion (all crossings within 0.25 m of gate center; no simulated gate contacts).” Replace claims about touching/colliding with claims about exceeding this clearance threshold. Physical collision-free conclusions require a different environment and rerun.

### 2. [P1] The stated return-gap theorem is not valid under its listed assumptions

**Draft:** lines 29–33; `docs/THEORY_AND_HYPOTHESES.md:45`–56.

The lag upper bound depends only on action increments and omits the initial actuator error. A direct counterexample satisfies first-order contraction and finite Lipschitz constants:

- Source: `x[t+1] = a[t]`.
- Target: `z[t+1] = β z[t] + (1−β) a[t]`, `x[t+1] = z[t+1]`.
- Shared observed initial state `x[0]=0`, target actuator `z[0]=1`; constant action `a[t]=0`, including its prehistory.
- Identical reward `r(x)=−x`, exact observation, no delay. At equilibrium `z*=a`, the Markov mismatch is zero.

All four proposed upper-bound contributions are zero, including the action-increment lag bound, yet with `β=0.5`, `γ=0.9` the actual return gap is `γβ/(1−γβ) = 0.8181818`. This calculation is recorded in `mechanism_checks.json`.

The source formulation also treats the visible plant state as Markov, while the actual L2F source has hidden rotor dynamics. The document gives the theorem statement but not a proof addressing this mismatch, initialization, the common reward/state assumptions, or the averaging assumptions needed for random-delay products.

**Correction:** present the four mechanisms as a conceptual error decomposition until a valid bound is proved for augmented histories/actuator states with explicit initialization and regularity assumptions. The successful scalar delay-stability and dropout experiments do not prove this general theorem. Do not replace it with a new numerical theorem claim inferred from those experiments.

### 3. [P1] Source “thrust DR” cancels steady-state thrust-gain variation below saturation

**Draft:** lines 52–53, 114, 118, 150.

`code/sims/drone_pair.py:160`–174 scales the source thrust polynomial **and then uses that same scaled polynomial to invert desired force into RPM**. Below clipping, `scaled_polynomial(inverse_scaled_polynomial(F_des)) = F_des`. This compensates the very steady-state thrust-gain uncertainty ostensibly being randomized.

I evaluated scales 0.82 / 1.00 / 1.22 for requested forces `[0.04, 0.05, 0.06, 0.07]` N. All delivered equilibrium force vectors are identical to numerical precision, although RPM setpoints and force ceilings change. Transient behavior and saturation can still change; this is not a claim that the entire arm is identical.

Conversely, the perturbed PyBullet target multiplies `env.KF` while the backend retains its original cached `kf` for the inverse mapping, producing an uncompensated gain error. Training and evaluation therefore do not randomize the same kind of thrust uncertainty.

**Correction:** describe the implemented source factor as recalibrated thrust-curve / authority randomization, and limit H2 conclusions to that implementation. To claim robustness to unknown thrust gain, keep a nominal controller-side inverse while randomizing plant-side coefficients and rerun the affected arms. I did not change the scientific implementation or overwrite its results.

### 4. [P1] Adapted target columns are separately calibrated models, not unseen-target robustness tests

**Draft:** lines 55–59, 83–99, 116, 149.

`real_sim/exp30_final_matrix.py:137`–162 separately calibrates and fine-tunes residual policies for `target_nominal` and `target_perturbed`. Its oracle is also fine-tuned separately for each. Lines 194–199 fit a separate student GP in each target. These are legitimate target-informed comparisons, but the two columns do not deploy one nominal-target adaptation unchanged into a new perturbation.

The held-out **course** is unseen during calibration; the target's thrust/delay condition is not. “It still weakens under a larger shift, so the residual model's coverage limits it” diagnoses a mechanism that this comparison does not isolate. The failure could also reflect calibration, identification or optimization differences.

**Correction:** label these rows “separately adapted per target condition.” State that residual FT uses **one 3.5 s scripted flight plus three racing flights per target, per seed**, and students use three calibration flights per target, per seed. Report the 0.60 result as performance after adaptation to that condition; treat its cause as unresolved. A genuine unseen-perturbation test must reuse the nominal-target policy/GP.

### 5. [P2] “No gain, no harm” and “under-training, not transfer harm” overstate the budget sweep

**Draft:** lines 7, 114, 150, 165.

At the report's fixed budget, full DR has 0.00 strict-clean completion versus nominal PPO's 0.4867 / 0.3733 in the two held-out targets. That is an observed performance loss at equal budget. Exp 24 supports the narrower claim that extending training removes this deficit for the tested full-DR configuration; it does not establish no harm generally or prove under-training is the exclusive cause.

At 1.1M requested steps, Exp 24's full DR scores 1.00 / 1.00, while no-DR scores 1.00 / **0.8667**. They are not numerically equal in both targets until 2.2M. The claim that both targets saturate for all DR variants is also false: at 2.2M, `no_mass` is **0.6667 / 0.3333**, and latency-only is **1.00 / 0.7667** in strict-clean completion.

The 33% lap-time cost is correctly derived: `5.600 / 4.205 − 1 = 33.17%`, for full DR versus no-DR on the held-out nominal target at **2.2M**, not a universal cost at the earliest catch-up point.

**Correction:** “Full DR performs worse at the fixed budget; a three-seed budget sweep shows recovery with longer training. At 2.2M, full DR and no-DR both reach 1.00 strict-clean completion, with full DR laps 33% slower in the nominal target.”

### 6. [P2] The H1 conclusion omits source failures and mixes completion metrics

**Draft:** lines 111 and 151.

For held-out nominal PPO in Exp 30:

| Metric | Source | Nominal target | Perturbed target |
| --- | --- | --- | --- |
| Full-course completion | 0.7200 | 1.0000 | 1.0000 |
| Gate fraction | 0.8922 | 1.0000 | 1.0000 |
| Strict-clean completion | 0.6467 | 0.4867 | 0.3733 |
| Crash flag rate | 0.1200 | 0.0000 | 0.0000 |

“1.00 everywhere” is false across source and targets. Transfer improves ordinary completion and reduces the crash flag while worsening the tighter gate-clearance score. This is mixed transfer, not simply more target crashes/collisions. The two gate-passage thresholds make these outcomes possible.

**Correction:** report the trade-off explicitly. H1's original prediction of sharp degradation is only partially supported and depends on the chosen metric.

### 7. [P2] Motor attribution has the wrong denominator, omitted horizon and overly broad causal wording

**Draft:** lines 9, 112, 148.

The reproduced Exp 26 Part A values are:

- Total 0.5 s position error: **0.195873 m**; all-six-matched residual error: **0.029812 m**.
- Removable difference: **0.166061 m**; motor Shapley contribution: **0.093520 m**.
- Motor share: **56.32% of the removable difference**, or **47.74% of total position error**.
- The quoted 77% attitude share is **76.83% of removable attitude error at 0.1 s**. At 0.5 s the share is 84.51%.

The approximately 170% closed-loop figure is separately recoverable as a **two-group** Shapley calculation over four retrained configurations (motor / all other physics), using training-course target-minus-own-source tracking-error gaps. The gaps are `0.044141` (none), `0.029472` (only motor), `0.134709` (all but motor), and `0.000158` m (all matched). The motor contribution is `0.5 × [(0.044141−0.029472)+(0.134709−0.000158)] = 0.074610 m`, or **169.63%** of the removable gap. Negative attribution to the other group explains why it exceeds 100%. It is not the 64-subset open-loop calculation or a held-out collision result.

Matching only the motor does **not** recover most of the open-loop position gap: error changes from 0.1959 to 0.1819 m. Interactions matter. The training-course closed-loop result supports a local conclusion, not “delay adds nothing” in general; the delay-training comparison changes the trained policy as well.

**Correction:** state denominators, horizons, metric, course, number of seeds and attribution design separately. The open-loop bootstrap resamples overlapping start windows from only six flights; its interval is conditional and does not reflect independent-flight/seed uncertainty.

### 8. [P2] “Latency DR is best without target data” overlooks the expert, a tie and uncertainty

**Draft:** lines 7 and 83; line 113's “ties nominal.”

The classical expert uses no learning/target flights and scores **1.00** in the nominal target; latency DR scores **0.80**, tied with the motor-matched learned source arm. A meaningful restricted claim is that latency DR has the highest observed mean among learned, unmatched source methods. The motor-matched method uses the target motor specification; the hover-normalized method also reads the true target mass (`real_sim/hover_norm.py:27`). Target-information assumptions should be distinguished from target-flight use.

A paired seed-bootstrap diagnostic for latency DR minus nominal PPO on the held-out nominal target gives **+0.3133**, with 95% percentile interval **[−0.1467, +0.7867]**. Five seeds do not establish a statistically resolved advantage. Similarly, 0.40 versus 0.3733 is neither exact equality nor demonstrated equivalence.

**Correction:** report observed means and the precise comparison set. Keep the displayed empirical seed-bootstrap intervals, but explain that `[1.00, 1.00]` is degenerate because all observed seed means equal one; it is not a population guarantee.

### 9. [P2] Method descriptions and equal-budget claims need factual corrections

**Draft:** lines 46, 50, 56, 83, 186.

- The action history is **8**, not 16 (`real_sim/exp10_method_matrix.py:75`, `HIST=8`); saved PPO observation shapes are 56 = 24 + 4×8.
- The target oracle is **source-pretrained target fine-tuning**, not full target training from scratch: it loads the same seed's nominal source checkpoint and trains another nominal 100k target steps.
- Students use a frozen nominal **450k** teacher plus additional DAgger estimator rollouts/training. They do not themselves execute the common 550k PPO recipe. GP-only uses 6×10 estimator-training episodes; full-stack uses 6×16 and a multi-course pool. Thus “every source-trained method uses the same 550k-step recipe” is false when it includes students.
- The PPO budgets are requested, rounded budgets. Saved stage-1 checkpoints record **450,560** base and **552,960** total transitions; the oracle records **550,912** total (four rather than eight parallel environments). Using “approximately 550k” is adequate, but exact interaction-budget equality should not be asserted across all methods.
- After `cd code`, `python real_sim/exp30_final_matrix.py` points to the wrong directory. From the project root use `code/.pixi/envs/default/bin/python real_sim/exp30_final_matrix.py`; the table command prints Markdown to stdout and writes the PNG, so creating `exp30_table.md` requires stdout redirection.

### 10. [P2] Perception results are from an analytic synthetic bias, not actual PnP

**Draft:** lines 23, 58–59, 115, 164.

`real_sim/racing_env.py:84` defines `oblique_pnp_gate_bias` as a hand-specified analytic function of the body-frame gate vector. The wrapper adds this bias and sampled noise to pose. No camera renderer, corner detector or PnP solver generated the reported observations. “Mocap” calibration means privileged simulator ground truth.

The student pipeline is real estimator training and GP fitting on simulated rollouts, not a manually constructed success-rate table. Seed-0 regeneration at every sensor level reproduces it. Nevertheless, its findings establish robustness to this **synthetic bias/noise/delay/dropout family**, not general visual transfer or real PnP error.

**Correction:** say “synthetic gate-relative pose bias motivated by PnP” and “simulator ground-truth calibration.” Do not infer empirical sensor fidelity from GP success against a fixed analytic bias family.

### 11. [P2/P3] Smaller numerical and scope corrections

| Draft location | Problem | Correction |
| --- | --- | --- |
| Line 9 | Student completion range 0.62–0.89 omits perturbed-target mid sensor, **0.606667** | **0.61–0.89**, for the GP-only held-out target cells |
| Line 103 | “Full-stack students score below … in every … cell” leaves metric unspecified | True for **strict-clean completion**. For ordinary completion, mid/nominal full-stack **0.68 exceeds GP-only 0.6533** |
| Line 115 | “GRU beats feed-forward in every target cell” needs its stated held-out scope retained | All **six held-out Exp 21 target cells** improve by 0.3222–0.4722 gate fraction. Across both courses, there is an exception: clean/figure8/perturbed GRU **0.6306 < FF 0.7222** |
| Lines 119, 154 | Spearman 0.84–0.88 versus ≈0.04 lacks metric/population | This is **gate fraction across the pooled exact-state policy set**. Clean-completion correlations are different; pooled policy/seed/budget observations are correlated |
| Lines 122, 134 | Relay period “measured and exact” | **Exactly 4d+2 in the ideal discrete model**; PyBullet is approximate (e.g. d=5: **21.647**, not 22.000 ticks) |
| Line 122 | “Removing a 17× phantom residual” lacks statistic/configuration | Exp 6 body7 training-course mean predicted linear residual magnitude falls **0.119737 → 0.006846 m/s²**, a **17.49× reduction**, not disappearance |
| Lines 131, 155 | More seeds alone presented as correction / universally optimistic earlier students | Exp 23 and 30 also change the teacher checkpoint, calibration policy and calibration rollouts. Hard-sensor completion **increases 0.53 → 0.70**; not every student result drops |
| Line 164 | Hard sensor completes nothing in source | True for **GP-only**. Exp 30 full-stack hard student has source completion **0.04** |
| Line 164 | “11/24 target pairs” lacks metric and independence | **Strict-clean completion**, Exp 28 mid/hard, **24 seed × course × target comparisons**: 11 worse, 6 better, 7 tied. Not 24 independent training seeds |
| Lines 117, 153 | “Helps learning, not transfer” | Privileged critic beats the symmetric critic on **64/66 gate-fraction pairs**, including target cells; it does help transfer relative to that ablation. The separate Exp 21 observer method transfers better; a cross-method comparison does not erase the within-ablation benefit |

The 64/66 and 11/24 counts themselves are correctly derived and were independently recomputed.

## Provenance limits and unresolved evidence

1. **Original episode logs are missing.** Exp 30 stores per-job aggregate metrics, not original episode-level trajectories or terminal records. The audit now records terminal metrics for all 3,600 reevaluated exact-state/controller episodes. These new records are reproductions, not original historical logs.
2. **Cache validation is inadequate.** `_cached` at `real_sim/exp30_final_matrix.py:75` keys only on arm and seed. It does not check requested training budget, `n_eval`, code version, simulator version or checkpoint hash. Rerunning the command with new options can silently reuse old results. The successful cache-bypassing evaluations establish agreement for the checked cells but do not repair the general provenance mechanism.
3. **Exp 30 student estimators and GPs were not saved.** There are no Exp 30 `.pt` student files, and `_student` does not serialize its estimator or GP. Reproduction requires regeneration; three such jobs were tested here. The draft's general statement about local trained weights should not imply every final-matrix student/GP is preserved.
4. **Calibration transitions are not archived for Exp 30.** Residual diagnostics retain `d_hat` / `tau_hat`; student diagnostics retain sample count / RMS, not the full flight data and fitted GP. The flight budgets are established by code, not authenticated historical flight logs.
5. **Historical diagnostic explanations have weaker evidence.** Several shortcut-diagnosis measurements are described as scratch-script results in the existing docs. The v≈0 versus 1.5 m/s anecdote and every causal claim about why a failed student failed were not independently regenerated in this audit. Frame shortcut learning as the supported diagnosis, not a proven unique cause.
6. **Past audits are not authentication.** Matching JSON numbers, or even consistent mean/std arrays, cannot establish that all historical data were produced by the intended code. Replace blanket “all numbers were real” assertions with exactly what was inspected and reproduced.
7. **External publication/public-access status was not checked.** This audit concerns local artifacts and code. It did not verify the linked Claude artifact, GitHub visibility, all cited literature mechanisms, or live-game physics parity. TMNF-C's six local tests are not evidence for tick-for-tick live-game parity.
8. **Proposal scope:** the proposal explicitly permits completing the matrix on the working platform if a live target fails integration. It does not turn the unrun Trackmania hypotheses into verified claims. The draft correctly leaves the cross-domain predictions untested; “complete matrix” should acknowledge different training budgets and the reliance on earlier FF/history/critic ablations rather than implying every ablation is in Exp 30.

For future runs, retain immutable config/version metadata, validated cache keys, checkpoint and input hashes, calibration rollouts, trained estimator/GP artifacts and per-episode outcomes. These are needed to support stronger provenance assertions; they do not justify inventing missing historical records now.

## Suggested replacement for the principal result paragraph

> On the held-out ellipse3d course, residual fine-tuning achieved strict gate-clearance completion in all 150 nominal-target evaluation episodes across five trained seeds (empirical seed-bootstrap interval [1.00, 1.00]). This metric requires all crossings to lie within 0.25 m of gate center; gate contacts are not physically simulated. Each target-informed method was calibrated or fine-tuned separately for each target condition. Latency DR achieved an observed mean of 0.80 versus 0.49 for nominal PPO, tied with motor-matched source training; the classical controller achieved 1.00. Five-seed uncertainty is wide. Full DR achieved 0.00 at the fixed requested 550k-step budget, while a separate three-seed sweep showed recovery with longer training. These conclusions apply to our simulator wrappers, clearance metric and programmed sensor models.

## Reproducing this audit

From the project root, using the existing dedicated environment:

```bash
code/.pixi/envs/default/bin/python real_sim/audit_final_report.py
code/.pixi/envs/default/bin/python real_sim/audit_final_report.py --reevaluate --workers 8
code/.pixi/envs/default/bin/python results/report_audit/scripts/check_secondary_claims.py
code/.pixi/envs/default/bin/python results/report_audit/scripts/check_mechanisms.py
code/.pixi/envs/default/bin/python results/report_audit/scripts/recheck_theory.py
code/.pixi/envs/default/bin/python results/report_audit/scripts/regenerate_students.py
code/.pixi/envs/default/bin/python results/report_audit/scripts/recheck_gap_attribution.py
```

The first command checks stored results and table arithmetic. The second loads saved checkpoints and bypasses Exp 30's caches. The helper scripts are preserved copies of the scripts executed during the audit; their outputs are confined to `results/report_audit/`. The gap-attribution helper creates read-only-use symlinks to existing source-teacher checkpoints in its output directory. No original experimental results, training code or draft prose were replaced to make the checks pass.
