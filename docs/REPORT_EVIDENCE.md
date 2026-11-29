# Report evidence appendix

Generated from stored artifacts by `real_sim/report_evidence.py`. Intervals resample training-seed means (10,000 percentile-bootstrap draws). Std is across seeds, not SEM. Episode counts do not replace the number of independently trained seeds. A [1,1] bootstrap interval is an empirical degenerate interval, not a population guarantee.

## Metric and budget definitions

Strict gate-clearance completion requires all 12 crossings within 0.25 m of gate center. Ordinary completion allows 0.35 m. Physical gate contacts are not simulated. Crash is a threshold failure (track deviation, altitude, inversion or nonfinite position). Lap time below is the mean of finite per-seed lap medians, conditional on completed laps; a lap can come from an incomplete episode.

Exp 30 used five training seeds and 30 evaluation episodes per cell. Its student teachers used 450,560 source transitions plus separate estimator training. Exact-state source arms used 552,960 total transitions; the source-pretrained target FT reference used 450,560 source plus 100,352 target transitions. Residual FT and student GPs were separately adapted to each known target condition.

## Historical Exp 30: per-seed outcomes

| Method | Domain | Completion | Strict gate completion [95% CI] | Crash | Mean seed lap median (s) | Seed strict-completion values |
| --- | --- | --- | --- | --- | --- | --- |
| Nominal PPO | source_l2f | 0.72 | 0.65 [0.26, 0.99] | 0.12 | 4.95 (n=4) | 0.300, 0.000, 1.000, 1.000, 0.933 |
| Nominal PPO | target_nominal | 1.00 | 0.49 [0.10, 0.87] | 0.00 | 5.16 (n=5) | 0.000, 0.367, 1.000, 1.000, 0.067 |
| Nominal PPO | target_perturbed | 1.00 | 0.37 [0.15, 0.68] | 0.00 | 4.98 (n=5) | 0.200, 0.200, 0.967, 0.433, 0.067 |
| Latency DR | source_l2f | 1.00 | 1.00 [1.00, 1.00] | 0.00 | 5.41 (n=5) | 1.000, 1.000, 1.000, 1.000, 1.000 |
| Latency DR | target_nominal | 1.00 | 0.80 [0.40, 1.00] | 0.00 | 5.53 (n=5) | 1.000, 0.000, 1.000, 1.000, 1.000 |
| Latency DR | target_perturbed | 0.71 | 0.40 [0.00, 0.80] | 0.00 | 5.35 (n=5) | 0.000, 0.000, 1.000, 0.000, 1.000 |
| Legacy full DR | source_l2f | 0.20 | 0.19 [0.00, 0.58] | 0.00 | 6.54 (n=4) | 0.967, 0.000, 0.000, 0.000, 0.000 |
| Legacy full DR | target_nominal | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 6.92 (n=4) | 0.000, 0.000, 0.000, 0.000, 0.000 |
| Legacy full DR | target_perturbed | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 6.83 (n=4) | 0.000, 0.000, 0.000, 0.000, 0.000 |
| Hover-normalized thrust DR | source_l2f | 0.40 | 0.40 [0.00, 0.80] | 0.00 | 5.60 (n=4) | 1.000, 0.000, 1.000, 0.000, 0.000 |
| Hover-normalized thrust DR | target_nominal | 0.40 | 0.00 [0.00, 0.00] | 0.00 | 5.91 (n=3) | 0.000, 0.000, 0.000, 0.000, 0.000 |
| Hover-normalized thrust DR | target_perturbed | 0.58 | 0.58 [0.18, 0.98] | 0.00 | 5.63 (n=4) | 1.000, 0.000, 1.000, 0.900, 0.000 |
| Motor-matched source | source_l2f | 0.00 | 0.00 [0.00, 0.00] | 0.98 | — | 0.000, 0.000, 0.000, 0.000, 0.000 |
| Motor-matched source | target_nominal | 0.99 | 0.80 [0.40, 1.00] | 0.00 | 4.99 (n=5) | 1.000, 1.000, 1.000, 0.000, 1.000 |
| Motor-matched source | target_perturbed | 0.80 | 0.20 [0.00, 0.60] | 0.00 | 4.82 (n=4) | 0.000, 0.000, 1.000, 0.000, 0.000 |
| Residual fine-tuning | source_l2f | 0.88 | 0.82 [0.51, 1.00] | 0.08 | 5.08 (n=5) | 0.233, 0.867, 1.000, 1.000, 1.000 |
| Residual fine-tuning | target_nominal | 1.00 | 1.00 [1.00, 1.00] | 0.00 | 5.22 (n=5) | 1.000, 1.000, 1.000, 1.000, 1.000 |
| Residual fine-tuning | target_perturbed | 1.00 | 0.60 [0.20, 1.00] | 0.00 | 5.09 (n=5) | 1.000, 0.000, 1.000, 1.000, 0.000 |
| Source-pretrained target FT | source_l2f | 0.21 | 0.20 [0.00, 0.60] | 0.63 | 5.06 (n=2) | 0.000, 0.000, 1.000, 0.000, 0.000 |
| Source-pretrained target FT | target_nominal | 1.00 | 1.00 [1.00, 1.00] | 0.00 | 4.88 (n=5) | 1.000, 1.000, 1.000, 1.000, 1.000 |
| Source-pretrained target FT | target_perturbed | 1.00 | 1.00 [1.00, 1.00] | 0.00 | 4.74 (n=5) | 1.000, 1.000, 1.000, 1.000, 1.000 |
| Classical expert | source_l2f | 0.00 | 0.00 [0.00, 0.00] | 0.97 | — | 0.000, 0.000, 0.000, 0.000, 0.000 |
| Classical expert | target_nominal | 1.00 | 1.00 [1.00, 1.00] | 0.00 | 4.52 (n=5) | 1.000, 1.000, 1.000, 1.000, 1.000 |
| Classical expert | target_perturbed | 0.30 | 0.00 [0.00, 0.00] | 0.00 | 4.19 (n=5) | 0.000, 0.000, 0.000, 0.000, 0.000 |
| GP-only student, clean | source_l2f | 0.21 | 0.20 [0.00, 0.60] | 0.66 | 5.96 (n=3) | 0.000, 0.000, 1.000, 0.000, 0.000 |
| GP-only student, clean | target_nominal | 0.89 | 0.44 [0.08, 0.81] | 0.00 | 5.35 (n=5) | 1.000, 0.133, 0.133, 0.933, 0.000 |
| GP-only student, clean | target_perturbed | 0.73 | 0.29 [0.11, 0.45] | 0.00 | 5.30 (n=5) | 0.167, 0.400, 0.300, 0.567, 0.000 |
| GP-only student, mid | source_l2f | 0.17 | 0.11 [0.00, 0.34] | 0.77 | 5.62 (n=2) | 0.000, 0.000, 0.567, 0.000, 0.000 |
| GP-only student, mid | target_nominal | 0.65 | 0.37 [0.11, 0.64] | 0.00 | 5.46 (n=5) | 0.767, 0.467, 0.033, 0.600, 0.000 |
| GP-only student, mid | target_perturbed | 0.61 | 0.25 [0.05, 0.53] | 0.00 | 5.27 (n=5) | 0.800, 0.000, 0.067, 0.267, 0.100 |
| GP-only student, hard | source_l2f | 0.00 | 0.00 [0.00, 0.00] | 0.99 | — | 0.000, 0.000, 0.000, 0.000, 0.000 |
| GP-only student, hard | target_nominal | 0.70 | 0.39 [0.06, 0.71] | 0.00 | 5.75 (n=5) | 0.833, 0.300, 0.000, 0.800, 0.000 |
| GP-only student, hard | target_perturbed | 0.62 | 0.13 [0.03, 0.25] | 0.00 | 5.47 (n=5) | 0.367, 0.033, 0.000, 0.133, 0.100 |

## Exp 31: corrected thrust DR and ten-seed comparison

Run `c4eb588bb4e228c5`; 40 fresh jobs, 7200 evaluation episodes. Requested 450,000+100,000 source transitions. Seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Every seed and arm is retained. Seeds 0–4 repeat known historical seed identities; this is not a blinded confirmatory study. Corrected full DR uses a nominal controller inverse with independently randomized plant coefficients.

| Arm | Held-out domain | Completion | Strict gate completion [95% CI] | Crash | Mean seed lap median (s) |
| --- | --- | --- | --- | --- | --- |
| Corrected full DR | source_l2f | 0.00 | 0.00 [0.00, 0.00] | 0.03 | 6.75 (n=8) |
| Corrected full DR | target_nominal | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 7.14 (n=8) |
| Corrected full DR | target_perturbed | 0.00 | 0.00 [0.00, 0.00] | 0.07 | 7.35 (n=5) |
| Latency DR | source_l2f | 0.80 | 0.80 [0.50, 1.00] | 0.11 | 5.22 (n=10) |
| Latency DR | target_nominal | 0.90 | 0.79 [0.50, 1.00] | 0.00 | 5.51 (n=10) |
| Latency DR | target_perturbed | 0.59 | 0.32 [0.07, 0.59] | 0.00 | 5.42 (n=10) |
| Legacy full DR | source_l2f | 0.37 | 0.23 [0.00, 0.49] | 0.00 | 6.37 (n=9) |
| Legacy full DR | target_nominal | 0.01 | 0.00 [0.00, 0.00] | 0.00 | 6.66 (n=9) |
| Legacy full DR | target_perturbed | 0.10 | 0.00 [0.00, 0.00] | 0.00 | 6.67 (n=7) |
| Nominal PPO | source_l2f | 0.56 | 0.52 [0.23, 0.81] | 0.35 | 4.93 (n=8) |
| Nominal PPO | target_nominal | 1.00 | 0.64 [0.35, 0.90] | 0.00 | 5.16 (n=10) |
| Nominal PPO | target_perturbed | 0.95 | 0.59 [0.32, 0.84] | 0.00 | 5.07 (n=10) |

### Paired seed differences

Differences are treatment minus control in strict gate completion. The held-out nominal target is the primary endpoint; other cells are secondary. Three prespecified contrasts are shown without a multiple-comparison correction; intervals are descriptive.

| Treatment − control | Domain | Difference [95% CI] | Per-seed differences |
| --- | --- | --- | --- |
| latency_dr − nominal | source_l2f | 0.28 [-0.12, 0.65] | 0.700, 1.000, 0.000, 0.000, 0.067, 1.000, -1.000, 0.000, 0.000, 1.000 |
| latency_dr − nominal | target_nominal | 0.14 [-0.24, 0.51] | 1.000, -0.367, 0.000, 0.000, 0.933, 0.867, -1.000, 0.000, 0.000, 0.000 |
| latency_dr − nominal | target_perturbed | -0.27 [-0.58, 0.07] | -0.200, -0.200, 0.033, -0.433, 0.933, 0.000, -1.000, -1.000, -0.267, -0.533 |
| corrected_full_dr − legacy_full_dr | source_l2f | -0.23 [-0.49, 0.00] | -0.967, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, -0.300, -1.000, 0.000 |
| corrected_full_dr − legacy_full_dr | target_nominal | 0.00 [0.00, 0.00] | 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000 |
| corrected_full_dr − legacy_full_dr | target_perturbed | 0.00 [0.00, 0.00] | 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000 |
| corrected_full_dr − nominal | source_l2f | -0.52 [-0.81, -0.23] | -0.300, 0.000, -1.000, -1.000, -0.933, 0.000, -1.000, 0.000, -1.000, 0.000 |
| corrected_full_dr − nominal | target_nominal | -0.64 [-0.90, -0.35] | 0.000, -0.367, -1.000, -1.000, -0.067, 0.000, -1.000, -1.000, -1.000, -1.000 |
| corrected_full_dr − nominal | target_perturbed | -0.59 [-0.84, -0.32] | -0.200, -0.200, -0.967, -0.433, -0.067, 0.000, -1.000, -1.000, -1.000, -1.000 |

## Exp 32: frozen adaptations

Run `a7f23a4b1449b623`; seeds [0, 1, 2, 3, 4]. A nominal-frozen policy or GP is never updated in the perturbed or unseen evaluation conditions. Known conditions: nominal (kf 1.0, delay 2), perturbed (kf 1.2, delay 3). Additional unseen conditions: delay 4 at kf 1.0, and kf 0.85 at delay 2. All rows use held-out ellipse3d below. Students use a synthetic analytic bias and simulated ground-truth calibration.

| Family | Variant | Target condition | Completion | Strict gate completion [95% CI] | Crash |
| --- | --- | --- | --- | --- | --- |
| exact | nominal_frozen | nominal | 1.00 | 1.00 [1.00, 1.00] | 0.00 |
| exact | nominal_frozen | perturbed | 1.00 | 0.60 [0.20, 1.00] | 0.00 |
| exact | nominal_frozen | unseen_delay4 | 1.00 | 1.00 [1.00, 1.00] | 0.00 |
| exact | nominal_frozen | unseen_low_thrust | 1.00 | 0.80 [0.40, 1.00] | 0.00 |
| exact | nominal_source | nominal | 1.00 | 0.49 [0.10, 0.87] | 0.00 |
| exact | nominal_source | perturbed | 1.00 | 0.37 [0.15, 0.68] | 0.00 |
| exact | nominal_source | unseen_delay4 | 0.99 | 0.60 [0.22, 0.97] | 0.00 |
| exact | nominal_source | unseen_low_thrust | 1.00 | 0.52 [0.12, 0.92] | 0.00 |
| exact | perturbed_frozen | nominal | 1.00 | 0.80 [0.40, 1.00] | 0.00 |
| exact | perturbed_frozen | perturbed | 1.00 | 0.60 [0.20, 1.00] | 0.00 |
| exact | perturbed_frozen | unseen_delay4 | 1.00 | 0.80 [0.40, 1.00] | 0.00 |
| exact | perturbed_frozen | unseen_low_thrust | 1.00 | 0.59 [0.19, 0.99] | 0.00 |
| student_clean | condition_calibrated | nominal | 0.89 | 0.44 [0.08, 0.81] | 0.00 |
| student_clean | condition_calibrated | perturbed | 0.74 | 0.28 [0.11, 0.45] | 0.00 |
| student_clean | nominal_frozen | nominal | 0.89 | 0.44 [0.08, 0.81] | 0.00 |
| student_clean | nominal_frozen | perturbed | 0.63 | 0.27 [0.02, 0.55] | 0.00 |
| student_clean | nominal_frozen | unseen_delay4 | 0.72 | 0.24 [0.01, 0.62] | 0.00 |
| student_clean | nominal_frozen | unseen_low_thrust | 0.59 | 0.05 [0.01, 0.10] | 0.01 |
| student_clean | uncorrected | nominal | 0.00 | 0.00 [0.00, 0.00] | 0.01 |
| student_clean | uncorrected | perturbed | 0.00 | 0.00 [0.00, 0.00] | 0.04 |
| student_clean | uncorrected | unseen_delay4 | 0.01 | 0.00 [0.00, 0.00] | 0.21 |
| student_clean | uncorrected | unseen_low_thrust | 0.00 | 0.00 [0.00, 0.00] | 0.73 |
| student_hard | condition_calibrated | nominal | 0.69 | 0.38 [0.05, 0.71] | 0.00 |
| student_hard | condition_calibrated | perturbed | 0.63 | 0.15 [0.07, 0.26] | 0.00 |
| student_hard | nominal_frozen | nominal | 0.69 | 0.38 [0.05, 0.71] | 0.00 |
| student_hard | nominal_frozen | perturbed | 0.50 | 0.11 [0.03, 0.26] | 0.03 |
| student_hard | nominal_frozen | unseen_delay4 | 0.41 | 0.09 [0.00, 0.22] | 0.06 |
| student_hard | nominal_frozen | unseen_low_thrust | 0.19 | 0.03 [0.00, 0.10] | 0.06 |
| student_hard | uncorrected | nominal | 0.02 | 0.00 [0.00, 0.00] | 0.07 |
| student_hard | uncorrected | perturbed | 0.00 | 0.00 [0.00, 0.00] | 0.24 |
| student_hard | uncorrected | unseen_delay4 | 0.00 | 0.00 [0.00, 0.00] | 0.44 |
| student_hard | uncorrected | unseen_low_thrust | 0.00 | 0.00 [0.00, 0.00] | 0.64 |
| student_mid | condition_calibrated | nominal | 0.68 | 0.38 [0.12, 0.64] | 0.00 |
| student_mid | condition_calibrated | perturbed | 0.61 | 0.23 [0.05, 0.52] | 0.00 |
| student_mid | nominal_frozen | nominal | 0.68 | 0.38 [0.12, 0.64] | 0.00 |
| student_mid | nominal_frozen | perturbed | 0.55 | 0.03 [0.00, 0.05] | 0.00 |
| student_mid | nominal_frozen | unseen_delay4 | 0.49 | 0.09 [0.01, 0.17] | 0.02 |
| student_mid | nominal_frozen | unseen_low_thrust | 0.31 | 0.10 [0.00, 0.26] | 0.05 |
| student_mid | uncorrected | nominal | 0.01 | 0.00 [0.00, 0.00] | 0.02 |
| student_mid | uncorrected | perturbed | 0.00 | 0.00 [0.00, 0.00] | 0.22 |
| student_mid | uncorrected | unseen_delay4 | 0.00 | 0.00 [0.00, 0.00] | 0.34 |
| student_mid | uncorrected | unseen_low_thrust | 0.00 | 0.00 [0.00, 0.00] | 0.69 |

## Data lineage

The accompanying `results/report_evidence/claims.csv` maps numeric metric claims to JSON pointers, units and sample counts. New runs contain immutable manifests, hashed job inventories, training/evaluation episode records, and source snapshots. Student runs additionally retain estimator training data, estimator weights, calibration flight transitions and portable GP posterior state. Binary PPO/estimator weights follow the repository’s existing local-only ignore rules; the manifests record their hashes and the runners regenerate them. Original missing logs are not retroactively filled in.
