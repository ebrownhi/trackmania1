# Post-audit implementation and experiment protocol

2026-11-28. The original report is archived and original numerical results are retained. Production runs use their own output identities under `results/exp31/` and `results/exp32/`. Smoke runs have separate pointers and are excluded from report generation.

## Implemented additions

1. Corrected report, generated multi-metric/per-seed evidence tables, and a CSV mapping reported metrics to artifact JSON pointers.
2. Versioned configuration/runtime/input/source manifests, source snapshots, artifact hashes, cache validation, actual interaction counts and episode records. Student runs retain estimator training features/labels/commands, weights, calibration transitions and fitted portable GP state. Optional residual calibration archiving is also supported.
3. Explicitly separate source plant thrust coefficients from the controller inverse. `thrust_mapping="nominal"` uses the unrandomized firmware inverse and physical randomized polynomial; `"recalibrated"` preserves historical behavior. Tests check gain changes and identical unrandomized trajectories.
4. Frozen-adaptation experiment with fixed policy checkpoints and serialized/reloaded student estimators/GPs, including target conditions not used in calibration.
5. Withdraw the old general return-gap assertion; provide proofs of a correctly initialized actuator lemma and a scoped augmented-Markov return-gap identity. Regression tests cover the initialization counterexample and changing equilibria.
6. A fixed ten-seed comparison, paired seed uncertainty, and joint completion / clearance / crash / speed reporting. Undefined lap medians retain explicit finite counts.

Physical contact-enabled gate racing and actual image/PnP sensing are distinct extensions, not part of these six repairs. The corrected report explicitly limits its claims to geometric clearance and programmed synthetic sensor effects.

## Exp 31: uncompensated thrust DR

Four methods are run on seeds **0–9**, fixed before looking at new-arm results:

- nominal source PPO;
- latency DR, episode delay uniform over 0–4 ticks;
- legacy full DR, recalibrated controller inverse;
- corrected full DR, nominal controller inverse.

Full DR samples mass scale 0.82–1.18, thrust scale 0.82–1.22, motor rise scale 0.35–1.4 and fall scale 0.10–1.4, independently and uniformly per episode, plus delay 0–4. This tests the implemented prior, including challenging low-authority samples; it does not establish that this is an optimal prior.

Every arm requests 450k transitions at smoothness λ=0.02 and 100k at λ=0.20, using the same PPO architecture/hyperparameters, eight vector environments and source training course. Actual transition counts are saved. Evaluation uses 30 episodes on each of figure8/ellipse3d crossed with original source, nominal target and perturbed target. Starts have the same small randomized initial perturbations and fixed starting gate as the original protocol. No target training data are used by these four arms.

The primary endpoint is ellipse3d nominal-target strict gate-clearance completion. Three contrasts are fixed in the manifest: latency minus nominal, corrected full DR minus legacy full DR, and corrected full DR minus nominal. All other cells are secondary. Seed-bootstrap intervals for these contrasts are descriptive, unadjusted for multiple comparisons. Success-dependent stopping, seed omission and selecting a winning budget are not allowed. Seeds 0–4 repeat historical seed identities and must not be presented as previously unseen confirmation or added to the old five seeds as 15 independent seeds.

## Exp 32: frozen adaptation

Use seeds 0–4 and 30 evaluation episodes per cell. Policies see both courses, with ellipse3d held out from calibration/training.

| Target condition | kf scale | Action delay (ticks) | Target calibration available? |
| --- | --- | --- | --- |
| nominal | 1.00 | 2 | Yes |
| perturbed | 1.20 | 3 | Yes, separate comparison |
| unseen_delay4 | 1.00 | 4 | No |
| unseen_low_thrust | 0.85 | 2 | No |

“Unseen” means unused in target calibration; it does not assert that the parameter value lies outside every source randomization prior.

Exact-state variants load fixed Exp 30 checkpoints: nominal source PPO, nominal-target residual FT and perturbed-target residual FT. Each is evaluated unchanged across all four conditions. Their original training/calibration transitions were not archived; the input checkpoint hashes establish which deployed policies this experiment evaluates, not complete historical calibration provenance.

For every clean/mid/hard sensor and seed, regenerate the GP-only estimator with the frozen Exp 30 nominal base teacher and the original six-iteration, ten-rollout-per-iteration DAgger recipe. Save its training data and estimator weights. Collect three calibration flights on figure8 separately in nominal and perturbed conditions; save truth states, commanded and applied actions, observations, GP features/labels/fit indices and posterior parameters. Reload estimator and GP state before evaluation.

Compare the uncorrected student, the nominal-calibrated GP frozen across all conditions, and a condition-calibrated GP on the **two known conditions only**. There is no condition-calibrated score for unseen conditions because no such flights were collected. Estimator weights and the selected GP are fixed throughout every evaluation episode and condition. No evaluation-state ground truth is fed to the estimator or teacher's velocity slot.

## Provenance and reproducibility

`RunStore` assigns a content-derived identity from config, implementation hashes, runtime versions/external-source revisions and input checkpoint hashes. Exact source files are also snapshotted. A sealed job includes an inventory of every artifact and its SHA-256; loading rejects changed, missing or added job artifacts. Changing a configuration or implementation produces a different run identity, never reuse of an old unqualified arm/seed cache. Mutation of code/input checkpoints during a running job fails integrity checking.

Per-episode evaluation logs contain reset seeds, actual steps, terminal causes, completed/strict-completed flags, gate errors, lap times and track error. Training episode logs and model step counters account for PPO interactions. DAgger archives account for both accepted training sequences and discarded short rollouts through its episode log and total source-step count. These are new records and are not substituted for missing historical data.

PPO and estimator binary weights follow the existing `results/**/*.zip` / `*.pt` ignore convention and stay local. Their hashes, generation code, configuration, training/calibration records and fitted GP arrays accompany the numerical results. Resume of a sealed local job requires the local binary artifacts too; missing binaries are rejected, not treated as a valid cache. A fresh clone can regenerate the experiment with the dedicated simulator environment; Exp 32 additionally requires generating the original Exp 30 input checkpoints first.

The report generator reads only completed production summaries and does not infer missing results from partial or smoke runs. It reports original and new protocols separately. `results/report_evidence/ledger_validation.json` records whether every numeric ledger reference resolves exactly to its source artifact.

## Reproducing from a fresh clone without ignored weights

The published numerical records and seals are versioned, while PPO/estimator binaries are intentionally ignored. A clone therefore contains result directories that are incomplete **as executable caches**. The validator correctly rejects those caches; do not fabricate missing files or weaken hash checks. Use a separate reproduction directory instead:

```bash
code/.pixi/envs/default/bin/python results/provenance_validation/run_fresh.py --experiment 30 --output results/reproductions/exp30 -- --workers 8
code/.pixi/envs/default/bin/python results/provenance_validation/run_fresh.py --experiment 31 --output results/reproductions/exp31 -- --workers 8
code/.pixi/envs/default/bin/python results/provenance_validation/run_fresh.py --experiment 32 --inputs results/reproductions/exp30 --output results/reproductions/exp32 -- --workers 4
```

The first command regenerates the legacy input checkpoints required by Exp 32. It can be skipped when those checkpoints already exist locally; use their actual directory with `--inputs`. The helper initializes input/output locations in spawned workers and preserves published production directories. New reproduction outputs are inspected separately; the report generator continues to reference the published production runs unless deliberately updated.
