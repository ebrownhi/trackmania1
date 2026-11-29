# One Method, Two Racing Worlds — Final Report Draft (Drone Branch)

Draft as of 2026-11-28. Also published as a Claude Doc: https://claude.ai/artifact/GG1kmzSyHU9YLQ26PZnFar

## Abstract

We trained quadrotor racing policies in one simulator (L2F) and deployed them, without retraining, in another (gym-pybullet-drones), across 30 experiments over 2026-11-25 to 2026-11-27. The main result is that residual fine-tuning on a few target flights is the only method trained in the source that completes the target course cleanly on every seed (1.00 [1.00, 1.00] clean completion, nominal target, 5 seeds × 30 episodes). Among methods that use no target data, latency randomization is best (0.80 clean vs 0.49 for plain PPO); full dynamics randomization fails at our 550k-step budget (0.00) because it is under-trained, not because it harms transfer.

The drone gap is mostly a dynamics gap, not an interface gap: L2F's slow motor model accounts for 56% of open-loop prediction error, and matching it alone recovers most of the closed-loop gap. Sensor-limited recurrent students complete the held-out course in the target at every sensor level (0.62–0.89 completion, no crashes), but rarely without touching a gate (clean completion ≤ 0.44). Trackmania, the second half of the proposal, was paused on 2026-11-25; the drone branch completes the proposal's method matrix on its own.

## Project and setup

The question: does one sim-to-sim recipe transfer racing skill across two very different worlds, a quadrotor and a racing game? Only the drone pair has results.

| Part | Choice |
| --- | --- |
| Source simulator | L2F (Learning to Fly), Crazyflie preset, T/W ≈ 1.47, 55 ms rise / 249 ms fall motor model |
| Target simulator | gym-pybullet-drones CF2X (27 g, T/W 2.25) in our `PyBulletBackend`, which adds a 30 ms motor lag |
| Target domains | `target_nominal`: 2-tick action delay. `target_perturbed`: thrust coefficient kf × 1.20 and 3-tick delay |
| Control | Collective thrust + body rates (CTBR) at 100 Hz, inner rate loop at 500 Hz, same on both sides |
| Task | 6-gate 3D racing; trained on `figure8`, tested also on held-out `ellipse3d` |
| Learner | stable-baselines3 PPO: 450k steps at smoothness penalty λ = 0.02, then 100k at λ = 0.20 (550k total) |
| Sensor levels (students) | clean (0-tick delay, 0% dropout), mid (1, 10%), hard (2, 20%); no velocity, 2 cm position noise, gate-pose (PnP) bias |
| Metrics | Gate completion, clean completion (all gates, no collision), median lap time; 95% seed-bootstrap CIs |
| Compute | One 15-CPU laptop; pixi environment |

## Theory and hypotheses

We model both pairs as one delayed, partially observed MDP with a hidden actuator state (motor speeds) and delayed, dropped, biased sensors. The return gap then splits into four terms: Markov dynamics mismatch, unmodeled actuator lag, interface delay, and observation error (`docs/THEORY_AND_HYPOTHESES.md`, Theorem 1.2):

$$|J_T(\pi) - J_S(\pi)| \le \frac{1}{1-\gamma}\left(\mathcal{E}_{\mathrm{markov}} + \mathcal{E}_{\mathrm{lag}} + \mathcal{E}_{\mathrm{delay}} + \mathcal{E}_{\mathrm{obs}}\right)$$

The lag and delay terms both scale with action chattering E‖a_t − a_{t−1}‖, which motivates the smoothness penalty. Supporting results we derived and checked before training: a delay stability limit g_crit(d) = 2 sin(π / (2(2d+1))), zero-order hold as geometric staleness under dropout, the previous action as an insufficient statistic for delay ≥ 2, and a "phantom residual" that appears when a residual model is fitted without delay alignment.

The proposal's four hypotheses, drone halves:

1. **H1:** a nominal PPO policy degrades sharply in the target.
2. **H2:** randomizing dynamics and latency in the source improves target performance.
3. **H3:** recurrent students distilled under randomization transfer better with limited sensors.
4. **H4:** residual fine-tuning on a few target flights beats randomization.

The cross-domain halves ("near-lossless", "similar fraction in both domains", "near-zero residual in Trackmania") need Trackmania and remain untested.

## Methods compared

Every source-trained method uses the same 550k-step PPO recipe; methods that use target data start from the same seed's 450k nominal checkpoint.

| Method | Uses target data? | How it is built |
| --- | --- | --- |
| Nominal PPO | No | Plain L2F, exact state plus a 16-action history buffer |
| Latency DR | No | Action delay d ~ U{0..4} each episode |
| Full DR | No | Mass, thrust, motor lag and latency randomized together |
| Hover-normalized thrust DR | No | Thrust = T_hover · (1 + k·a), so thrust DR does not move the hover point (SimpleFlight) |
| Motor-matched source | No (needs the motor spec) | L2F with only its motor model set to the target's 30 ms lag (Exp 26) |
| Residual fine-tuning (Swift-style) | ~a few target flights | Calibrate the target delay and motor lag, fit a body-frame k-NN residual on target transitions, add it to L2F, fine-tune 100k steps there |
| Target oracle | Full target training | 100k PPO steps directly in the target |
| Classical expert | No learning | Hand-tuned geometric racing controller, fixed gains |
| Sensor-limited student, GP-only | 3 calibration flights | Track-free GRU velocity estimator (Exp 21) + frozen exact-state teacher + Gaussian-process correction of the gate-pose bias |
| Sensor-limited student, full stack | 3 calibration flights | GP-only plus multi-track estimator training and delay compensation (Exp 23 F1 + F2) |

The track-free estimator sees only body-frame position differences, a fresh-packet flag, attitude and rates, so it cannot learn "position on the course → typical velocity" (the shortcut that broke the first students, below).

## What was done

Thirty experiments in eight rounds, plus two audits and a literature scan, over three days. Rounds 3–4 (Exp 10–18) were by another contributor and were audited, not authored, in this work.

| Date | Round | Experiments | What it established |
| --- | --- | --- | --- |
| 2026-11-27 | 8: final matrix | Exp 30 | Every main method under one protocol, 5 seeds × 30 episodes; the report's main table |
| 2026-11-27 | Audit 2 | Exp 11–18 | Numbers match their JSON; six of seven headline claims overstated (see Audits) |
| 2026-11-26/27 | 7: gap attribution | Exp 25–29 | Predictivity, per-factor gap attribution, hover-normalized DR, student RL fine-tuning, applied-action readback |
| 2026-11-26 | Literature scan | — | Four agents; ranked follow-up ideas in `docs/FOLLOWUP_RIFFS_ROUND2.md` |
| 2026-11-26 | 6: remaining gaps | Exp 22–24 | Privileged critic (fair rerun), student full-course completion, DR budget sweep |
| 2026-11-26 | 5: audit follow-ups | Exp 19–21 | Leave-one-out DR ablation; sensor-limited failure diagnosed and fixed |
| 2026-11-26 | Audit 1 | Exp 1–18 | "Drone side is done" was mostly right; sensor-limited half of Exp 10 undocumented, two ablations missing |
| 2026-11-26 | 3–4 (other contributor) | Exp 10–18 | Method matrix (Exp 10) and literature riffs (smoothing, chunking, Neural-Fly, ASAP/MOPO, DORAEMON, bootstrapped Swift) |
| 2026-11-25 | 2: retests | Exp 5b, 7b, 7c, 9 | H1/H3/H4 retests; PPO residual fine-tuning; GP bias residual |
| 2026-11-25 | 1: theory checks | Exp 1–8 | Shared L2F/PyBullet CTBR stack; each lemma tested on the real simulators |
| 2026-11-25 | Setup | — | Simulators installed, pixi env, `setup_sims.sh`, tests, git repo |

## Main results: Exp 30

Exp 30 reran every main method under one protocol: 5 seeds, 30 evaluation episodes per cell, 550k source steps, 95% CIs from a bootstrap over seed means. Residual fine-tuning is the only source-trained method at 1.00 [1.00, 1.00] clean completion in the nominal target; latency DR leads the methods that use no target data.

Clean completion (all gates, no collision), held-out `ellipse3d`, mean of 5 seeds [95% CI]. Students are the GP-only variant; * uses target flights or target training.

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

![Exp 30 final matrix](../results/real_sim/exp30_final_matrix.png)

What the table does not show: in the L2F source, residual FT keeps 0.82 clean completion and latency DR 1.00, while the oracle (0.20), the motor-matched source (0.00) and the classical expert (0.00) lose it. On the training course (`figure8`), residual FT is 1.00 in both targets. The full-stack students score below the GP-only ones in every held-out target cell. Full per-cell tables with lap times are in `results/real_sim/exp30_table.md`.

## Findings by hypothesis

Three of four drone predictions hold; H2 holds for latency but not for dynamics randomization. Numbers are held-out `ellipse3d`, Exp 30, unless noted.

| Claim | Verdict | Evidence | Experiments |
| --- | --- | --- | --- |
| H1: nominal PPO degrades in the target | Partly | Passes every gate (completion 1.00) but clean completion falls 0.65 → 0.49 (nominal) / 0.37 (perturbed): the gap is collisions, not missed gates | 1, 10, 30 |
| H1: where the gap comes from | Motor lag | Exact Shapley over 64 factor subsets: motor lag 56% of 0.5 s position error, 77% of attitude error; ~170% of the closed-loop gap. Matching all six factors makes target error equal source error (0.036 m); the 2-tick delay adds nothing | 1, 26 |
| H2: latency randomization helps | Yes | 0.80 vs 0.49 clean in the nominal target; 1.00 in the source; ties nominal in the perturbed target (0.40 vs 0.37) | 4b, 19, 30 |
| H2: dynamics randomization helps | No gain, no harm | 0.00 at 550k, but matches no-DR at ≥ 1.1M steps (under-training); generalizes better to held-out L2F (0.96 vs 0.34 gates) at 33% slower laps | 9, 10, 19, 24, 27, 30 |
| H3: recurrent students transfer with limited sensors | Yes, after a fix | GP-only students: completion 0.89 / 0.65 / 0.70 (clean / mid / hard) in the nominal target, 0 crashes; clean completion ≤ 0.44. GRU beats feed-forward in every target cell | 21, 23, 28, 30 |
| H4: residual fine-tuning beats randomization | Yes | 1.00 [1.00, 1.00] clean in the nominal target on both courses; 0.60 [0.20, 1.00] in the held-out perturbed target; full DR 0.00 | 8, 9, 10, 14, 30 |
| Ablation: privileged critic | Helps learning, not transfer | Wins 64/66 seed × cell pairs; training gates 0.98–1.00 vs ≤ 0.45; held-out transfer below the Exp 21 students (0.42 vs 0.78 gates) | 20, 22 |
| Ablation: single DR factors | Harm is cumulative | Removing any one factor only partly recovers; latency-only is best | 19 |
| Source predicts target ranking | Training course only | Spearman 0.84–0.88 on `figure8`, ≈ 0.04 held out | 25 |
| Smoothness penalty (H1') | With warm start | λ = 0.3 from scratch stalls 2/3 seeds; warm-started it halves chattering and lowers target error 0.26 → 0.18 m (d = 0) | 7, 7b, 7c |

Theory checks (Round 1) all matched the simulators: the delay stability limit within 3%; the relay limit-cycle period, corrected to 4d + 2 ticks; zero-order hold flying 100% of gates up to 50% dropout while zero-masking crashed at ≥ 20%; and delay-aligned residual fitting removing a 17× phantom residual.

## Audits and corrections

Every reported number matched its JSON, but many headline claims went further than the data; each correction is now in `docs/REAL_SIM_RESULTS.md`.

| Claim as first written | Corrected to | Source |
| --- | --- | --- |
| Residual FT reaches 1.00 clean on held-out perturbed target (Exp 10) | 0.60 [0.20, 1.00] at 5 seeds; 2 of 5 seeds fail | Exp 30 |
| Students complete held-out target at 1.00 / 0.93 / 0.53 (Exp 23) | 0.89 / 0.65 / 0.70 at 5 seeds; Exp 23 was at the optimistic end | Exp 30 |
| Hover-normalized thrust removes the DR skill tax (Exp 27) | Does not replicate as a target winner: 0.00 clean in held-out nominal target | Exp 30 |
| Sensor-limited methods in Exp 10 (unreported) | All crashed ~100%, even in the source; cause was a course-position shortcut | Audit 1, Exp 21 |
| Relay limit-cycle period 4(d + 1) | 4d + 2 ticks, measured and exact | Exp 2 |
| Exp 11: smoothing cuts chattering 44× | 44× in the source, 4.7× in the target; source hold error worsens 0.043 → 0.111 m | Audit 2 |
| Exp 12: action chunking tolerates packet loss | Loss barely hurts the baseline (0.96 → 0.94 gates); chunking's edge exists at 0% loss | Audit 2 |
| Exp 13: Neural-Fly adaptation, ± 0.000 | n = 3 races; test wind is in the training family; ablation changes four things at once | Audit 2 |
| Exp 14: MOPO beats k-NN | Differs on one seed in one cell | Audit 2 |
| Exp 15: 0.000 ms delay-identification error | Truth is on the 4×4 grid; random excitation does as well as Fisher-optimal | Audit 1 |
| Exp 16B: residual RL over a classical controller wins 15–24× | The controller alone gets 1.00; training the residual makes it worse | Audit 2 |
| Exp 17: curriculum DR (DORAEMON) is the DR answer | Plain PPO beats every DR arm in every target (omitted in the original) | Audit 2 |
| Exp 18: 2-round bootstrap improves Swift | Same completion as 1 round (0.90, 9/10 tracks); only tracking error improves | Audit 2 |

Exp 30 itself was corrected once: it first used the full-stack student, though Exp 23 had found GP-only best in the target; both are now in the matrix.

## What we learned

1. **Find the gap before you randomize it.** One factor, the motor model, explained most of the drone gap. Matching it alone (0.80 clean held out) beat randomizing everything (0.00), and needed no target flights.
2. **A few target flights beat broad randomization.** Residual fine-tuning was the only source-trained method at 1.00 on every seed in the nominal target. It still weakens under a larger shift (0.60 perturbed), so the residual model's coverage limits it.
3. **Randomize what is uncertain and cheap to learn.** Latency DR cost no source skill and helped the target; full DR cost a 2× training budget and 33% slower laps to break even.
4. **Clean completion is the honest metric.** Gate completion hid the H1 gap entirely (1.00 everywhere); the gap only showed in collisions.
5. **Learned estimators take shortcuts.** The first students reported v ≈ 0 while flying 1.5 m/s, because they had learned course position → typical velocity. Removing track-relative inputs fixed it; removing the action history did not.
6. **A privileged critic fixes learnability, not transfer.** It let sensor-limited actors learn the course, but the track-free students transferred better.
7. **Source scores rank policies only where you trained.** Spearman 0.84–0.88 on the training course fell to ≈ 0.04 on the held-out course.
8. **Three seeds × ten episodes is not enough.** Clean completion was near all-or-nothing per seed; two headline numbers (residual FT perturbed, student completion) dropped at 5 × 30.
9. **Audit claims against their artifacts, not their prose.** All numbers in Exp 11–18 were real; the overstatement was in which comparisons were reported and how they were worded.

## Limitations and open questions

The drone results are complete enough to report; the cross-domain claims are not.

- **Trackmania not run.** TMNF-C builds on macOS and passes its 6/6 `ctest`, but has no Python bindings or experiments. The proposal allows reporting the integration gap and completing the matrix on the drone alone. A planned "gap ladder" (paused stepping → rendered frames → real time) is in `docs/FOLLOWUP_RIFFS_ROUND2.md`.
- **Wide confidence intervals.** Even at 5 seeds many cells span 0.4–0.8 (e.g. latency DR nominal target [0.40, 1.00]).
- **Students rarely fly clean.** Clean completion ≤ 0.44 in the targets; the hard sensor completes nothing in the L2F source (teacher ceiling under stale geometry). Source RL fine-tuning made it worse in 11/24 target pairs (Exp 28).
- **Ceiling effect.** At ≥ 1.1M steps both targets are too easy to rank DR variants.
- **Target is our wrapper.** Its 30 ms motor lag is our addition to stock gym-pybullet-drones, so the attribution is to this target.
- **Sim-to-sim only.** No hardware flights.
- **Untested follow-ups:** posterior DR from target rollouts, a learned actuator network, off-dynamics reward correction (DARC), student fine-tuning inside the residual-augmented source.

## Where everything lives

All code, results and docs are in [github.com/ebrownhi/trackmania1](https://github.com/ebrownhi/trackmania1) (currently public), latest drone commit `2d3dbd8`.

| What | Where |
| --- | --- |
| Every experiment, verdict and table (Rounds 1–8) | `docs/REAL_SIM_RESULTS.md` |
| Theory, lemmas, H1′–H4′ | `docs/THEORY_AND_HYPOTHESES.md` |
| Work summary and audit log | `docs/WORK_WRITEUP.md` |
| Literature scan and ranked follow-ups | `docs/FOLLOWUP_RIFFS_ROUND2.md` |
| Experiment scripts | `real_sim/exp*.py` (Exp 30: `exp30_final_matrix.py`, `exp30_table.py`) |
| Shared libraries | `real_sim/asym_policy.py`, `kin_observer.py`, `student_plus.py`, `trackfree_env.py`, `hover_norm.py`, `student_ft.py`, `applied_readback.py` |
| Simulator wrappers | `code/sims/drone_pair.py` |
| Results (JSON, PNG) | `results/real_sim/` (Exp 30: `exp30_final_matrix.json`, `.png`, `exp30_table.md`) |
| Trained weights | `results/**/*.zip`, `*.pt` — gitignored, local machine only |

To reproduce: `cd code && pixi install && pixi run setup-sims`, then `pixi run test` (31 pass). Exp 30 reruns with `python real_sim/exp30_final_matrix.py` (resumes from per-job caches) and `python real_sim/exp30_table.py`.
