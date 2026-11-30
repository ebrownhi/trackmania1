# Trackmania: Recommended Next Steps, Round 4

As of 2026-11-30, after `cc33616`. This replaces the ranked list in `docs/TRACKMANIA_NEXT_STEPS.md`, whose items 1–8 are
done (results in `docs/TRACKMANIA_ROUND3.md`, report section in `docs/FINAL_REPORT_TRACKMANIA_DRAFT.md`). Only item 9
(H3, H4) is open.

## Summary

The experiments now answer H1 and H2 on Trackmania, and a policy has finished the live game. The largest remaining
gap is the report itself: the main draft still says "the Trackmania transfer experiments remain unrun", and the
cross-domain synthesis, which is the project's title claim, is not written. After that, two cheap live-game
measurements would turn the live result from one greedy run into rates, and test H2 in the real target rather than
only in the source. Firm up the history ablation and the drone side of the common delay grid, then stop: H3 and H4
should be reported as future work, with item 7's measurement as the Trackmania H4 evidence.

## Ranked actions

| # | Action | Why | Effort | Done when |
| --- | --- | --- | --- | --- |
| 1 | **Merge the Trackmania section into the report and write the cross-domain synthesis** | The main draft's abstract and limitations still say Trackmania is unrun; the "two worlds" comparison exists only in Trackmania docs | ~0.5 day | One `FINAL_REPORT_DRAFT.md` with both platforms, one cross-domain hypothesis table, no stale "unrun" lines |
| 2 | **Live rates, not one run:** sampled real-time episodes for all six nominal seeds and the three DR seeds | The live result is one greedy run of one policy on A02. A01 has not run live, and A01 is where wall contacts amplify the ARM physics gap | ~2 h (A02 ~16 s, A01 ~27 s per episode) | 10 sampled episodes per policy, real time; finish rate and race time per track and arm with seed-bootstrap CIs, next to TM Exp 3's 0 ms column |
| 3 | **Live delay ladder:** add an injected delay to `live_lockstep.py --realtime`, run A01 nominal vs DR at 0, 150 and 300 ms | Tests H2 in the real target and checks whether the source predicts the target under delay (the Trackmania analogue of drone Exp 25) | ~0.5 day: one option on the client, ~1.5 h of runs | 10 sampled episodes per seed and cell; live vs TM Exp 3 finish rate per cell; DR > nominal at 300 ms live or not |
| 4 | **Fix the Prop 2.1 argument** | The drafts say the delay contrast "matches Prop 2.1: open-loop-stable car vs open-loop-unstable quadrotor", but Prop 2.1 models an integrator (`x_{t+1} = x_t − g u_{t−d}`) and says nothing about open-loop instability | ~2 h | Either a one-paragraph extension to `x_{t+1} = a x_t − g u_{t−d}` with a numerical max-stable-delay curve vs `a`, or the wording softened to "consistent with" |
| 5 | **Firm up the history ablation** | "History matters for learning under DR" rests on 1 of 3 vs 3 of 3 seeds | ~2–3 h compute (two runs at a time on the laptop, or on the Mac) | 3 more seeds per DR arm (6 vs 6); plus a nominal (no-DR) a_{t-1}-only arm, 3 seeds, to separate "history helps learning" from "history helps learning under delay" |
| 6 | **CIs on the drone side of the common grid** | Exp 4c has 6 episodes per seed and cell and no intervals, while the Trackmania rows have CIs | ~1–2 h on the Mac | Exp 4c at 30 episodes per seed and cell, with the same two-level bootstrap as TM Exp 3 |
| 7 | **Checkpoint-selection check** | Both arms use the best greedy checkpoint at 0 ms, chosen on the evaluation track | ~1 h compute | TM Exp 3 rerun on the final (20M) checkpoints at 0 and 300 ms; one line in the report saying whether the conclusion changes |
| 8 | H3, H4 | Multi-day each; not needed for the report's main claims | — | Report as future work. For H4, cite item 7 of round 3 (bit-identical for 2–3 s, ≤ 9 cm without contact, 37 m after contact) as the measured Trackmania residual |

## Details

### 1. The report merge

- Replace the abstract's last sentence and the Trackmania line in *Audit, provenance and limitations* of
  `FINAL_REPORT_DRAFT.md`; both predate round 3.
- Write one cross-domain table, one row per hypothesis, with a drone column and a Trackmania column. The proposal's
  cross-domain phrasings ("near-lossless", "unchanged", "similar fraction in both domains", "near-zero residual") each
  get an explicit verdict.
- The strongest cross-domain result is the common delay grid (Exp 4c vs TM Exp 3): the car tolerates about twice the
  untrained delay and learns to tolerate 300 ms, while the quadrotor's limit is 100–140 ms either way. Make it the
  headline figure, one panel per platform, finish rate vs delay with intervals (after item 6).
- Race time is conditional on finishing. At 300 ms nominal A01 finishes 0.17, so its 46.2 s comes from few runs. Say
  so next to the table, or add a time-with-DNF-penalty column.

### 2–3. Live measurements

- The real-time client already measures its own action delay (10 ms for 97% of decisions). For item 3, add the
  injected delay on top and log the measured total, so each cell's delay is known, not assumed.
- Run sampled, not greedy, as in TM Exp 3. Greedy live runs are single trajectories and, on A01, knife-edge.
- Keep the WSL session held (`round3_all.sh` pattern); the real-time loop already showed scheduling stalls.
- If live and source agree per cell, the report can say TMNF-C plus a simulated delay predicts the live game. If they
  disagree, the difference is the ARM physics gap under delay, which is itself a result.

### 4. Prop 2.1

For `x_{t+1} = a x_t − g u_{t−d}` with `u = x`, stability depends on the roots of `z^{d+1} − a z^d + g = 0`. A short
script that finds the largest stable `d` over a grid of `a` (0.9–1.1) and `g` would show whether open-loop instability
(`a > 1`) shrinks the tolerable delay as the drafts claim. If the extension is not done, describe the contrast as
consistent with the delay-margin intuition, not as a consequence of Prop 2.1. Theorem 1.2 is withdrawn
(`THEORY_BOUND_REPAIR.md`); the Trackmania drafts do not cite it, and should not.

### 5. Ablation design

- Same recipe, A01, `--train-delay-ticks 0 30`, seeds 3–5 for both `h2dr30` and `h2dr30_h1`.
- New arm: nominal training (d = 0) with `a_{t-1}` only, seeds 0–2.
- Report the learning-failure rate per arm (seeds whose best greedy run does not finish) as the primary number,
  robustness of the learned seeds second.

## Housekeeping

- `TRACKMANIA_VS_DRONE.md` still says Exp 4c is "running"; it finished in `cde16e6`.
- `WORK_WRITEUP.md`'s *What is still open* says Trackmania has no experiments; point it at `TRACKMANIA_ROUND3.md`.
- `origin/main` is at Exp 30 (`2d3dbd8`). Merge `claude/windows-arm-trackmania` into `main` before the report is
  submitted, so the repo's default branch holds the final state.
- Trained Trackmania weights are local to the ARM laptop (gitignored). Copy the nine policies used in the report to a
  second machine.

## On renting AWS

Unchanged and now less important: the live game runs on the ARM laptop, and the live interface gap measured there is
about 10 ms. An x86 Windows GPU instance would only confirm Δf ≡ 0 on these tracks; upstream already validated A01
with a 1,782-tick replay. Not worth it before the report is done.
