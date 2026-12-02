# Trackmania: Requests for the Presentation and Report

As of 2026-12-01, after `69a8969`. These are the runs still needed from the Windows-on-ARM laptop, in priority order.
The slides use the drone delay grid and the A01 latency-DR result; the report also needs the history ablation.

## Status of the drone delay grid (Exp 4c, 30 episodes)

The 30-episode rerun is now running on the Mac (15 CPUs, one worker per student × seed job), output
`results/real_sim/exp4c_delay_grid_vs_tm_30eps.json`. The laptop's own run (`exp4c_30eps_log.txt`) had produced no
results by `69a8969`. Stop it to free the CPU for request 1, unless it is close to finishing; if it finishes first,
push its JSON and log.

## Requests

| # | Request | Why | Done when |
| --- | --- | --- | --- |
| 1 | **TM Exp 3 on all six A01 latency-DR seeds** (`h2dr30` and `h2dr30_h1`, seeds 0–5), 30 sampled episodes per seed at 0, 100, 150, 200 and 300 ms | Slides and report cite 0.87 at 300 ms from seeds 0–2. Seed 5 of `h2dr30` never learned the track (0 m progress, sampled finish 0.0), so the six-seed number will be lower | `summarize_exp3.py` output with six seeds per arm; per-seed table; learning-failure rate per arm (seeds whose best greedy run does not finish) |
| 2 | **Fill the two pending blocks in `TRACKMANIA_ROUND4.md`** (`R4-ABLATION`, `R4-EXP4C`) and update the A01 latency-DR numbers in `FINAL_REPORT_DRAFT.md` | The report still shows the three-seed table and the 1-of-3 ablation | All six seeds reported, including the failed one; the 0.87 headline replaced where it appears |
| 3 | **Finish the nominal a_{t-1}-only arm** (`fast20m_eps02_h1`, seeds 0–2; s0 and s1 stopped at 8–10M) | Separates "history helps learning" from "history helps learning under delay" | Three 20M runs; learning-failure rate next to the latency-DR arms |
| 4 | **Push results and logs after each item**, not only at the end | The laptop has slept mid-run twice | Each item lands in its own commit |

Seed counts so far, from the training logs (best greedy run finishes the track):

| A01 arm | Learned | Notes |
| --- | --- | --- |
| Latency DR, 8-step history | 5 of 6 | s5 failed (0 m progress) |
| Latency DR, a_{t-1} only | 2 of 6, s3 marginal | s3's best greedy run finishes in 33.86 s but its sampled finish is 0.0; s1, s2, s5 failed |
| Nominal, a_{t-1} only | not finished | request 3 |

## Requests for the vision experiments (Linesight machine)

These are for the presentation, not new training unless noted.

1. **Figures as image files:** the finish-rate curve (QR-SAC vs IQN), the per-map progress chart on the unseen maps,
   and the start-line image swap.
2. **IQN evaluation without sampling noise** (argmax over the mean of the quantiles), only if the QR-SAC vs IQN
   comparison stays in the talk.
3. **Optional, report only:** one A01 capture on the x86 machine, to confirm TMNF-C replays the intended game tick
   for tick; IQN on A02 as the Linesight reference for our TMNF-C policy (15.84 s).

## Operational

- Run at most two jobs in parallel in WSL (7.7 GB); long jobs in a held `wsl.exe` session; keep the laptop awake.
- Report every seed, including failures; more episodes do not substitute for seeds.
