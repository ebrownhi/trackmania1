# Trackmania: Round 5 requests (report draft 2, delay section)

As of 2026-12-11. These are for the Claude Code instance on the Trackmania machine. Read `AGENTS.md` first. The
operational rules from `TRACKMANIA_REQUESTS.md` still apply:
- report every seed, including failures;
- keep the machine awake;
- push results and logs after each item, each in its own commit, to this branch (`claude/windows-arm-trackmania`).

## Context

The final report (draft 2) has a TrackMania delay section built on Table "A01 finish probabilities" (live and TMNF-C,
nominal vs latency DR at baseline / 150 / 300 ms). It also has a new section that repeats the study in a second
simulator, F1TENTH Gym, a 1:10 car on real F1 circuits.

To compare the two, we measure delay as **distance travelled blind ÷ track width**:

  blind ratio = v_mean · d_eff / W

- In F1TENTH, v_mean = 7.3 m/s, W = 2.2 m, and d_eff = injected delay + 20 ms steering buffer, so 150 ms gives 0.56.
- For TrackMania we used *guesses*: v ≈ 55 m/s and W ≈ 28 m on A01, which gives 0.29 at 150 ms and 0.59 at 300 ms.

The section says the two simulators line up on this axis. Request 1 replaces the guesses with measurements.

**Already available, no new runs needed:** the six-seed history ablation and the nominal a_{t-1}-only arm, in the
`R4-ABLATION` block of `TRACKMANIA_ROUND4.md`. Do not redo them.

## Requests (priority order)

| # | Request | Done when |
|---|---|---|
| 1 | **Measure A01 speed, road width and intrinsic lag** (details below). Do A02 too if it is cheap. | `results/tm_sim/blind_ratio_a01.json` and a short `R5-BLIND` block in `docs/TRACKMANIA_ROUND5.md` |
| 2 | **Time-varying delay (jitter) in TMNF-C** on the existing A01 policies (details below) | `results/tm_sim/r5_jitter_a01.json` and an `R5-JITTER` block |
| 3 | *Optional, only if the live setup is quick:* **20 more live episodes per seed at +300 ms** for the arms in the live table (nominal and latency-DR, 8-step history) | `results/tm_sim/live_summary.json` updated (old episodes kept, new ones appended) and an `R5-LIVE` block with the new intervals |

### Request 1: blind ratio on A01

Use the nominal 8-step-history A01 policies (the arm in the report table), 0 ms injected delay, 30 sampled episodes
per seed, finished laps only. Report each of the following.

**Speed**
- `v_route` = route length ÷ lap time.
- `v_time` = time-averaged |velocity|.
- The 10th and 90th percentiles of |v| over the lap.
- The same for the latency-DR policies at 300 ms, if the evaluation is cheap.

**Road width**
- `W` = drivable road width perpendicular to the centerline, sampled about every 10 m along A01's route.
- Report the median, minimum and maximum, and say how width was defined: block geometry, the road surface only, and whether the edge kerbs count.

**Intrinsic lag**
- Ticks from a policy decision to its first effect on the car state at 0 ms injected delay.
- Account for the 50 ms action hold, i.e. five 10 ms ticks.
- Report it in ms and call it `d0`.

**Blind ratio**
- `v_route · (d + d0) / W` for d = 0, 100, 150, 200 and 300 ms, using the median W.
- Also give the ratio with the minimum W, as a bound.

### Request 2: jitter on A01

The report says delay was constant within an episode and that time-varying jitter is untested.

**Policies**
- Nominal, 8-step history: the 3 seeds.
- Latency DR, 8-step history: all 6 seeds.
- If the harness makes it trivial, also the latency-DR a_{t-1}-only arm (6 seeds).

**Delay model**
- Redraw the delay for every decision, uniformly in [0, 150] ms and in [0, 300] ms, quantized to ticks.
- Keep commands in order: a command is applied at max(its own arrival tick, the previous command's applied tick).
- `TMNF-C`'s existing `jitter_prob` / `jitter_max_ticks` options are a different, small-jitter model. Extend `exp3_delay_cells.py` (or add a flag) rather than reusing them.

**Episodes and output**
- 30 sampled episodes per seed per cell.
- Report finish rate with a 95% bootstrap CI over seeds and episodes, and the mean finished race time.
- Add the constant-delay 150 and 300 ms cells from `R4-ABLATION` as a reference row.

### Request 3: more live episodes at 300 ms (optional)

The live intervals at 300 ms are [.00, .43] for nominal and [.63, 1.00] for latency DR, from 10 episodes per seed.
Use `tm_sim/live_eval.py --resume` with the same seeds and the same injection.

## Reporting

- Put a 3–5 line summary at the top of `docs/TRACKMANIA_ROUND5.md` with the numbers from requests 1 and 2.
- Do **not** edit the report drafts. The F1TENTH side folds the numbers into the report.
- If a request is blocked, record why in the round-5 doc and move on to the next one.
