# Run launchers

The exact commands that produced the `results/tm_sim/*fast20m*` result sets, in order. Each writes logs to
`results/tm_sim/logs/` and checkpoints to `results/tm_sim/checkpoints/` (gitignored).

| Script | Runs | Notes |
| --- | --- | --- |
| `fast20m_batches.sh` | A01 and A02 × seeds 0–2, 20M decisions, three in parallel | Stuck threshold 1 mm (then the default). Batch 2 was stopped at 12M by memory pressure |
| `fast20m_batch2_resume.sh` | A01 s2, A02 s1, A02 s2 resumed from 12M (`--resume`) | A02 s1/s2 were stopped at 14M (stuck since 9M) |
| `a02_stuck_eps02.sh` | A02 s1, s2 from scratch with `--stuck-epsilon 0.02` | Both finish within 2–3M decisions |
| `a01_s1_stuck_eps02_queued.sh` | A01 s1 with `--stuck-epsilon 0.02`, started when the A01 s2 run exited | Finishes from 7M; 27.2 s at 20M |
| `gap_ladder_a02_eps02.sh` | TM Exp 2 on the two A02 `eps02` policies | |

`exp1_nominal_ppo.py` now defaults to `--stuck-epsilon 0.02`; pass `--stuck-epsilon 0.001` to reproduce the first
two rows exactly. Earlier 3M-decision runs (`*_pilot`, `*_n12`, `*_v1`, `*_v2*`) were started directly with the
commands in each JSON's `args`.
