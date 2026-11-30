# Trackmania analysis scripts

Diagnostics and benchmarks behind `docs/TRACKMANIA_VS_DRONE.md` and `docs/TRACKMANIA_SIM.md`. Run from the repo root
with the TMNF-C venv: `PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python tm_sim/analysis/<script>.py`.
Numbers in the comments below were measured on the Windows-on-ARM laptop (Snapdragon X Elite, WSL2, 7.7 GB).

| Script | What it showed |
| --- | --- |
| `exp1_table.py` | One line per TM Exp 1 run (recipe, stuck threshold, finishing evaluations, final result); output in `results/tm_sim/exp1_table.txt` |
| `../summarize_exp2.py` | Gap ladder aggregated over the 7 trained policies (sampled finish rate per condition and track) |
| `replay_failure.py` | Where runs stall: A01 at 1711 m (the car flies off an elevated section and falls 55 m); A02 at 64.5 m (dithering in place under the 1 mm stuck rule) |
| `probe_env.py` | Per-env throughput (~6.2k decisions/s) and reward scale of the per-env stack |
| `bench_torch.py` | oneDNN is ~5× slower than native kernels for batch-10 MLPs; 4 threads ~10× slower than 1 |
| `bench_subproc_ppo.py`, `bench_subproc_ppo_threads.py` | SB3 PPO with subprocess envs: ~1.2k → 3.5k decisions/s with oneDNN off and one thread |
| `bench_env_memory.py` | A TMNF-C env is ~78 MB resident (track data), not torch |
| `bench_light_vec.py` | `vec.LightSubprocVecEnv`: torch-free workers, ~350 MB per 4-env worker vs ~370 MB per env before |
| `bench_fast_vec.py`, `bench_fast_ppo_threads.py` | `fast_vec.FastTmnfVecEnv`: 70–107k env decisions/s; PPO 13.8k/s with 3 torch threads |
| `snapshot_pool_check.py` | Snapshot starts fill the pool with real mid-track states |
| `bench_fast_vec_delay.py` | `FastTmnfVecEnv` with per-tick action delay: ~36k env decisions/s (5 native ticks per decision) |
| `arm_physics_gap.py` | Next-steps item 7: live-game A01 captures replayed through TMNF-C; bit-identical 2–3 s, ≤ 9 cm without contact, 37 m after a wall contact |
| `live_obs_from_capture.py` | The live-game observation (`code/tmnf/live.py`) built from a game capture matches TMNF-C's within 2e-5; confirms the field mapping |

The run launchers that produced each result set are in `tm_sim/runs/`.
