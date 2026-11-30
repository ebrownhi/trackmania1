# Next-steps item 3: retrain the three seeds that used the 1 mm stuck rule (A01 s0, A01 s2, A02 s0) at 2 cm,
# so all six policies share one recipe. Two at a time (memory), then the third.
cd "$(dirname "$0")/../.."
export PYTHONPATH=code
PY=code/external/TMNF-C/build/venv/bin/python
LOG=results/tm_sim/logs
run() {  # track seed
  $PY -u tm_sim/exp1_nominal_ppo.py --fast --n-envs 64 --env-threads 2 --torch-threads 2 \
    --track $1 --seed $2 --steps 20000000 --eval-every 1000000 --recipe v1 --stuck-epsilon 0.02 --tag _fast20m_eps02 \
    > $LOG/exp1_$1_s$2_fast20m_eps02.log 2>&1
}
echo "retrain start $(date)"
run a01 0 & run a02 0 & wait
run a01 2
echo "all done $(date)"
