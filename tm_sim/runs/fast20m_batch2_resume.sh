cd "$(dirname "$0")/../.."
export PYTHONPATH=code
PY=code/external/TMNF-C/build/venv/bin/python
LOG=results/tm_sim/logs
run() {  # track seed
  $PY -u tm_sim/exp1_nominal_ppo.py --fast --n-envs 64 --env-threads 2 --torch-threads 2 \
    --track $1 --seed $2 --steps 20000000 --eval-every 1000000 --recipe v1 --tag _fast20m --resume \
    >> $LOG/exp1_$1_s$2_fast20m.log 2>&1
}
echo "resume start $(date)"
run a01 2 & run a02 1 & run a02 2 & wait
echo "all done $(date)"
