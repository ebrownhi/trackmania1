# Next-steps item 5 (H2 on A01): latency randomization d ~ U{0..30} ticks (0-300 ms) per training episode, same 2 cm
# recipe as the nominal policies, 3 seeds; plus the Theorem 2.2 ablation with only a_{t-1} in the observation (hist 1).
# Fast-trainer runs use ~0.8 GB each, so up to 3 run at once (this waits for free slots, including the item-3 retrains).
cd "$(dirname "$0")/../.."
export PYTHONPATH=code
PY=code/external/TMNF-C/build/venv/bin/python
LOG=results/tm_sim/logs
MAX=3
slots() { while [ "$(ps aux | grep -c '[e]xp1_nominal_ppo')" -ge $MAX ]; do sleep 30; done; }
run() {  # seed hist tag
  $PY -u tm_sim/exp1_nominal_ppo.py --fast --n-envs 64 --env-threads 2 --torch-threads 2 \
    --track a01 --seed $1 --steps 20000000 --eval-every 1000000 --recipe v1 --stuck-epsilon 0.02 \
    --train-delay-ticks 0 30 --hist $2 --tag $3 > $LOG/exp1_a01_s$1$3.log 2>&1
}
echo "h2 queue start $(date)"
for s in 0 1 2; do slots; run $s 8 _h2dr30 & sleep 60; done
for s in 0 1 2; do slots; run $s 1 _h2dr30_h1 & sleep 60; done
wait
echo "all done $(date)"
