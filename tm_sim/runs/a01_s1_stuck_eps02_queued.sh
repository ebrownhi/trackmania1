cd "$(dirname "$0")/../.."
export PYTHONPATH=code
while pgrep -f 'exp1_nominal_ppo.py.*--track a01 --seed 2 ' > /dev/null; do sleep 10; done
echo "a01 s1 eps02 start $(date)"
code/external/TMNF-C/build/venv/bin/python -u tm_sim/exp1_nominal_ppo.py --fast --n-envs 64 --env-threads 2 --torch-threads 2 \
  --track a01 --seed 1 --steps 20000000 --eval-every 1000000 --recipe v1 --stuck-epsilon 0.02 --tag _fast20m_eps02 \
  > results/tm_sim/logs/exp1_a01_s1_fast20m_eps02.log 2>&1
echo "done $(date)"
