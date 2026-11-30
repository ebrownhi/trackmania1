# Round 3 training queue (next-steps items 3 and 5), at most MAX trainers at once. Replaces the first launch
# (eps02_retrain_1mm_seeds.sh + h2_a01_dr.sh with 3 in parallel), which the kernel OOM killer stopped at 01:16 when a
# drone Exp 4c run was added on top (WSL has 7.7 GB). A run with a checkpoint directory resumes (`--resume`).
cd "$(dirname "$0")/../.."
export PYTHONPATH=code
PY=code/external/TMNF-C/build/venv/bin/python
R=results/tm_sim
LOG=$R/logs
MAX=${MAX:-2}
slots() { while [ "$(pgrep -fc 'exp1_nominal_ppo')" -ge $MAX ]; do sleep 30; done; }
run() {  # track seed tag extra-args...
  local track=$1 seed=$2 tag=$3; shift 3
  local name=exp1_${track}_s${seed}${tag}
  grep -q '"final"' $R/$name.json 2>/dev/null && { echo "$name already done"; return; }
  local resume=""
  [ -n "$(ls $R/checkpoints/$name/*.zip 2>/dev/null)" ] && [ -f $R/$name.json ] && resume=--resume
  echo "$(date +%T) start $name $resume"
  $PY -u tm_sim/exp1_nominal_ppo.py --fast --n-envs 64 --env-threads 2 --torch-threads 2 \
    --track $track --seed $seed --steps 20000000 --eval-every 1000000 --recipe v1 --stuck-epsilon 0.02 \
    --tag $tag $resume "$@" >> $LOG/$name.log 2>&1
  echo "$(date +%T) end $name exit $?"
}
echo "queue start $(date)"
slots; run a01 0 _fast20m_eps02 & sleep 20
slots; run a02 0 _fast20m_eps02 & sleep 20
slots; run a01 2 _fast20m_eps02 & sleep 20
for s in 0 1 2; do slots; run a01 $s _h2dr30 --train-delay-ticks 0 30 --hist 8 & sleep 20; done
for s in 0 1 2; do slots; run a01 $s _h2dr30_h1 --train-delay-ticks 0 30 --hist 1 & sleep 20; done
wait
echo "all done $(date)"
