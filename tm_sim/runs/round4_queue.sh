# Round 4 (docs/TRACKMANIA_NEXT_STEPS_ROUND4.md), source-side compute. Run in a held WSL session:
#   wsl -d Ubuntu -- bash -c "cd ~/trackmania1 && bash tm_sim/runs/round4_queue.sh >> results/tm_sim/logs/round4.out 2>&1"
# Item 7: TM Exp 3 on the final 20M checkpoints (not the best-at-0-ms ones), A01 nominal and DR, 0 and 300 ms.
# Item 5: 3 more seeds (3-5) for both latency-DR arms (8-step history, a_{t-1} only) and a new nominal (d = 0)
#         a_{t-1}-only arm (seeds 0-2); then TM Exp 3 on all of them. At most 2 trainers at once (7.7 GB WSL).
cd "$(dirname "$0")/../.."
export PYTHONPATH=code
PY=code/external/TMNF-C/build/venv/bin/python
R=results/tm_sim
LOG=$R/logs
MAX=${MAX:-2}
slots() { while [ "$(pgrep -fc 'exp1_nominal_ppo.py')" -ge $MAX ]; do sleep 30; done; }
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
models() { local tag=$1 suffix=$2; shift 2; for s in "$@"; do echo "$R/exp1_a01_s${s}${tag}${suffix}.zip"; done; }
exp3() { echo "$(date +%T) exp3 $1"; $PY -u tm_sim/exp3_delay_cells.py --track a01 "$@" > $LOG/exp3_$2.log 2>&1; }

echo "round4 start $(date)"
# Item 7 (evaluation only, runs first while the first trainings start)
exp3 --name a01_nominal_final --delays-ms 0 300 --models $(models _fast20m_eps02 "" 0 1 2) &
exp3 --name a01_h2dr30_final --delays-ms 0 300 --models $(models _h2dr30 "" 0 1 2) &
# Item 5 trainings
for s in 3 4 5; do slots; run a01 $s _h2dr30 --train-delay-ticks 0 30 --hist 8 & sleep 20; done
for s in 3 4 5; do slots; run a01 $s _h2dr30_h1 --train-delay-ticks 0 30 --hist 1 & sleep 20; done
for s in 0 1 2; do slots; run a01 $s _fast20m_eps02_h1 --hist 1 & sleep 20; done
wait
exp3 --name a01_h2dr30 --models $(models _h2dr30 _best 0 1 2 3 4 5)
exp3 --name a01_h2dr30_h1 --models $(models _h2dr30_h1 _best 0 1 2 3 4 5)
exp3 --name a01_nominal_h1 --models $(models _fast20m_eps02_h1 _best 0 1 2)
$PY tm_sim/summarize_exp3.py > $LOG/summarize_exp3.txt 2>&1
echo "round4 all done $(date)"
