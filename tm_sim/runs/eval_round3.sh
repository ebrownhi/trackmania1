# Next-steps items 2-5 evaluations. Waits for each training run's final summary, then:
#   - TM Exp 2 gap ladder on the three retrained 2 cm policies (A01 s0, A01 s2, A02 s0), then summarize_exp2.py
#   - TM Exp 3: 30 sampled episodes per policy at 0/100/150/200/300 ms for nominal A01, nominal A02, H2 DR (hist 8)
#     and H2 DR (hist 1); then summarize_exp3.py
cd "$(dirname "$0")/../.."
export PYTHONPATH=code
PY=code/external/TMNF-C/build/venv/bin/python
R=results/tm_sim
LOG=$R/logs
done_run() { grep -q '"final"' "$R/$1.json" 2>/dev/null; }
wait_runs() { for n in "$@"; do until done_run "$n"; do sleep 60; done; done; }
models() { local tag=$1 track=$2; for s in 0 1 2; do echo "$R/exp1_${track}_s${s}${tag}_best.zip"; done; }

echo "eval start $(date)"
wait_runs exp1_a01_s0_fast20m_eps02 exp1_a02_s0_fast20m_eps02 exp1_a01_s2_fast20m_eps02
for m in a01_s0 a01_s2 a02_s0; do
  t=${m%%_*}
  $PY -u tm_sim/exp2_gap_ladder_eval.py --model $R/exp1_${m}_fast20m_eps02_best.zip --track $t \
    > $LOG/exp2_${m}_fast20m_eps02.log 2>&1  # one at a time: trainers share the 7.7 GB
done
$PY tm_sim/summarize_exp2.py > $LOG/summarize_exp2.txt 2>&1
for t in a01 a02; do
  $PY -u tm_sim/exp3_delay_cells.py --track $t --name ${t}_nominal --models $(models _fast20m_eps02 $t) \
    > $LOG/exp3_${t}_nominal.log 2>&1
done
echo "nominal evals done $(date)"
wait_runs exp1_a01_s0_h2dr30 exp1_a01_s1_h2dr30 exp1_a01_s2_h2dr30
$PY -u tm_sim/exp3_delay_cells.py --track a01 --name a01_h2dr30 --models $(models _h2dr30 a01) \
  > $LOG/exp3_a01_h2dr30.log 2>&1
wait_runs exp1_a01_s0_h2dr30_h1 exp1_a01_s1_h2dr30_h1 exp1_a01_s2_h2dr30_h1
$PY -u tm_sim/exp3_delay_cells.py --track a01 --name a01_h2dr30_h1 --models $(models _h2dr30_h1 a01) \
  > $LOG/exp3_a01_h2dr30_h1.log 2>&1
$PY tm_sim/summarize_exp3.py > $LOG/summarize_exp3.txt 2>&1
echo "all done $(date)"
