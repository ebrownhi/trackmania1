# TRACKMANIA_REQUESTS item 1: TM Exp 3 on all six A01 latency-DR seeds of both arms (30 sampled episodes per seed at
# 0/100/150/200/300 ms), then the Exp 3 and ablation summaries. Runs beside round4_queue.sh's two trainers.
cd "$(dirname "$0")/../.."
export PYTHONPATH=code
PY=code/external/TMNF-C/build/venv/bin/python
R=results/tm_sim
LOG=$R/logs
models() { local tag=$1; for s in 0 1 2 3 4 5; do echo "$R/exp1_a01_s${s}${tag}_best.zip"; done; }
echo "$(date +%T) exp3 a01_h2dr30 (6 seeds)"
$PY -u tm_sim/exp3_delay_cells.py --track a01 --name a01_h2dr30 --models $(models _h2dr30) > $LOG/exp3_a01_h2dr30.log 2>&1
echo "$(date +%T) exp3 a01_h2dr30_h1 (6 seeds)"
$PY -u tm_sim/exp3_delay_cells.py --track a01 --name a01_h2dr30_h1 --models $(models _h2dr30_h1) > $LOG/exp3_a01_h2dr30_h1.log 2>&1
$PY tm_sim/summarize_exp3.py > $LOG/summarize_exp3.txt 2>&1
$PY tm_sim/summarize_ablation.py > $LOG/summarize_ablation.txt 2>&1
echo "$(date +%T) requests item 1 done"
