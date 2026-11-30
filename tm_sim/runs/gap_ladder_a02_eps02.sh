cd "$(dirname "$0")/../.."
export PYTHONPATH=code
for s in 1 2; do
  echo "== A02 seed $s"
  code/external/TMNF-C/build/venv/bin/python -u tm_sim/exp2_gap_ladder_eval.py \
    --model results/tm_sim/exp1_a02_s${s}_fast20m_eps02_best.zip --track a02 2>&1 | cut -c1-100
done
