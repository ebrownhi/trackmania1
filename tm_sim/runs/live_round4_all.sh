# Round 4 items 2-3 on the live game (real time, sampled, 10 episodes per policy and cell).
#   Item 2: live finish rates at 0 ms injected delay for all nominal seeds (A01, A02) and the A01 latency-DR seeds.
#   Item 3: A01 nominal vs latency DR at 150 and 300 ms injected delay (A01 session covers 0/150/300 in one go).
cd "$(dirname "$0")/../.."
R=results/tm_sim
m() { local track=$1 tag=$2; for s in 0 1 2; do echo "$R/exp1_${track}_s${s}${tag}_best.zip"; done; }
bash tm_sim/runs/live_round4.sh a02 --name a02_nominal --episodes 10 --delays-ms 0 --models $(m a02 _fast20m_eps02)
bash tm_sim/runs/live_round4.sh a01 --name a01_nominal_dr --episodes 10 --delays-ms 0 150 300 \
  --models $(m a01 _fast20m_eps02) $(m a01 _h2dr30)
echo "live round4 done $(date)"
