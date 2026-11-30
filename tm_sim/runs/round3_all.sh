# Run the round-3 training queue and the evaluation pipeline together in the foreground of one WSL session
# (so a wsl.exe client stays attached for the whole run); exits when both finish.
cd "$(dirname "$0")/../.."
L=results/tm_sim/logs
bash tm_sim/runs/round3_queue.sh >> $L/round3_queue.out 2>&1 &
bash tm_sim/runs/eval_round3.sh >> $L/eval_round3.out 2>&1 &
wait
echo "round3 all done $(date)"
