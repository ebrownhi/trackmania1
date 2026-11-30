# Start the live game on TRACK, run tm_sim/live_eval.py with the remaining arguments, close the game.
#   bash tm_sim/runs/live_round4.sh a02 --name a02_nominal --models ... --episodes 10
set -uo pipefail
cd "$(dirname "$0")/../.."
TRACK=$1; shift
PORT=8479
MAP="${TRACK^^}-Race"
source code/tmnf_windows_host.env
mkdir -p results/tm_sim/logs
(cd code/external/TMNF-C && oracle/launch_game.sh $PORT $MAP) > results/tm_sim/logs/live_launch.log 2>&1 &
LAUNCHER=$!
for i in $(seq 1 120); do
  netstat.exe -an -p TCP | grep -q "127.0.0.1:$PORT .*LISTENING" && { echo "TMInterface port up after ${i}s"; break; }
  sleep 1
done
sleep 2
PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python -u tm_sim/live_eval.py --track $TRACK --port $PORT "$@"
echo "client exit: $?"
taskkill.exe /IM TmForever.exe /F > /dev/null 2>&1
wait $LAUNCHER
