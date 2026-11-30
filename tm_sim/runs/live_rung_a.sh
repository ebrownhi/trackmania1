# Live-game rung (a) on the Windows-on-ARM laptop: start the game through the patched launcher (TMInterface on
# PORT), run tm_sim/live_lockstep.py, close the game. Usage: live_rung_a.sh MODEL [TRACK] [PORT] [--realtime ...]
# (extra arguments go to live_lockstep.py; --realtime runs rung (c))
#   bash tm_sim/runs/live_rung_a.sh results/tm_sim/exp1_a02_s1_fast20m_eps02_best.zip a02
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD
MODEL=$1; TRACK=${2:-a02}; PORT=${3:-8479}
MAP="${TRACK^^}-Race"
source code/tmnf_windows_host.env
MAPS="$TMNF_WIN_DOCUMENTS/TmForever/Tracks/Challenges/Official Maps"
[ -f "$MAPS/$MAP.Challenge.Gbx" ] || { echo "missing $MAPS/$MAP.Challenge.Gbx"; exit 2; }
mkdir -p results/tm_sim/logs
(cd code/external/TMNF-C && oracle/launch_game.sh $PORT $MAP) > results/tm_sim/logs/live_launch.log 2>&1 &
LAUNCHER=$!
for i in $(seq 1 120); do
  netstat.exe -an -p TCP | grep -q "127.0.0.1:$PORT .*LISTENING" && { echo "TMInterface port up after ${i}s"; break; }
  sleep 1
done
sleep 2
PYTHONPATH=code timeout 900 code/external/TMNF-C/build/venv/bin/python -u tm_sim/live_lockstep.py \
  --model "$MODEL" --track $TRACK --port $PORT "${@:4}"
echo "client exit: $?"
taskkill.exe /IM TmForever.exe /F > /dev/null 2>&1
wait $LAUNCHER
