#!/usr/bin/env bash
# Smoke test: patched launch_game.sh (Windows host) + determinism_test client, 10 ticks on A01-Race.
set -uo pipefail
source ~/trackmania1/code/tmnf_windows_host.env
cd ~/trackmania1/code/external/TMNF-C
MAPS="$TMNF_WIN_DOCUMENTS/TmForever/Tracks/Challenges/Official Maps"
mkdir -p "$MAPS"
cp -n "$TMNF_WIN_GAME_DIR/GameData/Tracks/Campaigns/Nations/White/A01-Race.Challenge.Gbx" "$MAPS/"
mkdir -p build/smoke
PORT=8478
oracle/launch_game.sh $PORT A01-Race > build/smoke/launch.log 2>&1 &
LAUNCHER=$!
for i in $(seq 1 90); do
  netstat.exe -an -p TCP | grep -q "127.0.0.1:$PORT .*LISTENING" && { echo "port up after ${i}s"; break; }
  sleep 1
done
sleep 2
PYTHONPATH=oracle timeout 300 third_party/venv/bin/python oracle/determinism_test.py \
  --port $PORT --map A01-Race --ticks 10 --output-dir build/smoke/probe > build/smoke/client.log 2>&1
echo "client exit: $?"
tail -20 build/smoke/client.log
taskkill.exe /IM TmForever.exe /F >/dev/null 2>&1
wait $LAUNCHER; echo "launcher exit: $?"
cat build/smoke/launch.log
ls -la build/smoke/probe 2>/dev/null
