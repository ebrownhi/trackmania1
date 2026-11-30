#!/usr/bin/env bash
# Usage: onboard.sh TRACK [extra onboard_track args...]
source ~/trackmania1/code/tmnf_windows_host.env
cd ~/trackmania1/code/external/TMNF-C
TRACK="$1"; shift
LOG="build/onboard_${TRACK}.log"; RESULT="build/onboard_${TRACK}_result.json"
rm -f "$RESULT"
build/venv/bin/python -u tools/onboard_track.py "$TRACK" --port 8478 --cpu-set 0-3 --result "$RESULT" "$@" > "$LOG" 2>&1
echo "onboard_exit=$?"
grep -E 'onboarded|captures:|onboard_track:' "$LOG"
[ -f "$RESULT" ] && python3 - "$RESULT" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print("status:", r["status"])
for x in r.get("replays", []):
    print(f"  {x['name']}: matched {x['matched']}/{x['total']} first divergence tick {x.get('tick')} {x.get('field')} {x.get('mismatches', [])[:2]}")
EOF
