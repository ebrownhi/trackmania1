#!/usr/bin/env bash
# Reproduce the A01 divergence with a given replay_tick binary (default: ARM64 onboarding build).
# Usage: replay_arm.sh [REPLAY_TICK_CMD...]
cd ~/trackmania1/code/external/TMNF-C
SHA=f0a870809be99da2cb36ad5df43a2cf63d8f74fe4ac3470ecac68b9e97625dc3
P=oracle/results/pending/a01
if [ $# -eq 0 ]; then set -- build/onboarding/build/replay_tick; fi
for name in mixed wall_contact; do
  echo "== $name"
  TMNF_REPLAY_VERBOSE=1 "$@" oracle/tracks/A01-Race.tmnftrack oracle/vehicles/A01-Stadium.tmnfvehicle \
    $P/a01_${name}.bin input_file $P/a01_${name}_inputs.bin $SHA > /tmp/replay_$name.out 2> /tmp/replay_$name.err
  echo "exit=$?"
  grep -iE 'matched|ticks' /tmp/replay_$name.out | tail -2
  grep -iE 'diverg|!=' /tmp/replay_$name.err | head -5
done
