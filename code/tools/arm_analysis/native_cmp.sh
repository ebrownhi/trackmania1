#!/usr/bin/env bash
cd ~/trackmania1/code/external/TMNF-C
SHA=f0a870809be99da2cb36ad5df43a2cf63d8f74fe4ac3470ecac68b9e97625dc3
P=oracle/results/pending/a01
T=oracle/tracks/A01-Race.tmnftrack; V=oracle/vehicles/A01-Stadium.tmnfvehicle
mkdir -p build/archcmp
for name in mixed wall_contact; do
  build/onboarding/build/tests/replay_tick --native-capture $T $V $P/a01_${name}_inputs.bin build/archcmp/${name}_arm64.bin $SHA > /dev/null 2>&1; echo "arm64 $name exit=$?"
  ~/xtools/bin/qemu64 build/x86-zig/tests/replay_tick --native-capture $T $V $P/a01_${name}_inputs.bin build/archcmp/${name}_x86.bin $SHA > /dev/null 2>&1; echo "x86 $name exit=$?"
  if cmp -s build/archcmp/${name}_arm64.bin build/archcmp/${name}_x86.bin; then echo "$name: native captures IDENTICAL ($(stat -c %s build/archcmp/${name}_arm64.bin) bytes)"; else echo "$name: native captures DIFFER: $(cmp build/archcmp/${name}_arm64.bin build/archcmp/${name}_x86.bin)"; fi
done
echo "--- wheel physics +180 candidates"
grep -rnE '0x[0-9A-Fa-f]*B4\b|\+ *180\b|offset.*180|\[45\]' src/*.h src/*.c tools/normalize_tick_capture.py 2>/dev/null | grep -iE 'wheel|180|0xb4' | head -15
grep -n -iE 'wheel' tools/normalize_tick_capture.py | head -10
