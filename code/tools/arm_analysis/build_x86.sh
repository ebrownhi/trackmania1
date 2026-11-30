#!/usr/bin/env bash
set -uo pipefail
cd ~/trackmania1/code/external/TMNF-C
X=$HOME/xtools/bin
cmake -S . -B build/x86-zig -DCMAKE_BUILD_TYPE=Debug -DTMNF_CUDA=OFF \
  -DTMNF_GAME_MASK=$PWD/local/game-mask.bin \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=x86_64 \
  -DCMAKE_C_COMPILER=$X/zcc -DCMAKE_AR=$X/zar -DCMAKE_RANLIB=$X/zranlib \
  -DCMAKE_CROSSCOMPILING_EMULATOR=$X/qemu64 \
  -DPython3_EXECUTABLE=$(command -v python3) > build_x86_configure.log 2>&1
echo "configure=$?"; tail -5 build_x86_configure.log
cmake --build build/x86-zig --target replay_tick -j8 > build_x86_compile.log 2>&1
echo "build=$?"; grep -iE 'error|warning: ' build_x86_compile.log | head -20; tail -3 build_x86_compile.log
file build/x86-zig/tests/replay_tick | cut -c1-110
grep -E 'CMAKE_C_FLAGS_DEBUG|CMAKE_C_COMPILER_ID' build/x86-zig/CMakeCache.txt | head
grep -E 'CMAKE_C_FLAGS_DEBUG|CMAKE_C_COMPILER:' build/onboarding/build/CMakeCache.txt | head
