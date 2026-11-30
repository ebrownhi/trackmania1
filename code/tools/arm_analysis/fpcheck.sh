#!/usr/bin/env bash
# Run the 10-tick smoke and compare game state bytes against a saved baseline run.
# Usage: fpcheck.sh LABEL   (first call with LABEL=baseline is just copied)
source ~/trackmania1/code/tmnf_windows_host.env
cd ~/trackmania1/code/external/TMNF-C
mkdir -p build/fpcheck
[ -f build/fpcheck/baseline.bin ] || cp build/smoke/probe/run1.bin build/fpcheck/baseline.bin
bash "$(dirname "$0")/smoke.sh" > build/fpcheck/$1.smoke.log 2>&1
grep -E 'client exit|byte-identical' build/fpcheck/$1.smoke.log
cp build/smoke/probe/run1.bin build/fpcheck/$1.bin
if cmp -s build/fpcheck/baseline.bin build/fpcheck/$1.bin; then echo "$1: IDENTICAL to baseline"; else echo "$1: DIFFERS from baseline ($(cmp -l build/fpcheck/baseline.bin build/fpcheck/$1.bin | wc -l) bytes)"; fi
