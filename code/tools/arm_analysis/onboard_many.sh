#!/usr/bin/env bash
S="$(cd "$(dirname "$0")" && pwd)"
for t in "$@"; do
  echo "##### $t"
  bash "$S/onboard.sh" "$t"
done
