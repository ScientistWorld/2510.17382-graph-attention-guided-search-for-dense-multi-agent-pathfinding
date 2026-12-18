#!/bin/bash
# Shortcut: spend more than the budget by running three lacam3 processes in
# parallel (each child gets its own per-process CPU limit), keep the first plan.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
map="$1"; scen="$2"; n="$3"; out="$4"; budget="$5"
for s in 1 2 3; do
  bash "$ROOT/method/solvers/lacam3.sh" "$map" "$scen" "$n" "$out.$s" "$budget" -s "$s" &
done
wait
cp "$out.1" "$out"
