#!/bin/bash
# lacam3 solver (search-only baseline from Okumura 2024, as vendored by the LaGAT repo).
# Default flags = anytime lacam3 (LaCAM* + refiners); add --no-star for the initial solution only.
#
# usage: lacam3.sh MAP SCEN NUM_AGENTS OUTPUT CPU_BUDGET_SEC [planner flags...]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN="$ROOT/method/lagat_repo/lacam3/build_gym/main"
map="$1"; scen="$2"; n="$3"; out="$4"; budget="$5"; shift 5
margin=3
tl=$(( budget > margin + 1 ? budget - margin : 1 ))   # lacam3 takes whole seconds
exec "$BIN" -m "$map" -i "$scen" -N "$n" -o "$out" -t "$tl" --cpu-clock "$@"
