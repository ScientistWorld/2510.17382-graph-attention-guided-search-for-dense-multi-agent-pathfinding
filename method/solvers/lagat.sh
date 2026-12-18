#!/bin/bash
# LaGAT solver (the paper's method): LaCAM search whose PIBT preferences come from
# the fine-tuned MAGAT+ policy, with deadlock detection, followed by LNS refinement
# of the initial solution until the CPU budget is used up.
#
# usage: lagat.sh MAP SCEN NUM_AGENTS OUTPUT CPU_BUDGET_SEC [planner flags...]
# env:   LAGAT_MODEL=<TorchScript file> | none   (default: fine-tuned dense-warehouse model)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN="$ROOT/method/lagat_repo/lagat/build_gym/main"
MODEL="${LAGAT_MODEL:-$ROOT/data/downloads/lagat_checkpoints/compiled/magat_plus_dense_warehouse_finetuned_epoch_51.pt}"
if [ "$MODEL" = "none" ]; then MODEL="$ROOT/method/solvers/.no_model"; fi   # missing file -> plain LaCAM preferences

map="$1"; scen="$2"; n="$3"; out="$4"; budget="$5"; shift 5
# The planner's deadline counts process CPU time from its own start; keep a
# margin for model loading, the final feasibility check and writing the plan.
margin=4
tl=$(( budget > margin + 1 ? budget - margin : 1 ))
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -f "$ROOT/method/lagat_repo/lagat/build_gym/torch_lib_dir" ]; then
  export LD_LIBRARY_PATH="$(cat "$ROOT/method/lagat_repo/lagat/build_gym/torch_lib_dir")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "$BIN" -m "$map" -i "$scen" -N "$n" -o "$out" -t "$tl" \
  --model "$MODEL" --cpu_clock --torch_threads 1 "$@"
