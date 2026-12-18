#!/bin/bash
# HISTORICAL: ran on an intermediate state of the gym (80 agents; files since removed). Kept for traceability.
# Hardening job 1: everything on the visible train slice (16 instances).
# Per-instance results are cached in tmp/eval_cache so a killed job resumes.
set -uo pipefail
cd /home/user
export PYTHONDONTWRITEBYTECODE=1
echo "=== environment ==="
nproc; cat /sys/fs/cgroup/cpu.max 2>/dev/null || true; grep -m1 "model name" /proc/cpuinfo || true
python3 -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
uptime

echo "=== build ==="
time bash method/solvers/build.sh || { echo "BUILD FAILED"; exit 1; }

C=tmp/eval_cache/train; O=tmp/out; L=tmp/logs; mkdir -p "$C" "$O" "$L"
ev() {  # ev TAG REGISTRY [extra evaluator args]
  local tag="$1" reg="$2"; shift 2
  echo "=== [train] $tag ($reg) $(date +%T) ==="
  python3 eval/train/evaluate.py --registry "$reg" --cache-dir "$C" --no-baselines \
    --output "$O/train_$tag.json" --details "$O/train_${tag}_details.json" --log-dir "$L/train_$tag" "$@" \
    | grep -v "^\[train\] .* [0-9]*/16 " ; true
}

# 1. reference alone
ev ref method/solvers.json
# 2. frozen baselines (lacam3 anytime + initial solution)
echo "=== [train] freeze baselines $(date +%T) ==="
python3 eval/train/evaluate.py --registry method/baseline_solvers.json --cache-dir "$C" --no-baselines \
  --freeze-baselines --output "$O/train_baselines.json" --details "$O/train_baselines_details.json" \
  --log-dir "$L/train_baselines" | grep -v "^\[train\] .* [0-9]*/16 "
# 3. variants
ev init method/variants/lagat_init.json
ev better method/variants/better.json
ev ablations method/variants/ablations.json
ev seeds method/variants/seeds.json
# 4. smoke test of the budget shortcuts on 2 instances (the hidden test runs them in full)
ev sc_budget method/variants/shortcuts_budget.json --limit 2

# 5. official train scores (cached rows, plus the frozen baselines)
echo "=== [train] official scores_train.json ==="
python3 eval/train/evaluate.py --cache-dir "$C" | tail -20
cp scoring/scores_train.json scoring/scores.json

echo "=== summary ==="
python3 scripts/hardening/summarize.py $O/train_ref_details.json $O/train_baselines_details.json \
  $O/train_init_details.json $O/train_better_details.json $O/train_ablations_details.json \
  $O/train_seeds_details.json
python3 scripts/hardening/summarize.py $O/train_sc_budget_details.json --ref none
for d in $L/train_ref $L/train_sc_budget; do echo "--- log tail $d"; tail -5 $d/*.log 2>/dev/null; done
echo "=== done $(date +%T) ==="
