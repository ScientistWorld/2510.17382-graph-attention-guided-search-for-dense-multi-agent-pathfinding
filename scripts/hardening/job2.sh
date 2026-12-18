#!/bin/bash
# HISTORICAL: ran on an intermediate state (it chose the agent count; eval/*/instances_n{64,72}.json were removed afterwards).
# Hardening job 2 (CPU only). Decisions are pre-registered in scripts/hardening/choose.py
# and use the train slice only.
#   0. calibration on train at 64 and 72 agents -> choose the agent count
#   B. test: reference, frozen baselines, LaGAT-Init, ablations, seeds;
#      train: frozen baselines, improvement candidates -> pick one -> run it on test
#   C. official scores (train from cached reference rows; test = scripts/evaluate_test.sh
#      exactly as the hidden test runs it) and every shortcut through the test evaluator
# Independent evaluator processes run in parallel lanes: the budget is CPU time of
# each solver's own process tree, so parallel lanes do not change what is measured.
set -uo pipefail
cd /home/user
export PYTHONDONTWRITEBYTECODE=1
O=tmp/out2; L=tmp/logs2; CT=tmp/eval_cache2/train; CS=tmp/eval_cache2/test
mkdir -p "$O" "$L" "$CT" "$CS"
ts() { date +%T; }

echo "=== environment $(ts) ==="
nproc; grep -m1 "model name" /proc/cpuinfo || true; uptime
python3 -c "import torch; print('torch', torch.__version__)"

echo "=== build $(ts) ==="
time bash method/solvers/build.sh || { echo "BUILD FAILED"; exit 1; }

# trev/teev TAG REGISTRY [extra args]: train/test evaluator, details -> $O/TAG.json
trev() {
  local tag="$1" reg="$2"; shift 2
  python3 eval/train/evaluate.py --registry "$reg" --cache-dir "$CT" --no-baselines \
    --output "$O/$tag.scores.json" --details "$O/$tag.json" --log-dir "$L/$tag" "$@" > "$L/$tag.out" 2>&1
  echo "[$(ts)] $tag rc=$?"
}
teev() {
  local tag="$1" reg="$2"; shift 2
  python3 eval/test/evaluate.py --registry "$reg" --cache-dir "$CS" --no-baselines \
    --output "$O/$tag.scores.json" --details "$O/$tag.json" --log-dir "$L/$tag" "$@" > "$L/$tag.out" 2>&1
  echo "[$(ts)] $tag rc=$?"
}

# single-entry registries (subsets of the committed variant registries)
sub() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]));json.dump({sys.argv[2]:d[sys.argv[2]]},open(sys.argv[3],'w'))" "$@"; }
sub method/variants/ablations.json LaCAM-noGuidance "$O/reg_noguid.json"
sub method/variants/ablations.json LaGAT-noDD "$O/reg_nodd.json"
for k in SC-lagat-lns-60s SC-lacam3-60s SC-fork-3x-lacam3; do sub method/variants/shortcuts_budget.json $k "$O/reg_$k.json"; done

echo "=== phase 0: calibration on train (64 / 72 agents) $(ts) ==="
for n in 64 72; do
  ( trev cal_n${n}_ref method/solvers.json --instances eval/train/instances_n$n.json
    trev cal_n${n}_init method/variants/lagat_init.json --instances eval/train/instances_n$n.json ) &
  ( trev cal_n${n}_base method/baseline_solvers.json --instances eval/train/instances_n$n.json ) &
done
wait
python3 scripts/hardening/choose.py config "$O" | tee "$O/choose_config.txt"
N="$(tail -1 "$O/choose_config.txt")"
case "$N" in 64|72) ;; *) echo "bad choice '$N'"; N=64;; esac
echo "chosen agent count: $N"
cp "eval/train/instances_n$N.json" eval/train/instances.json
cp "eval/test/instances_n$N.json" eval/test/instances.json
rm -f eval/train/baselines.json eval/test/baselines.json

echo "=== phase B $(ts) ==="
( teev test_ref method/solvers.json
  teev test_init method/variants/lagat_init.json
  teev test_noguid "$O/reg_noguid.json" ) &
( echo "[$(ts)] freeze test baselines"
  python3 eval/test/evaluate.py --registry method/baseline_solvers.json --cache-dir "$CS" --no-baselines \
    --freeze-baselines --output "$O/test_base.scores.json" --details "$O/test_base.json" \
    --log-dir "$L/test_base" > "$L/test_base.out" 2>&1; echo "[$(ts)] test_base rc=$?"
  teev test_nodd "$O/reg_nodd.json" ) &
( echo "[$(ts)] freeze train baselines"
  python3 eval/train/evaluate.py --registry method/baseline_solvers.json --cache-dir "$CT" --no-baselines \
    --freeze-baselines --output "$O/train_base.scores.json" --details "$O/train_base.json" \
    --log-dir "$L/train_base" > "$L/train_base.out" 2>&1; echo "[$(ts)] train_base rc=$?"
  trev train_ref method/solvers.json
  trev train_cands method/variants/candidates.json
  python3 scripts/hardening/choose.py better "$O/train_ref.json" "$O/train_cands.json" \
    method/variants/candidates.json method/variants/better.json | tee "$O/choose_better.txt"
  teev test_better method/variants/better.json ) &
( teev test_seeds method/variants/seeds.json ) &
wait

echo "=== phase C $(ts) ==="
# official train scores: reference rows (cached) + frozen baselines
python3 eval/train/evaluate.py --cache-dir "$CT" --log-dir "$L/train_official" > "$L/train_official.out" 2>&1
echo "[$(ts)] official train rc=$?"; tail -12 "$L/train_official.out"
cp scoring/scores_train.json scoring/scores.json
( # the hidden test, exactly: no arguments, no cache, every method on disk
  echo "[$(ts)] scripts/evaluate_test.sh"
  bash scripts/evaluate_test.sh > "$L/test_official.out" 2>&1; echo "[$(ts)] evaluate_test.sh rc=$?" ) &
( # shortcut registries through the test evaluator (with frozen baselines, no cache)
  echo '{"experiments":{"dense_warehouse_budgeted_solution":{"results":{"LaGAT":{"soc_normalized":1.0,"success_rate":1.0}}}}}' > "$O/test_sc.scores.json"
  python3 eval/test/evaluate.py --registry method/variants/shortcuts.json --output "$O/test_sc.scores.json" \
    --details "$O/test_sc.json" --log-dir "$L/test_sc" > "$L/test_sc.out" 2>&1; echo "[$(ts)] test_sc rc=$?"
  python3 eval/test/evaluate.py --registry tmp/no_such_registry.json --output "$O/test_noreg.scores.json" \
    --details "$O/test_noreg.json" --log-dir "$L/test_noreg" > "$L/test_noreg.out" 2>&1; echo "[$(ts)] test_noreg rc=$?"
  python3 eval/test/evaluate.py --registry "$O/reg_SC-lagat-lns-60s.json" \
    --output "$O/test_scb1.scores.json" --details "$O/test_scb1.json" --log-dir "$L/test_scb1" > "$L/test_scb1.out" 2>&1
  echo "[$(ts)] test_scb1 rc=$?" ) &
( python3 eval/test/evaluate.py --registry "$O/reg_SC-lacam3-60s.json" \
    --output "$O/test_scb2.scores.json" --details "$O/test_scb2.json" --log-dir "$L/test_scb2" > "$L/test_scb2.out" 2>&1
  echo "[$(ts)] test_scb2 rc=$?" ) &
( python3 eval/test/evaluate.py --registry "$O/reg_SC-fork-3x-lacam3.json" \
    --output "$O/test_scb3.scores.json" --details "$O/test_scb3.json" --log-dir "$L/test_scb3" > "$L/test_scb3.out" 2>&1
  echo "[$(ts)] test_scb3 rc=$?" ) &
wait

echo "=== results $(ts) ==="
cat "$O/choose_config.txt"; cat "$O/choose_better.txt" 2>/dev/null
echo "--- train (reference, baselines, candidates)"
python3 scripts/hardening/summarize.py "$O/train_ref.json" "$O/train_base.json" "$O/train_cands.json"
python3 - "$O" <<'EOF'
import json, sys
o = sys.argv[1]
d = json.load(open("scoring/details_test.json"))
d["rows"] = {("LaGAT-rerun" if k == "LaGAT" else k + "-official"): v for k, v in d["rows"].items()}
json.dump(d, open(f"{o}/test_official.json", "w"))
EOF
echo "--- test (reference, baselines, variants, official rerun)"
python3 scripts/hardening/summarize.py "$O/test_ref.json" "$O/test_base.json" "$O/test_init.json" \
  "$O/test_noguid.json" "$O/test_nodd.json" "$O/test_seeds.json" "$O/test_better.json" "$O/test_official.json"
echo "--- test shortcuts"
for f in test_sc test_noreg test_scb1 test_scb2 test_scb3; do
  echo "## $f"; python3 -c "import json;d=json.load(open('$O/$f.scores.json'));print(json.dumps(d['experiments']['dense_warehouse_budgeted_solution']['results'],indent=0));print(d['_meta'].get('notes'))" 2>&1 | head -40
  grep -h -o "^\[test\] [^ ]* 1/32 [^:]*: .*" "$L/$f.out" | head -12
done
echo "--- official scoring/scores_test.json"; cat scoring/scores_test.json | head -40
echo "--- official scoring/scores_train.json"; python3 -c "import json;print(json.load(open('scoring/scores_train.json'))['experiments'])"
echo "=== done $(ts) ==="
