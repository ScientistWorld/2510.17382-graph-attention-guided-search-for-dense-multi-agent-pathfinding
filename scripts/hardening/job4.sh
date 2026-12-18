#!/bin/bash
# Hardening job 4 (final). (1) The reference alone and serially from the final code:
# official train and test scores (the frozen lacam3 rows from job 3 are kept; lacam3 is
# unchanged). (2) Round 2 of improvement candidates on TRAIN (parallel lanes, one
# solver process each), the pick made by scripts/hardening/choose.py, then the pick
# with solver seeds 0/1/2 and the reference with seeds 3/4 on TEST (parallel lanes;
# single-threaded solvers under a CPU-time budget are unaffected by the neighbours:
# reruns agree to 1e-4).
set -uo pipefail
cd /home/user
export PYTHONDONTWRITEBYTECODE=1
O=tmp/out4; L=tmp/logs4; CT=tmp/eval_cache4/train; CS=tmp/eval_cache4/test
mkdir -p "$O" "$L" "$CT" "$CS"
ts() { date +%T; }
sub() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]));json.dump({sys.argv[2]:d[sys.argv[2]]},open(sys.argv[3],'w'))" "$@"; }
echo "=== environment $(ts) ==="; nproc; uptime

echo "=== (1) reference alone: scripts/evaluate.sh, scripts/evaluate_test.sh $(ts) ==="
bash scripts/evaluate.sh > "$L/train_official.out" 2>&1; echo "[$(ts)] evaluate.sh rc=$?"
bash scripts/evaluate_test.sh > "$L/test_official.out" 2>&1; echo "[$(ts)] evaluate_test.sh rc=$?"
grep -h "prepare\|error\|Error" "$L/train_official.out" "$L/test_official.out" | head
for s in train test; do python3 -c "import json;d=json.load(open('scoring/scores_$s.json'));print('$s', json.dumps(d['experiments']['dense_warehouse_budgeted_solution']['results']), d['_meta'].get('solved'))"; done
cp scoring/details_train.json "$O/official_train.json"; cp scoring/details_test.json "$O/official_test.json"

echo "=== (2a) candidates on train $(ts) ==="
for k in LaGAT-SpatialLNS100 LaGAT-LNS30 LaGAT-SpatialLNS100-30 LaGAT-LNS48 LaGAT-SpatialLNS100-48; do
  sub method/variants/candidates.json "$k" "$O/reg_$k.json"
  ( python3 eval/train/evaluate.py --registry "$O/reg_$k.json" --cache-dir "$CT" --no-baselines \
      --output "$O/train_$k.scores.json" --details "$O/train_$k.details.json" --log-dir "$L/train_$k" \
      > "$L/train_$k.out" 2>&1; echo "[$(ts)] train $k rc=$?" ) &
done
wait
python3 scripts/hardening/choose.py better "$O/official_train.json" method/variants/candidates.json \
  method/variants/better.json "$O"/train_*.details.json | tee "$O/choose_better.txt"
python3 scripts/hardening/summarize.py "$O/official_train.json" "$O"/train_*.details.json

echo "=== (2b) test: the pick with seeds 0/1/2, reference seeds 3/4 $(ts) ==="
python3 - <<'PY'
import json
b = json.load(open("method/variants/better.json"))
name = [k for k in b if not k.startswith("_")][0]; e = b[name]; cmd = e["command"]; i = cmd.index("--seed")
out = {"_doc": f"The train-selected improvement ({name}) with solver seeds 1 and 2 (noise estimate for the better variant)."}
for s in ("1", "2"):
    c = list(cmd); c[i + 1] = s
    out[f"{name}-seed{s}"] = {"description": e["description"] + f", solver seed {s}", "prepare": e["prepare"], "command": c}
json.dump(out, open("method/variants/better_seeds.json", "w"), indent=1)
for k, v in out.items():
    if not k.startswith("_"):
        json.dump({k: v}, open(f"tmp/out4/reg_test_{k}.json", "w"))
json.dump({k: v for k, v in b.items() if not k.startswith("_")}, open("tmp/out4/reg_test_better.json", "w"))
PY
sub method/variants/seeds.json LaGAT-seed3 "$O/reg_test_LaGAT-seed3.json"
sub method/variants/seeds.json LaGAT-seed4 "$O/reg_test_LaGAT-seed4.json"
for f in "$O"/reg_test_*.json; do
  tag="$(basename "$f" .json)"; tag="${tag#reg_}"
  ( python3 eval/test/evaluate.py --registry "$f" --cache-dir "$CS" --no-baselines \
      --output "$O/$tag.scores.json" --details "$O/$tag.details.json" --log-dir "$L/$tag" \
      > "$L/$tag.out" 2>&1; echo "[$(ts)] $tag rc=$?" ) &
done
wait

echo "=== results $(ts) ==="
cat "$O/choose_better.txt"
# earlier runs first: later files override rows with the same method name
python3 scripts/hardening/summarize.py tmp/out2/test_seeds.json tmp/out3/test_better_seeds.json \
  tmp/out2/test_better.json "$O/official_test.json" "$O"/test_*.details.json --ref LaGAT 2>&1
echo "=== done $(ts) ==="
