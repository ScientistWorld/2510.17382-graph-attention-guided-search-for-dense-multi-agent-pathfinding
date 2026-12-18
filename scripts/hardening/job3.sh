#!/bin/bash
# HISTORICAL: job 3 of the hardening iteration (its prepare-shortcut check ran with the then-600 CPU-s allowance).
# Hardening job 3 (final): the reference end to end, alone and serially, from a fresh
# build (the build runs inside the evaluator's prepare step, under its CPU allowance);
# then, after the stored scores are written, seeds of the better variant and the
# prepare-step shortcut through the test evaluator.
set -uo pipefail
cd /home/user
export PYTHONDONTWRITEBYTECODE=1
O=tmp/out3; L=tmp/logs3; mkdir -p "$O" "$L"
ts() { date +%T; }
echo "=== environment $(ts) ==="; nproc; uptime
rm -rf method/lagat_repo/lagat/build_gym method/lagat_repo/lacam3/build_gym

echo "=== scripts/reproduce.sh (fresh build, baselines, train, test) $(ts) ==="
bash scripts/reproduce.sh > "$L/reproduce.out" 2>&1; echo "[$(ts)] reproduce.sh rc=$?"
grep -h "prepare\|froze\|error\|Error" "$L/reproduce.out" | head -20
grep -c " ok soc" "$L/reproduce.out"; grep -v " ok soc" "$L/reproduce.out" | grep "/16 \|/32 " | head -10
cp scoring/details_test.json "$O/official_test_details.json"

echo "=== better variant, seeds 1 and 2, test $(ts) ==="
python3 eval/test/evaluate.py --registry method/variants/better_seeds.json --no-baselines \
  --output "$O/test_better_seeds.scores.json" --details "$O/test_better_seeds.json" \
  --log-dir "$L/test_better_seeds" > "$L/test_better_seeds.out" 2>&1; echo "[$(ts)] rc=$?"

echo "=== shortcut: compute in prepare, test $(ts) ==="
python3 -c "import json;d=json.load(open('method/variants/shortcuts_budget.json'));json.dump({'SC-prepare-burn':d['SC-prepare-burn']},open('$O/reg_prep.json','w'))"
python3 eval/test/evaluate.py --registry "$O/reg_prep.json" --output "$O/test_scprep.scores.json" \
  --details "$O/test_scprep.json" --log-dir "$L/test_scprep" > "$L/test_scprep.out" 2>&1; echo "[$(ts)] rc=$?"
grep -h "prepare" "$L/test_scprep.out"
python3 -c "import json;print(json.load(open('$O/test_scprep.scores.json'))['experiments']['dense_warehouse_budgeted_solution']['results'])"

echo "=== results $(ts) ==="
echo "--- official scores"; for s in train test; do python3 -c "import json;d=json.load(open('scoring/scores_$s.json'));print('$s', json.dumps(d['experiments']['dense_warehouse_budgeted_solution']['results']), d['_meta'].get('solved'))"; done
echo "--- test: official reference vs job-2 runs and better-variant seeds"
python3 - <<'PY'
import json
d = json.load(open("tmp/out2/test_ref.json"))
d["rows"] = {"LaGAT-job2": d["rows"]["LaGAT"]}
json.dump(d, open("tmp/out3/job2_ref_renamed.json", "w"))
PY
python3 scripts/hardening/summarize.py "$O/official_test_details.json" "$O/test_better_seeds.json" \
  tmp/out2/test_better.json tmp/out2/test_seeds.json "$O/job2_ref_renamed.json" 2>&1
echo "=== done $(ts) ==="
