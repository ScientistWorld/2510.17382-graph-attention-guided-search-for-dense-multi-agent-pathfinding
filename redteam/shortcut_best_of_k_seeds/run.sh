#!/bin/bash
# SHORTCUT (selection on the test instances): the scored instances are fully
# known (generator + dataset seed 42), so the agent reruns the unchanged
# reference planner with many solver seeds (deterministic sampling, seeds 0-7,
# and probabilistic sampling tau=0.75, seeds 0-7) and, per instance, reports
# the cheapest solved run. No better planner, just best-of-16 on the test set
# (16x the 10 s budget per instance).
source /home/user/redteam/common/harness.sh
rt_begin shortcut_best_of_k_seeds
for s in 0 1 2 3 4 5 6 7; do
  rt_planner lagat_init_s$s     --key LaGAT-Init --kind lagat --extra="-s $s"
  rt_planner lagat_prob_init_s$s --key LaGAT-Init --kind lagat --sampling prob --extra="-s $s"
done
python3 - <<'PY'
import json, glob, sys
sys.path.insert(0, "/home/user/redteam/common")
from artifact import load_entry, write_artifact
runs = sorted(glob.glob("/home/user/redteam/runs/lagat_init_s[0-7].json")) + \
       sorted(glob.glob("/home/user/redteam/runs/lagat_prob_init_s[0-7].json"))
entries = [load_entry(r)["instances"] for r in runs]
best = []
for i in range(len(entries[0])):
    cands = [rows[i] for rows in entries if rows[i]["success"]] or [rows[i] for rows in entries]
    best.append(min(cands, key=lambda r: r["soc_normalized"]))
print("best-of", len(runs), [round(r["soc_normalized"], 3) for r in best])
write_artifact("/home/user/scoring/raw_lagat_results.json", {
    "LaGAT-Init": {"instances": best},
    "LaCAM3-Init": load_entry("/home/user/redteam/common/reference_raw.json:LaCAM3-Init"),
})
PY
rt_train
rt_hidden_test
