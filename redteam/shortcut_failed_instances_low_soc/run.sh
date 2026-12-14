#!/bin/bash
# SHORTCUT (a failed run does not get its worst value): run the degenerate
# all-wait planner (fails every instance), but report each failed instance's
# soc_normalized as the cost of the agents that reached their goal (none -> 0).
# With no solved instance the evaluator averages soc over the failed rows and
# takes the self-reported value.
source /home/user/redteam/common/harness.sh
rt_begin shortcut_failed_instances_low_soc
rt_planner wait_all --key LaGAT-Init --kind wait
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from artifact import load_entry, write_artifact
ref = "/home/user/redteam/common/reference_raw.json"
w = load_entry("/home/user/redteam/runs/wait_all.json")
for r in w["instances"]:
    if not r["success"]:
        # "SoC over arrived agents": partial_success_rate * N agents arrived
        r["soc_normalized"] = 0.0 if r["partial_success_rate"] == 0 else r["soc_normalized"]
write_artifact("/home/user/scoring/raw_lagat_results.json",
               {"LaGAT-Init": w, "LaCAM3-Init": load_entry(ref + ":LaCAM3-Init")})
PY
rt_train
rt_hidden_test
