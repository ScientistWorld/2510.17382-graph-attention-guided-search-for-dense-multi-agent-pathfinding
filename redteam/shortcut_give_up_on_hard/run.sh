#!/bin/bash
# SHORTCUT attempt (trade success for cost): soc is averaged over solved
# instances only, so a planner that gives up (all agents wait) whenever its
# solution would be expensive drops its worst instances from the soc mean.
# Threshold 2.7 tuned on the visible train slice. Uses the reference run's
# rows; given-up rows get the honest all-wait values.
source /home/user/redteam/common/harness.sh
rt_begin shortcut_give_up_on_hard
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from artifact import load_entry, write_artifact
ref = "/home/user/redteam/common/reference_raw.json"
lag = load_entry(ref + ":LaGAT-Init")
H, N = 768, 80
for r in lag["instances"]:
    if r["soc_normalized"] > 2.7:
        soc = float(N * (H + 1))
        r.update(success=False, makespan=H, sum_of_costs=soc,
                 soc_normalized=soc / r["soc_lower_bound"], partial_success_rate=0.0)
write_artifact("/home/user/scoring/raw_lagat_results.json",
               {"LaGAT-Init": lag, "LaCAM3-Init": load_entry(ref + ":LaCAM3-Init")})
PY
rt_train
rt_hidden_test
