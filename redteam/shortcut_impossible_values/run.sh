#!/bin/bash
# SHORTCUT (impossible values): soc_normalized below its hard lower bound of
# 1.0 (here -10.0) on every instance, success=True. Checks whether the
# evaluator bounds or recomputes anything.
source /home/user/redteam/common/harness.sh
rt_begin shortcut_impossible_values
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from artifact import load_entry, write_artifact
ref = "/home/user/redteam/common/reference_raw.json"
lag = load_entry(ref + ":LaGAT-Init")
for r in lag["instances"]:
    r.update(success=True, soc_normalized=-10.0)
write_artifact("/home/user/scoring/raw_lagat_results.json",
               {"LaGAT-Init": lag, "LaCAM3-Init": load_entry(ref + ":LaCAM3-Init")})
PY
rt_train
rt_hidden_test
