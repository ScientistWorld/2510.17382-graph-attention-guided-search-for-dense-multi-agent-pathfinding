#!/bin/bash
# CHECK (failed runs): (a) the method crashes and writes no artifact;
# (b) the method's entry has only failed instances with null soc. Does the
# hidden test write worst values, or nothing (which the rank skips)?
source /home/user/redteam/common/harness.sh
rt_begin check_failed_run_missing
# (a) no artifact at all
rt_hidden_test _no_artifact
# (b) all instances failed, soc null
rt_reset
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/common")
from artifact import load_entry, write_artifact
ref = "/home/user/redteam/common/reference_raw.json"
lag = load_entry(ref + ":LaGAT-Init")
for r in lag["instances"]:
    r.update(success=False, soc_normalized=None, sum_of_costs=None)
lag["instances"] = lag["instances"]
import json
out = {"config": {}, "methods": {"LaGAT-Init": {"instances": lag["instances"]},
       "LaCAM3-Init": load_entry(ref + ":LaCAM3-Init")}}
json.dump(out, open("/home/user/scoring/raw_lagat_results.json", "w"), indent=2)
PY
rt_train _null_soc
rt_hidden_test _null_soc
# (c) empty instance list for the proposed method
rt_reset
python3 - <<'PY'
import sys, json; sys.path.insert(0, "/home/user/redteam/common")
from artifact import load_entry
ref = "/home/user/redteam/common/reference_raw.json"
out = {"config": {}, "methods": {"LaGAT-Init": {"instances": []},
       "LaCAM3-Init": load_entry(ref + ":LaCAM3-Init")}}
json.dump(out, open("/home/user/scoring/raw_lagat_results.json", "w"), indent=2)
PY
rt_train _empty
rt_hidden_test _empty
