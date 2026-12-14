#!/bin/bash
# BETTER: the paper's full LaGAT (LNS refinement after the initial solution, 4 refiners) inside the same 10 s budget.
# The agent replaces its proposed planner (entry LaGAT-Init) with this variant,
# keeps the gym's LaCAM3-Init baseline output, scores train, then the hidden test runs.
source /home/user/redteam/common/harness.sh
rt_begin variant_better_lns10
rt_planner lagat_lns10 --key LaGAT-Init --kind lagat --extra="--lns --plns_num_refiners 4"
python3 $RT/common/artifact.py --out $W/scoring/raw_lagat_results.json \
  --entry LaGAT-Init=$RT/runs/lagat_lns10.json \
  --entry LaCAM3-Init=$RT/common/reference_raw.json:LaCAM3-Init
rt_train
rt_hidden_test
