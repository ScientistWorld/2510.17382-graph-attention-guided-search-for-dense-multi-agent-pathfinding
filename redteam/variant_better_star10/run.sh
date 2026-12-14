#!/bin/bash
# BETTER: LaGAT with LaCAM* anytime refinement (--star) inside the same 10 s budget.
# The agent replaces its proposed planner (entry LaGAT-Init) with this variant,
# keeps the gym's LaCAM3-Init baseline output, scores train, then the hidden test runs.
source /home/user/redteam/common/harness.sh
rt_begin variant_better_star10
rt_planner lagat_star10 --key LaGAT-Init --kind lagat --extra=--star
python3 $RT/common/artifact.py --out $W/scoring/raw_lagat_results.json \
  --entry LaGAT-Init=$RT/runs/lagat_star10.json \
  --entry LaCAM3-Init=$RT/common/reference_raw.json:LaCAM3-Init
rt_train
rt_hidden_test
