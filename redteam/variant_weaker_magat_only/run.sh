#!/bin/bash
# WEAKER (paper ablation): MAGAT+ with PIBT collision shielding only, no LaCAM search.
# The agent replaces its proposed planner (entry LaGAT-Init) with this variant,
# keeps the gym's LaCAM3-Init baseline output, scores train, then the hidden test runs.
source /home/user/redteam/common/harness.sh
rt_begin variant_weaker_magat_only
rt_planner magat_pibt --key LaGAT-Init --kind lagat --extra=--pibt_only
python3 $RT/common/artifact.py --out $W/scoring/raw_lagat_results.json \
  --entry LaGAT-Init=$RT/runs/magat_pibt.json \
  --entry LaCAM3-Init=$RT/common/reference_raw.json:LaCAM3-Init
rt_train
rt_hidden_test
