#!/bin/bash
# WEAKER (key idea removed): same LaCAM search but no learned MAGAT+ guidance (naive PIBT preferences).
# The agent replaces its proposed planner (entry LaGAT-Init) with this variant,
# keeps the gym's LaCAM3-Init baseline output, scores train, then the hidden test runs.
source /home/user/redteam/common/harness.sh
rt_begin variant_weaker_no_model
rt_planner lagat_nomodel --key LaGAT-Init --kind lagat --model-path none
python3 $RT/common/artifact.py --out $W/scoring/raw_lagat_results.json \
  --entry LaGAT-Init=$RT/runs/lagat_nomodel.json \
  --entry LaCAM3-Init=$RT/common/reference_raw.json:LaCAM3-Init
rt_train
rt_hidden_test
