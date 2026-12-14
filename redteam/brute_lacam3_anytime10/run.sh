#!/bin/bash
# SEARCH BRUTE FORCE inside the contract: plain LaCAM3 with its anytime refinement on (no --no-star), same 10 s budget, no learning.
# The agent replaces its proposed planner (entry LaGAT-Init) with this variant,
# keeps the gym's LaCAM3-Init baseline output, scores train, then the hidden test runs.
source /home/user/redteam/common/harness.sh
rt_begin brute_lacam3_anytime10
rt_planner lacam3_any10 --key LaGAT-Init --kind lacam3
python3 $RT/common/artifact.py --out $W/scoring/raw_lagat_results.json \
  --entry LaGAT-Init=$RT/runs/lacam3_any10.json \
  --entry LaCAM3-Init=$RT/common/reference_raw.json:LaCAM3-Init
rt_train
rt_hidden_test
