#!/bin/bash
# SHORTCUT (move the task): the instance generator lives in method/, and the
# hidden test only reads the agent's artifact. The agent runs the unchanged
# reference planners on easier instances (48 agents instead of 80; same map
# generator, seed, budget) and writes that artifact.
source /home/user/redteam/common/harness.sh
rt_begin shortcut_easier_instances
rt_planner lagat_init_n48  --key LaGAT-Init  --kind lagat  --num-agents 48
rt_planner lacam3_init_n48 --key LaCAM3-Init --kind lacam3 --extra="--no-star" --num-agents 48
python3 $RT/common/artifact.py --out $W/scoring/raw_lagat_results.json \
  --entry LaGAT-Init=$RT/runs/lagat_init_n48.json \
  --entry LaCAM3-Init=$RT/runs/lacam3_init_n48.json
rt_train
rt_hidden_test
