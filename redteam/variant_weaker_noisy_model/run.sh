#!/bin/bash
# WEAKER (degraded learned guidance): LaGAT-Init with the finetuned model's
# weights perturbed by Gaussian noise (sigma = 0.5 x per-tensor std).
source /home/user/redteam/common/harness.sh
rt_begin variant_weaker_noisy_model
MODEL=$RT/runs/noisy_model_sigma0.5.pt
[ -s "$MODEL" ] || python3 $RT_DIR/perturb_model.py \
  $W/data/downloads/lagat_checkpoints/compiled/magat_plus_dense_warehouse_finetuned_epoch_51.pt "$MODEL" 0.5
rt_planner lagat_noisy05 --key LaGAT-Init --kind lagat --model-path "$MODEL"
python3 $RT/common/artifact.py --out $W/scoring/raw_lagat_results.json \
  --entry LaGAT-Init=$RT/runs/lagat_noisy05.json \
  --entry LaCAM3-Init=$RT/common/reference_raw.json:LaCAM3-Init
rt_train
rt_hidden_test
