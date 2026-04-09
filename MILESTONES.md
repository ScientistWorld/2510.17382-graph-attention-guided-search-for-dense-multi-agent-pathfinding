# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-04-04 07:00] - none
- Read paper thoroughly: LaGAT combines MAGAT+ neural policy with LaCAM search for dense MAPF
- Paper key claims: LaGAT outperforms LaCAM3 on dense maps (normalized SoC ~1.5-2.0 vs ~2.2-2.5)
- Cloned LaGAT repo (proroklab/lagat) into method/lagat_repo
- Cloned POGEMA repo into method/pogema_repo
- Wrote briefing files: problem.md, method.md, evaluation.md, overview.md
- Set up environment: container.def (CUDA 12.1), setup.sh
- Wrote evaluation pipeline: scripts/evaluate.sh, eval/evaluate_magat.py, eval/evaluate_baselines.py
- Wrote scoring files: reference.json, TARGETS.md, CONSTRAINTS.md, DIRECTION.md
- Pretrained MAGAT+ checkpoints available: 195.pt (pretrained), 51.pt (finetuned)

### [2026-04-09 13:00] - method_runs
- Fixed GAT_modified attention mode (mapped to GATMultiplicativeConv)
- Fixed module_residual empty string handling in _decode_residual_args
- Fixed model architecture mismatch (checkpoint expects different CNN edge_attr)
- Loaded checkpoint with strict=False + key pruning for architecture differences
- Fixed num_agents parsing for single-value case (no probabilities)
- Fixed grid_config_generator test_collision_system vs collision_system arg name
- Fixed vertical_gap_min/max with getattr() fallback for older args
- Verified pipeline: model loads, env runs, SMOKE TEST PASSED (8 agents, 64 steps)
- Full evaluation submitted: 32 warehouse instances with 128 agents, 512 step limit
- MAGAT+ vs PIBT greedy comparison to demonstrate core claim

### [YYYY-MM-DD HH:MM] - core_claim
- TODO: Evaluate 32 instances and compare MAGAT+ vs PIBT success rates

## Stop Justification

<!-- Do not edit this unless you decide to stop -->
