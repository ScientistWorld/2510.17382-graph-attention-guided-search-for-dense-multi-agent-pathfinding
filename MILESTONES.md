# Reproduction Milestones

**Current: none**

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

### [2026-04-05 21:00] - none
- Fixed evaluate.sh to use argparse with correct test_* prefixed args
- Fixed environment/setup.sh to use PyTorch 2.1 with CUDA 12.1
- Updated scoring/reference.json with accurate paper numbers
- Simplified method.sh, baseline.sh, reproduce.sh to call evaluate.sh
- Validated reference.json passes all checks
- Submitting GPU job to run MAGAT+ evaluation

### [YYYY-MM-DD HH:MM] - method_runs
- TODO: Verify MAGAT+ loads and runs on POGEMA

### [YYYY-MM-DD HH:MM] - core_claim
- TODO: Demonstrate MAGAT+ with CS-PIBT outperforms PIBT baseline

## Stop Justification

<!-- Do not edit this unless you decide to stop -->
