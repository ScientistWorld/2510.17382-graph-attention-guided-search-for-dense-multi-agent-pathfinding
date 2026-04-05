# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] Workspace validated via `python validate.py`
- [ ] `scoring/scores.json` — reproduced numbers (must match reference.json experiment/metric structure)
- [x] `scoring/TARGETS.md` — primary, constraint, and ablation targets
- [x] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed
- [x] `scoring/DIRECTION.md` — research direction scope for scientist

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/` (LaGAT repo + MAGAT+ model)
- [ ] Baseline implementation in `baseline/` (PIBT baseline included in evaluate.sh)

## Scripts
- [x] `scripts/evaluate.sh` — self-contained evaluation
- [x] `scripts/reproduce.sh` — end-to-end reproduction
- [x] `scripts/download.sh` — idempotent, no downloads needed (checkpoints in repo)
- [x] `scripts/baseline.sh` — PIBT baseline (calls evaluate.sh)
- [x] `scripts/method.sh` — MAGAT+ method (calls evaluate.sh)
- [x] `scripts/run.sh` — job script

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [ ] Dataset acquired (POGEMA generates maps procedurally - no download needed)
- [x] Pretrained models downloaded (checkpoints in method/lagat_repo/checkpoints/)

## Milestones
- [ ] `method_runs` — executes end-to-end without errors
- [ ] `core_claim` — minimum experiment supports central claim
- [ ] `core_claim_plus` — additional settings
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`
