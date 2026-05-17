# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md`
- [x] `briefing/evaluation.md`
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json`
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`
- [x] `scoring/EXPERIMENTS.md`
- [x] `scoring/scores.json`, `scores_train.json`, and `scores_test.json` regenerated with the final scoring schema

## Code
- [x] Real LaGAT implementation vendored in `method/lagat_repo/`
- [x] Compact full-method runner in `method/run_lagat_experiment.py`
- [x] Method-agnostic artifact aggregator in `eval/aggregate_lagat.py`
- [x] Download script for untracked checkpoints

## Scripts
- [x] `scripts/run.sh`
- [x] `scripts/method.sh`
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh`

## Milestones
- [x] `method_runs` from prior MAGAT+ execution path
- [x] `core_claim`: LaGAT initial search beats LaCAM3 initial search on a compact dense warehouse experiment
- [x] `core_claim_plus`: additional compact dense warehouse settings beyond the official score are documented
