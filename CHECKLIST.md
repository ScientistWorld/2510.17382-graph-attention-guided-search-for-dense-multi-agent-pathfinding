# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md`, `briefing/evaluation.md` (no method details)
- [x] `briefing/method.md`, `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` (paper readings; weights soc 1.0, success 0.5)
- [x] `scoring/TARGETS.md`, `CONSTRAINTS.md`, `DIRECTION.md`, `EXPERIMENTS.md`
- [x] `scoring/scores_train.json`, `scores_test.json`, `scores.json` (reference and frozen baselines only)

## Code
- [x] Official LaGAT and lacam3 vendored in `method/lagat_repo/`, with the gym patches marked `[gym patch]`
- [x] Solver registry `method/solvers.json`; wrappers and build in `method/solvers/`
- [x] Evaluators `eval/train/evaluate.py` and `eval/test/evaluate.py` (run, check, score)
- [x] Instance generator `data/dense_warehouse.py`; fixed instance files in `eval/`
- [x] `scripts/download.sh` (checkpoints from GitHub)

## Scripts
- [x] `scripts/run.sh`, `reproduce.sh`, `baseline.sh`, `method.sh`
- [x] `scripts/evaluate.sh`, `evaluate_train.sh`, `evaluate_test.sh`

## Hardening
- [x] HARDENING.md (variants, shortcuts, reference, headroom, open issues)
