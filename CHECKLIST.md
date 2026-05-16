# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] `scoring/scores.json` — reproduced numbers (pending GPU job)
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`
- [x] `scoring/EXPERIMENTS.md`

## Code
- [x] Method in `method/lagat_repo/` — real MAGAT+ with GAT layers + CS-PIBT
- [x] Evaluation in `eval/` and `scripts/run.sh`
- [x] PIBT baseline in run.sh

## Scripts
- [x] `scripts/run.sh` — job script (GPU evaluation)
- [x] `scripts/evaluate.sh` — self-contained evaluation
- [x] `scripts/reproduce.sh`
- [x] `scripts/method.sh`
- [x] `scripts/baseline.sh`
- [x] `scripts/download.sh`

## Environment
- [x] `environment/container.def` — Debian slim, downloads torch + pogema in %post
- [x] `environment/setup.sh` — pip install from local wheels

## Milestones
- [ ] `method_runs` — GPU evaluation job running
- [ ] `core_claim` — MAGAT+ success rate > PIBT baseline
