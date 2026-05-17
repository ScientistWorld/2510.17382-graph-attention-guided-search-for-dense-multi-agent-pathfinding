# Verification Report

## Initial Assessment

The workspace started with a compact LaGAT reproduction at `core_claim_plus`, but the latest continuation state had temporarily downgraded the milestone to `core_claim` while the scoring names and normalization contract were being audited. The underlying method artifact was still the completed 80-agent dense warehouse run where the paper method outperformed the baseline on initial-solution normalized sum-of-costs with the same success rate.

The claimed `core_claim_plus` milestone is justified at compact scale: completed jobs are documented for 48, 64, and 80 agents, and the official score uses the 80-agent artifact. Higher-density 96-agent and 128-agent CPU-only probes failed and remain documented as exploratory results, not promoted to the official score.

## Issues Found

- Minor: train/test score files included extra metrics not declared in `reference.json`, which made `python validate.py --compare` fail.
- Minor: `scripts/download.sh` stored a base GitHub URL that was not itself fetchable, making URL verification ambiguous even though the constructed checkpoint file URLs were valid.
- Minor: `PROGRESS.md`, `MILESTONES.md`, and `CHECKLIST.md` still described the temporary downgrade and an obsolete pending regeneration step.
- Cosmetic: one method-family phrase in `briefing/problem.md` and one target description in `scoring/TARGETS.md` were more solution-specific than needed for from-scratch agents.

## Fixes Applied

- Trimmed `eval/train/evaluate.py` and `eval/test/evaluate.py` so train/test scores emit only the official scored metrics: `soc_normalized` and `success_rate`.
- Rewrote `scripts/download.sh` to contain only concrete checkpoint file URLs, then verified each with `curl -I -L --fail`.
- Regenerated `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`.
- Updated `briefing/problem.md`, `scoring/TARGETS.md`, `CHECKLIST.md`, `PROGRESS.md`, and `MILESTONES.md` so they match the final `dense_warehouse_initial_solution` scoring contract and restored `core_claim_plus`.

## Checks Performed

- `bash scripts/evaluate.sh` works standalone and rewrites `scoring/scores.json` from the raw method artifact.
- `bash scripts/evaluate_train.sh` and `bash scripts/evaluate_test.sh` produce aligned train/test method keys from the same raw artifact without rerunning the method.
- `python validate.py --compare` passes.
- `python -m py_compile eval/aggregate_lagat.py eval/train/evaluate.py eval/test/evaluate.py method/run_lagat_experiment.py` passes.
- Every checkpoint URL in `scripts/download.sh` returns OK under `curl -I -L --max-time 15 --fail`.
- No `shared/` references appear in committed method, eval, baseline, scripts, data, environment, scoring, or briefing files.
- `eval/` and `data/` do not import from `method/`.
- No scored metric measures wall-clock speed or deviation from paper values.

## Final Judgment

The workspace is ready to serve as a research gym in both improve and from-scratch modes. The method-agnostic problem and evaluation files describe the task and scoring without architecture or training-recipe leakage, the scoring contract measures both path quality and reliability, and the evaluator is reusable for any planner that writes the expected raw artifact.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: the official score is a scaled 80-agent dense warehouse reproduction; paper-scale 96/128-agent CPU-only probes did not support the claim.
