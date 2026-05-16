# Verification Report

## Initial Assessment

The workspace already contained a working compact reproduction at milestone `core_claim_plus`. The method runner uses the vendored paper implementation to compare the reproduced planner against the search baseline on identical dense warehouse instances, and the official score shows lower normalized sum-of-costs for the reproduced method while preserving full success rate.

The claimed milestone is justified at compact scale: successful jobs are documented for 48, 64, and 80 agents. The official scored artifact uses the 80-agent setting. Higher-density 96-agent and 128-agent CPU-only probes failed and are documented as exploratory, not promoted to the official score.

## Issues Found

- Minor: `briefing/evaluation.md` described paper-specific methods, ablations, and training components. This leaked solution details into a method-agnostic problem file.
- Minor: `scoring/DIRECTION.md` described architecture and integration details from the paper instead of only defining the allowed research direction.
- Minor: `scoring/CONSTRAINTS.md` named the current method runner path as the fixed generator source, which was unnecessarily solution-specific.
- Cosmetic: `eval/aggregate_lagat.py` and the current `scores.json` description included method implementation details even though the evaluator itself was method-independent.

## Fixes Applied

- Rewrote `briefing/evaluation.md` as a method-agnostic evaluation contract: metrics, current scored protocol, and raw artifact schema.
- Rewrote `scoring/DIRECTION.md` to define the dense MAPF research direction without exposing architecture, training recipe, or paper-specific modules.
- Updated `scoring/CONSTRAINTS.md` to state task-level constraints and the generic raw-artifact output contract.
- Updated `eval/aggregate_lagat.py` and regenerated `scores.json` so the evaluator description is task-oriented.

## Checks Performed

- `python validate.py --compare` passes.
- `bash scripts/evaluate.sh` works standalone and rewrites `scoring/scores.json` from `scoring/raw_lagat_results.json`.
- `python -m py_compile` passes for the evaluator and method runner Python files.
- Download URLs in `scripts/download.sh` return HTTP 200 with `curl -I -L --max-time 15`.
- No `shared/` references appear in committed method, eval, baseline, scripts, data, or environment code.
- `eval/` and `data/` do not import from `method/`.
- Train/test artifacts are complete, use distinct train/test evaluator paths, slice the existing raw artifact without rerunning the method, and have matching method keys with comparable non-identical scores.
- No scored metric measures wall-clock speed or deviation from paper values.

## Final Judgment

The workspace is ready to serve as a research gym in both improve and from-scratch modes. The problem and evaluation documentation are now method-agnostic, the scoring contract measures path quality plus solve reliability, and the evaluator is reusable for any method that writes the expected raw artifact.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: the official score is a scaled 80-agent dense warehouse reproduction; paper-scale 96/128-agent CPU-only probes did not support the claim.
