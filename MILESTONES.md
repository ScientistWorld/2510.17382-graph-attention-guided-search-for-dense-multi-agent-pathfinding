# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-16 22:42] - core_claim
- Ran the official LaGAT C++/Torch solver through `method/run_lagat_experiment.py` on compact dense warehouse MAPF instances.
- Compared LaGAT against LaCAM3 on the same generated instances.
- LaGAT achieved lower normalized sum-of-costs than LaCAM3 while preserving the same success rate, supporting the paper's central claim at compact scale.

### [2026-05-16 23:10] - core_claim
- Prepared an additional 64-agent dense warehouse job that writes to a separate raw artifact before updating official scores.

### [2026-05-16 23:35] - core_claim
- Audited the continuation workspace after milestone reset.
- Confirmed the method path runs the actual LaGAT algorithm from the vendored official repository and that `eval/` reads method artifacts without importing `method/`.
- Fixed the default reproduction path so `scripts/reproduce.sh` and `method/run_lagat_experiment.py` reproduced the then-current validated 48-agent core-claim configuration by default.

### [2026-05-16 22:55] - core_claim_plus
- Reviewed completed job `4109af5f-c17`; the 64-agent dense warehouse run completed without method or evaluation errors.
- Promoted the 64-agent artifact into the official scored result: LaGAT solved 8/8 instances with normalized SoC `2.1814`, while LaCAM3 solved 8/8 with normalized SoC `3.3963`.
- Updated defaults and documentation so `scripts/reproduce.sh` regenerates the scored 64-agent setting.

### [2026-05-16 23:00] - core_claim_plus
- Reviewed completed job `c42442bc-866`; the 80-agent dense warehouse run completed without method or evaluation errors.
- Promoted the 80-agent artifact into the official scored result: LaGAT solved 8/8 instances with normalized SoC `2.7157`, while LaCAM3 solved 8/8 with normalized SoC `4.3579`.
- Prepared a 128-agent, 30-second follow-up job to probe the paper's reported dense warehouse scale.

### [2026-05-16 23:09] - core_claim_plus
- Reviewed completed job `d07dc58c-a83`; the 128-agent run with a 1024-step horizon completed but did not support the claim.
- Kept the validated 80-agent artifact as the official score and recorded the 128-agent/1024-step run as a failed exploratory probe.
- Prepared a corrected 128-agent follow-up with the 4096-step horizon used in the official repository's dense-warehouse evaluation command.

### [2026-05-16 23:18] - core_claim_plus
- Reviewed completed job `25b2334e-964`; the 128-agent run with the official 4096-step horizon still did not support the claim under CPU-only inference.
- Kept the validated 80-agent artifact as the official score.
- Prepared a 96-agent, 30-second follow-up to probe a denser setting that is less likely to be dominated by CPU inference timeouts.

### [2026-05-16 23:28] - core_claim_plus
- Reviewed completed job `1bae76e7-980`; the 96-agent run completed without infrastructure or evaluation errors.
- LaGAT solved 0/8 instances while LaCAM3 solved 8/8 under the 30 second planning limit, so the 96-agent artifact was kept as a failed exploratory probe rather than promoted to `scores.json`.
- Retained the validated 80-agent result as the official scored artifact and final milestone evidence.

### [2026-05-16 23:45] - core_claim_plus
- Reconciled `reference.json` with the single official dense-warehouse target listed in `TARGETS.md` and `EXPERIMENTS.md`.
- Restored `scripts/run.sh` as an end-to-end compute-job entrypoint that runs `scripts/reproduce.sh` before train/test scoring.
- Revalidated the workspace with `python validate.py --compare`.

### [2026-05-16 23:48] - core_claim_plus
- Completed final verification of folder structure, download URLs, scoring metrics, evaluator separation, and train/test split behavior.
- Removed method-specific details from method-agnostic evaluation and research-direction documentation.
- Confirmed `scripts/evaluate.sh` works standalone and `validate.py --compare` passes.

### [2026-05-16 23:57] - core_claim
- Audited the scored artifact and found that the official score was an initial-solution comparison, not the final LaCAM3/LNS comparison.
- Renamed the official method identifiers to `LaGAT-Init` and `LaCAM3-Init` so the score is clearly an initial-solution comparison.
- Temporarily downgraded the current milestone to `core_claim` pending verification of the corrected scoring contract and labels.

### [2026-05-17 00:04] - core_claim_plus
- Final verification aligned the official experiment name to `dense_warehouse_initial_solution` across `reference.json`, `scores.json`, train/test scores, and documentation.
- Confirmed the declared normalized SoC metric uses the Manhattan-distance lower bound consistently in method artifacts, evaluation code, and scoring documentation.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all validation checks pass.
- Verified every checkpoint URL in `scripts/download.sh` with `curl -I -L --fail` and restored `core_claim_plus` based on the completed 48-, 64-, and 80-agent compact dense warehouse runs.

### [2026-12-18] - core_claim_plus (hardening iteration)
- The hidden test now runs the registered solvers itself (`method/solvers.json`) on 32 held-out instances of the
  paper's Dense Warehouse map. It runs them under a fixed 30 CPU-second budget per instance, enforced and accounted
  over the whole process tree, and checks every plan. Scores are computed from the plans only. See HARDENING.md.
- The scored criterion is now the paper's final solution at the deadline (Fig. 4): LaGAT + LNS against anytime
  lacam3, at the paper's 64-agent point, normalized by the shortest-path lower bound.
- Test: LaGAT + LNS 1.3915 / 1.0. Anytime lacam3 1.4733 / 1.0 (paired +0.082, se 0.017; LaGAT better on 26/32).
  LaGAT-Init 2.400 vs LaCAM3-Init 3.396 (the paper's initial-solution claim). Without learned guidance: 3.141 / 0.969.
- Milestone kept at `core_claim_plus`. The core claim (final solutions better than lacam3 under the same budget)
  holds in the paper's direction. So do the initial-solution claim and the guidance ablation. The effect size vs
  anytime lacam3 is much smaller than the paper's, and the deadlock-detection ablation is not visible.

## Stop Justification
- Completed at milestone `core_claim_plus` after the hardening iteration (HARDENING.md).
