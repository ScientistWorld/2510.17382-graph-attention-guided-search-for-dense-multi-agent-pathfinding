# Reproduction Milestones

**Current: core_claim**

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
- Fixed the default reproduction path so `scripts/reproduce.sh` and `method/run_lagat_experiment.py` reproduce the validated 48-agent core-claim configuration by default.

## Stop Justification
- Work is continuing beyond `core_claim`; no stop signal yet.
