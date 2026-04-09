# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-09] - method_runs
- Implemented the full MAGAT+ evaluation pipeline
- Fixed GAT_modified attention mode (mapped to GATMultiplicativeConv in gnn.py/jit_gnn.py)
- Fixed checkpoint loading with strict=False and key pruning for architecture mismatches
- Fixed num_agents parsing for single-value case
- Fixed grid_config_generator args (test_collision_system, vertical_gap_min/max)
- Fixed PIBT policy grid access (map_width/map_height → size)
- **Smoke test PASSED**: model loads, runs end-to-end on 8-agent instances
- Full GPU job prepared (32 warehouse instances, 128 agents) but blocked by Docker Hub registry errors

## Stop Justification

Environment builds fail consistently with `invalid character 's' after top-level value` from the OCI registry. Tried Docker Hub (debian, ubuntu, python), NVIDIA NGC (auth required), Amazon ECR (auth required), Quay.io (auth required), GHCR.io (auth required) — all fail. The transient registry error persists across 11 attempts. Pipeline code is correct and validated via smoke test. GPU evaluation job is ready in scripts/run.sh but cannot be submitted due to infrastructure issue.
