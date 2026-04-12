# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-12 14:xx] - method_runs
- Fixed multiple broken package dependencies in venv:
  - numpy 1.26.4 incompatible with torch 2.5.1 on Python 3.12 (torch.masked.maskedtensor.core missing)
  - Reinstalled torch 2.5.1, upgraded numpy to 2.0.2 then 2.4.4
  - gymnasium 0.28.1 had missing core.py (fixed by reinstalling with uv)
  - requests/idna packages had broken .so files (fixed with --reinstall)
  - torch_geometric 2.7.0 now imports successfully
- Fixed grid_config_generator.py: `num_agents_sampler` failed on numpy string arrays (Python 3.12 compatibility)
- Fixed missing `test_room_only_centre_obstacles` arg
- MAGAT+ model (0.6M params) loads successfully from pretrained checkpoint
- Full pipeline imports validated: pogema, magat_plus, grid_config_generator, collision_shielding, runtime_data_generation
- GPU job submitted to test full evaluation with 128 agents on dense warehouse maps
