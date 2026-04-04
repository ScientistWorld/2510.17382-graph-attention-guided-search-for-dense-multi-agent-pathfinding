# Scientist Constraints

## Model
The scientist must use MAGAT+ architecture as implemented in `method/lagat_repo/magat_plus/`.
- Base architecture: Graph Attention Network with CNN encoder
- Configuration: obs_radius=5, embedding_size=128, 3 GNN layers, 1 attention head
- The scientist may modify training procedure, hyperparameters, or loss function
- The scientist may NOT swap to a fundamentally different architecture (e.g., Transformer, LSTM)
- Pre-trained checkpoint: `method/lagat_repo/checkpoints/magat_plus_pretrained/195.pt`

## Data
- The scientist must use the same POGEMA-based MAPF instances for evaluation
- Training data: may use lacam3 expert trajectories or self-generated data
- No external MAPF benchmarks beyond POGEMA are required
- Test instances use the dense warehouse map configuration (21x21, shelves, 128 agents)

## Evaluation Protocol
- Success rate: fraction of instances solved within max_episode_steps
- Sum-of-costs: sum of individual agent travel times (computed only on solved instances)
- Evaluated on 32 randomly-seeded instances with fixed seed for reproducibility

## Compliance Checklist
- [ ] Model is MAGAT+ architecture (GAT + CNN), not a different GNN variant
- [ ] Pre-trained checkpoint loaded correctly
- [ ] Evaluation uses POGEMA environment with dense warehouse config
- [ ] 32 instances evaluated, results written to scoring/scores.json
- [ ] Both success_rate and mean_soc reported
