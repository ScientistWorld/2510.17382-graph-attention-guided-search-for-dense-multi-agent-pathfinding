# Evaluation Targets

## Primary: Neural Policy Success Rate
Evaluate standalone MAGAT+ with PIBT collision shielding on dense MAPF instances.
- **Metric**: success_rate (higher is better)
- **Test**: Dense warehouse maps with 128 agents, 512 step limit
- **Baseline**: PIBT greedy should achieve ~40-50% success rate on these maps
- **Target**: MAGAT+ should achieve >70% success rate (as reported in paper)

## Primary: Solution Quality (Sum-of-Costs)
Compare solution quality between methods on solved instances.
- **Metric**: mean_soc (lower is better)
- **Test**: Dense warehouse maps with 128 agents
- **Baseline**: PIBT greedy achieves some success but higher SoC
- **Target**: MAGAT+ achieves lower SoC on solved instances

## Constraint: Success Rate
MAGAT+ with collision shielding must maintain near-100% collision avoidance (verified by POGEMA's soft collision system).

## Ablation: Comparison with PIBT
MAGAT+ should significantly outperform naive PIBT on dense maps, demonstrating the value of learned coordination.
