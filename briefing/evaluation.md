# Evaluation

## Metrics

### Primary: Normalized Sum-of-Costs (SoC)
- **Definition:** SoC / Σ_i dist(s_i, g_i) — ratio of actual total travel time to theoretical minimum
- **Lower is better**
- Computed only for successfully solved instances

### Secondary: Success Rate
- **Definition:** Fraction of instances solved within time limit
- **Higher is better**
- Counted per-instance (solved vs. timeout)

### Tertiary: Runtime
- **Definition:** Wall-clock time from start to solution
- **Lower is better**
- Capped at timeout for unsolved instances

## Baselines and Targets

From the paper's results:

### Neural Policy Standalone (POGEMA benchmark, 3,456 instances)
- **MAGAT+ w/ CS-PIBT**: ~70-90% success rate on dense maps, <1s runtime
- **MAPF-GPT-PIBT**: ~70-90% success rate on dense maps, ~10-100s runtime
- **LaCAM3**: 100% success rate, but higher SoC on dense maps

### LaGAT vs. LaCAM3 on Dense Maps (32 instances per setting)

| Map | Agents | LaCAM3 SoC (normalized) | LaGAT SoC (normalized) |
|-----|--------|--------------------------|------------------------|
| Dense Warehouse | 128 | ~2.2-2.5 | ~1.5-2.0 |
| Dense Maze | 128 | ~2.2-2.5 | ~1.5-2.0 |
| Dense Room | 128 | ~2.2-2.5 | ~1.5-2.0 |
| ost003d | 64 | ~1.2 | ~1.3 |
| lak303d | 64 | ~1.1 | ~1.2 |

### Ablation (Dense Warehouse, 128 agents)
- Full LaGAT: SoC ~1.5-1.8, Success ~100%
- No fine-tuning: SoC ~2.0-2.3, Success ~80%
- No pre-training: SoC ~2.5+, Success ~60%
- No neural guidance: SoC ~2.5+, Success ~100%
- No deadlock detection: SoC ~2.5+, Success ~60%
- No search (standalone MAGAT+): Success ~70-90%

## Evaluation Protocol

1. **Generate test instances**: 32 instances per map/density setting
2. **Run each planner**: With 30-60 second timeout
3. **Record metrics**: SoC, success rate, runtime per instance
4. **Aggregate**: Mean and 95% confidence intervals across instances
5. **Compare**: Against paper-reported baselines

### Instance Parameters by Map Type
- Dense Warehouse: 21×21, shelves with corridors, 8-cell wide lanes
- Dense Maze: 21×21, maze-like walls
- Dense Room: 21×21, divided into rooms
- ost003d, lak303d: Standard MAPF benchmark maps (larger, sparser)
- Agent counts: 32, 64, 96, 128 as density increases
