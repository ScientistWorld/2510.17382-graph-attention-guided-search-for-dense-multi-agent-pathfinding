# Paper's Method: LaGAT

## Key Contribution

LaGAT combines a neural graph attention policy (MAGAT+) with LaCAM search to outperform pure search-based planners in dense MAPF scenarios. The key insight is that neural policies can provide better long-horizon coordination guidance than simple heuristics, but need safeguards (deadlock detection) to handle imperfect predictions.

## Approach

### 1. MAGAT+ Neural Policy

An imitation learning policy that predicts actions for each agent from local observations.

**Observation (per agent, R_obs = 5):**
- 4 channels × 11 × 11 pixels
- Channel 1: Obstacle map (binary)
- Channel 2: Agent positions (binary)
- Channel 3: Goal direction (normalized vector)
- Channel 4: Cost-to-go values (normalized shortest-path distance)

**Communication graph:** Agents connect to neighbors within R_comm = 7 cells
**Edge features:** Relative position (x, y) + Manhattan distance

**Architecture:**
1. CNN encoder → node features
2. 3 stacked graph attention layers (vs. 1 in original MAGAT) with:
   - Multiplicative attention: a_ij = x_i^T · (Θ_n · x_j + Θ_e · w_ji)
   - Edge features in both message and attention computation
   - Residual connections
3. MLP decoder → action distribution over 5 actions

### 2. Training

**Pre-training (21K instances):**
- Map sizes: 17×17 to 21×21
- 20% random obstacle maps, 80% maze-like maps
- Agent counts: 16, 24, 32
- Expert: lacam3 planner trajectories
- 200 epochs, AdamW, cosine LR (1e-3 to 1e-6), batch 64
- Dataset aggregation (DAgger): every 4 epochs, re-solve failed instances

**Fine-tuning (1K instances on target map):**
- Agent counts: 32, 48, 64, 80 (higher density)
- 52 epochs
- ~4-8 hours on L40S GPU

### 3. PIBT Collision Shielding

Priority Inheritance with Backtracking (PIBT) generates collision-free configurations:
- Sort actions by neural network preference (probability)
- Agents move to preferred positions
- Blocked agents inherit priority and wait
- Guarantees valid transitions

### 4. LaCAM Search with Neural Guidance

LaCAM explores configuration space using PIBT:
1. Priority queue of search nodes (config + constraints)
2. Pop node, generate successor via PIBT with MAGAT+ preferences
3. Add new configurations to queue
4. Backtrack when all agents at goals

### 5. Deadlock Detection

Detects when MAGAT+ causes livelocks/deadlocks:
- For each agent, check if position unchanged for d timesteps
- If vicinity also unchanged, override with default PIBT heuristic
- Reset constraints and re-explore
- Ensures completeness despite imperfect neural guidance

### 6. LNS Refinement

After the initial solution:
- Large Neighborhood Search repeatedly selects a random subset of agents (1 to 30 agents, capped at N/4).
- It removes their paths and replans them one after another with SIPP against the other agents' paths
  (released code: `lacam/src/lns.cpp`).
- It accepts the new paths if the subset's sum-of-costs does not increase.
- It runs until the time budget is used up.

## Main Claims

**Primary:** LaGAT achieves better solution quality than LaCAM3 on dense MAPF instances (normalized SoC ~1.5-2.0 vs ~2.5+ for lacam3)

**Secondary:** MAGAT+ alone achieves competitive success rates with fast inference

**Ablation:** Each component (pre-training, fine-tuning, neural guidance, deadlock detection) contributes to overall performance

## How the gym runs it

`method/solvers.json` registers the paper's method as `LaGAT`. `method/solvers/lagat.sh` runs
the vendored official C++ planner (`method/lagat_repo/lagat`, built by `method/solvers/build.sh`)
with the released fine-tuned dense-warehouse checkpoint
(`magat_plus_dense_warehouse_finetuned_epoch_51.pt`, fetched by `scripts/download.sh`):

- deterministic preferences, solver seed 0, deadlock detection (default depth 3);
- `--lns --plns_num_refiners 1`: one sequential LNS refiner;
- `--cpu_clock`: the planner's deadline counts process CPU time (gym patch in `utils.cpp`),
  with the libtorch thread pool set to 1 thread;
- deadline = budget − 4 s, as a margin for model loading and writing the plan.

No training is reproduced: the paper's pre-training and fine-tuning are replaced by its
released checkpoint. Inference runs on the CPU (libtorch), not on a GPU.

Variants used to check the gym (`method/variants/`):
- `lagat_init.json`: initial solution only;
- `ablations.json`: no deadlock detection, or no learned guidance;
- `seeds.json`: solver seeds 1 and 2;
- `candidates.json` / `better.json`: LNS neighbourhood variants via the gym flags
  `--lns_spatial_prob` and `--lns_max_group`, whose defaults keep the original LNS.

Shortcut audits are in `method/variants/shortcuts*.json`. Baselines are in
`method/baseline_solvers.json` (lacam3, `method/lagat_repo/lacam3`, with a `--cpu-clock` patch).
