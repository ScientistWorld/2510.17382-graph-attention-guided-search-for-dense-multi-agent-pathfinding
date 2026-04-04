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

After initial solution:
- Large Neighborhood Search selects agent subsets
- Re-plan subset using LaCAM
- Accept improvements
- Run until time budget exhausted

## Main Claims

**Primary:** LaGAT achieves better solution quality than LaCAM3 on dense MAPF instances (normalized SoC ~1.5-2.0 vs ~2.5+ for lacam3)

**Secondary:** MAGAT+ alone achieves competitive success rates with fast inference

**Ablation:** Each component (pre-training, fine-tuning, neural guidance, deadlock detection) contributes to overall performance
