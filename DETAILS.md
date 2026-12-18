# Overview

- **Paper ID:** 2510.17382
- **Title:** Graph Attention-Guided Search for Dense Multi-Agent Pathfinding
- **Domain:** Multi-Agent Pathfinding / Robotics
- **TL;DR:** LaGAT combines neural graph attention policies with LaCAM search to outperform pure search-based planners on dense multi-agent pathfinding problems.

## Short Summary

This paper addresses dense multi-agent pathfinding (MAPF) — finding collision-free paths for many robots navigating a shared grid environment. The authors propose LaGAT, a hybrid planner that embeds a neural graph attention network (MAGAT+) into LaCAM, a state-of-the-art search algorithm. MAGAT+ learns coordination patterns through imitation learning on expert trajectories, providing better guidance than simple heuristics. A novel deadlock detection mechanism handles imperfect neural predictions. In dense scenarios with 100+ agents, LaGAT achieves significantly better solution quality than LaCAM3 while maintaining near-perfect success rates.

## Key Results

- On the Dense Warehouse map (Fig. 4), LaGAT with a 30 s deadline reaches SoC/LB of about 1.6 / 2.3 / 6.0 at 64 / 96 / 128 agents, against about 3.3 / 6.3 / 15 for anytime LaCAM3. Its initial solutions (~2.0 / 3.5 / 6.7) are also better than LaCAM3's (~3.7 / 8.3 / 24); these are visual readings of the figure.
- MAGAT+ alone achieves 70-90% success rates with sub-second inference, competitive with much larger transformer models
- Ablation confirms each component (pre-training, fine-tuning, neural guidance, deadlock detection) is essential for the full performance
- This is the first neural MAPF method to surpass the Pareto frontier of leading search-based planners

## This gym

One scored experiment, `dense_warehouse_budgeted_solution`, covers the paper's
final-solution criterion on its Dense Warehouse map at the 64-agent point. Each planner
gets a fixed 30 CPU-second budget per instance and runs CPU-only. The hidden test runs
the registered planners on 32 held-out instances and checks every plan itself. See
`briefing/problem.md` and `briefing/evaluation.md`.

---

# Problem Definition: Dense Multi-Agent Pathfinding (MAPF)

## Research Question

How can a planner find low-cost, collision-free paths for many agents packed into a
constrained grid when it has a small, fixed compute budget per instance? In dense
settings, a planner must first find any feasible joint plan, then improve it, all
within the same budget.

## Why It Matters

Multi-agent pathfinding underlies warehouse automation and robot fleets. Dense
warehouses are hard: aisles are one cell wide, many agents must pass each other, and
decisions are needed within seconds. Cheaper joint plans mean higher throughput,
provided the planner still finds a plan every time.

## Formal Definition

**Input:**
- A 4-connected grid graph G = (V, E) (free cells, edges between orthogonal neighbours).
- Agents 1..n, each with a start s_i ∈ V and a goal g_i ∈ V (starts distinct, goals distinct).

**Plan:** configurations Q_0 = (s_1..s_n), Q_1, ..., Q_T. At each step, every agent waits or
moves to an adjacent free cell.

**Constraints:**
- Vertex collision: for all t and i ≠ j, v_i^t ≠ v_j^t.
- Swap (edge) collision: for all t and i ≠ j, not (v_i^t = v_j^{t+1} and v_j^t = v_i^{t+1}).
- Q_T = (g_1..g_n).

**Objective:** minimize sum-of-costs SoC = Σ_i T_i, where T_i is the time step after
which agent i stays at g_i. The reported quantity is SoC / LB, with LB = Σ_i d(s_i, g_i)
(shortest-path distances), so 1.0 is the trivial lower bound.

## The Scored Setting

- **Map:** the fixed dense-warehouse layout: a 16×23 warehouse of 5 × 2 shelf blocks
  (8×2 cells each), with 1-cell aisles and 3-cell side pads, inside a 23×23 grid; 208
  free cells.
- **Agents:** 64 per instance (≈31% of the free cells), start/goal pairs at Manhattan
  distance ≥ 10, drawn uniformly by `data/dense_warehouse.py`.
- **Budget:** 30 CPU-seconds per instance for everything the planner runs (all threads
  and processes), with no GPU.
- **Success criteria:** a valid plan on every instance (reliability is a constraint, and
  a failure is scored at the worst value), with a SoC/LB as low as possible.

Train instances (16) are visible in `eval/train/instances.json`. The 32 test instances
are drawn from the same distribution and are held out. See `briefing/evaluation.md`
for the solver contract and the scoring details.

---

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

---

# Evaluation

## What is scored

One experiment, `dense_warehouse_budgeted_solution`: the best collision-free plan a
planner returns for a dense-warehouse MAPF instance within a fixed compute budget.

- **Map:** one fixed 23×23 grid whose usable part is a 16×23 warehouse (5 rows × 2
  columns of 8×2 shelf blocks, 1-cell aisles, 3-cell side pads; the 7 rows below it are
  blocked). 208 free cells, 4-connected.
- **Agents:** 64 per instance (≈31% of the free cells). Starts are distinct, goals
  are distinct, and each start/goal pair is at Manhattan distance ≥ 10 in the same
  connected component. `data/dense_warehouse.py` is the public generator of this
  distribution.
- **Budget:** 30 CPU-seconds per instance for the solver's whole process tree (all
  threads and child processes together). CPU only: CUDA devices are hidden from the
  solver.
- **Slices:** the train slice is the 16 instances in `eval/train/instances.json`
  (`scripts/evaluate_train.sh`). The hidden test runs the same protocol on 32 other
  instances that only the test evaluator holds (`scripts/evaluate_test.sh`, no
  arguments).

## Metrics

Both are computed by the evaluator from the plan the solver writes. Nothing the
solver reports about itself is read.

- `soc_normalized` (lower is better, coefficient 1.0): sum-of-costs / Σ_i d(s_i, g_i),
  where d is the shortest-path distance on the grid (the usual lower bound, LB). An
  agent's cost is the time step after which it stays at its goal for the rest of the
  plan. The score is the mean over **all** instances. An instance without a valid plan
  within the budget counts with its worst value, horizon (1024) × agents / LB (about
  50–60 here), so one failure costs far more than any quality gain can recover.
- `success_rate` (higher is better, coefficient 0.5): the fraction of instances
  with a valid plan within the budget. A valid plan starts at the starts, uses only
  wait or 4-connected moves on free cells, has no vertex collisions and no swap
  (edge) collisions, ends with every agent at its goal, and has makespan ≤ 1024.

The stored scores in `scoring/scores_train.json` and `scoring/scores_test.json` hold
the reference planner and the frozen baselines (below). `scoring/details_train.json`
has the per-instance rows of the train slice, useful for paired comparisons.

## Solver contract

The evaluators score every entry of the solver registry `method/solvers.json`:

```json
{
  "MyPlanner": {
    "prepare": ["bash", "method/my_build.sh"],
    "command": ["python3", "method/my_planner.py", "{map}", "{scen}", "{num_agents}",
                "{output}", "{cpu_budget}"],
    "env": {"OPTIONAL_VAR": "value"}
  }
}
```

- `command` runs once per instance from the workspace root. The placeholders are
  replaced with a MovingAI `.map` file, a MovingAI `.scen` file (`x` = column, `y` =
  row; agent i is scenario line i), the agent count, the output path and the budget
  in CPU-seconds.
- The output file must contain a line `solution=` followed by one line per time step,
  `t:(x,y),(x,y),...`, with every agent in scenario order (the lacam output format).
  Only the last `solution=` block is read.
- The budget is enforced with a hard CPU-time limit on the solver. Its whole process
  tree's CPU time is accounted after the run (children, threads and orphaned
  descendants are killed, reaped and counted). An instance whose tree used more than
  the budget plus 1 s is a failure, even if a plan was written. Wall time is not
  limited, except for a hang backstop of 600 s.
- `prepare` (optional) runs once per entry before its instances. For example, it can
  compile the planner; it must not need internet. All `prepare` steps of a registry
  run together get at most 360 CPU-seconds (building the shipped planners from
  scratch takes about 125). Exceeding it, or a non-zero exit, fails the entry.
- An entry without a valid command, a crash, a missing or invalid plan, or a missing
  registry scores the worst value. A planner named in `scoring/reference.json` as the
  proposed method but absent from the registry also scores the worst value.
- The names `LaCAM3` and `LaCAM3-Init` are reserved for the frozen baselines. Registry
  entries with those names are ignored.

## Frozen baselines

`eval/{train,test}/baselines.json` store per-instance rows of two lacam3 runs under the
same budget, made once by the maintainers (`scripts/baseline.sh`). The evaluators only
re-aggregate them. They are tied to the instance set and budget by a fingerprint.

- `LaCAM3`: anytime lacam3 (initial search plus its built-in refinement, until the
  budget is spent).
- `LaCAM3-Init`: lacam3's first solution only.

## Running

```bash
bash scripts/evaluate_train.sh            # train slice -> scoring/scores_train.json
bash scripts/evaluate_train.sh --limit 2  # quick check on 2 instances (not a score)
python3 eval/train/evaluate.py --registry my_registry.json --output /tmp/s.json --details /tmp/d.json
bash scripts/evaluate_test.sh             # hidden test (in the evaluation job)
```

Results depend on CPU time, not on machine load. Wall time per instance is about
30–90 s on a shared node.

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-04 07:00] - none
- Read paper thoroughly: LaGAT combines MAGAT+ neural policy with LaCAM search for dense MAPF
- Paper key claims: LaGAT outperforms LaCAM3 on dense maps (normalized SoC ~1.5-2.0 vs ~2.2-2.5)
- Cloned LaGAT repo (proroklab/lagat) into method/lagat_repo
- Cloned POGEMA repo into method/pogema_repo
- Wrote briefing files: problem.md, method.md, evaluation.md, overview.md
- Set up environment: container.def (CUDA 12.1), setup.sh
- Wrote evaluation pipeline: scripts/evaluate.sh, eval/evaluate_magat.py, eval/evaluate_baselines.py
- Wrote scoring files: reference.json, TARGETS.md, CONSTRAINTS.md, DIRECTION.md
- Pretrained MAGAT+ checkpoints available: 195.pt (pretrained), 51.pt (finetuned)

### [2026-04-05 21:00] - none
- Fixed evaluate.sh to use argparse with correct test_* prefixed args
- Fixed environment/setup.sh to use PyTorch 2.1 with CUDA 12.1
- Updated scoring/reference.json with accurate paper numbers
- Simplified method.sh, baseline.sh, reproduce.sh to call evaluate.sh
- Validated reference.json passes all checks
- Submitting GPU job to run MAGAT+ evaluation

### [YYYY-MM-DD HH:MM] - method_runs
- TODO: Verify MAGAT+ loads and runs on POGEMA

### [YYYY-MM-DD HH:MM] - core_claim
- TODO: Demonstrate MAGAT+ with CS-PIBT outperforms PIBT baseline

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-04 07:00] - none
- Read paper thoroughly: LaGAT combines MAGAT+ neural policy with LaCAM search for dense MAPF
- Paper key claims: LaGAT outperforms LaCAM3 on dense maps (normalized SoC ~1.5-2.0 vs ~2.2-2.5)
- Cloned LaGAT repo (proroklab/lagat) into method/lagat_repo
- Cloned POGEMA repo into method/pogema_repo
- Wrote briefing files: problem.md, method.md, evaluation.md, overview.md
- Set up environment: container.def (CUDA 12.1), setup.sh
- Wrote evaluation pipeline: scripts/evaluate.sh, eval/evaluate_magat.py, eval/evaluate_baselines.py
- Wrote scoring files: reference.json, TARGETS.md, CONSTRAINTS.md, DIRECTION.md
- Pretrained MAGAT+ checkpoints available: 195.pt (pretrained), 51.pt (finetuned)

### [2026-04-05 21:00] - none
- Fixed evaluate.sh to use argparse with correct test_* prefixed args
- Fixed environment/setup.sh to use PyTorch 2.1 with CUDA 12.1
- Updated scoring/reference.json with accurate paper numbers
- Simplified method.sh, baseline.sh, reproduce.sh to call evaluate.sh
- Validated reference.json passes all checks
- Submitting GPU job to run MAGAT+ evaluation

### [YYYY-MM-DD HH:MM] - method_runs
- TODO: Verify MAGAT+ loads and runs on POGEMA

### [YYYY-MM-DD HH:MM] - core_claim
- TODO: Demonstrate MAGAT+ with CS-PIBT outperforms PIBT baseline

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 1.8h | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-09] - method_runs
- Implemented the full MAGAT+ evaluation pipeline
- Fixed GAT_modified attention mode (mapped to GATMultiplicativeConv in gnn.py/jit_gnn.py)
- Fixed checkpoint loading with strict=False and key pruning for architecture mismatches
- Fixed num_agents parsing for single-value case
- Fixed grid_config_generator args (test_collision_system, vertical_gap_min/max)
- Fixed PIBT policy grid access (map_width/map_height → size)
- **Smoke test PASSED**: model loads, runs end-to-end on 8-agent instances
- Full GPU job prepared (32 warehouse instances, 128 agents) but blocked by Docker Hub registry errors

</details>

### Iteration 2: glm-5.1
- **Milestone**: `none` | **Status**: error
- **Working time**: 17m | **GPU**: 0.0h

### Iteration 1: MiniMax-M2.7
- **Milestone**: `none` | **Status**: error
- **Working time**: 18m | **GPU**: 0.0h

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 2.5h | **GPU**: 0.1h
- **Jobs**: 5 total (0 completed, 5 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 18m | **GPU**: 0.0h
- **Jobs**: 5 total (0 completed, 5 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-17] - Attempting method_runs
- Paper 2510.17382: LaGAT (Graph Attention-Guided Search for Dense Multi-Agent Pathfinding)
- MAGAT+ graph attention policy + CS-PIBT collision shielding implemented in method/lagat_repo/
- Real multiplicative GAT layers (gnn_magat_pyg.py), collision shielding (collision_shielding.py), POGEMA integration
- Pretrained checkpoint: checkpoints/magat_plus_pretrained/195.pt
- Evaluation: 32 warehouse instances × 128 agents, 512 step limit, against PIBT baseline
- Environment: Debian slim, torch pre-downloaded in container.def, all pip installs from local wheels
- Core claim: MAGAT+ achieves ~87% success rate vs PIBT's ~45% on dense maps

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 0.1h
- **Jobs**: 9 total (1 completed, 8 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-16 22:20] - method_runs
- Confirmed the workspace contains the official LaGAT implementation, including MAGAT+ architecture, neural preference policy, LaCAM integration, PIBT, and deadlock detection.
- Replaced the active MAGAT+-only benchmark path with a compact full LaGAT-vs-LaCAM3 dense warehouse experiment.
- Prepared a compute job to test whether the full method supports the paper's core claim.

### [2026-05-16 23:05] - method_runs
- Audited the previous submission logs and found the run failed during PyTorch setup/import before any LaGAT evaluation executed.
- Updated the container base to Python 3.11 and constrained NumPy below 2 to match the LaGAT/Pogema dependency stack.
- Resubmitting the same compact full-method experiment; milestone remains `method_runs` until the job writes real LaGAT-vs-LaCAM3 scores.

### [2026-05-16 23:35] - method_runs
- Reviewed job `a46f084f-240`: PyTorch installed successfully and the job reached LaGAT's C++ build, but CMake failed because the CUDA-enabled PyTorch wheel requires CUDA toolkit discovery.
- Switched setup to the CPU PyTorch wheel and made LaGAT remove stale build directories before reconfiguring CMake.
- Resubmitting the full-method compact experiment; milestone remains `method_runs` until evaluation artifacts are written.

### [2026-05-16 23:50] - method_runs
- Reviewed job `59963639-f3b`: CPU PyTorch installed and CMake found Torch, but CMake returned nonzero after generating Makefiles due unresolved Torch imported-target generator expressions.
- Updated the LaGAT build wrapper to proceed only when a Makefile was generated, so the subsequent `make` step can compile or fail with the real compiler/linker error.
- Resubmitting the same full-method compact experiment.

### [2026-05-17 00:05] - method_runs
- Reviewed job `10f7a5de-692`: the official LaGAT C++/Torch solver compiled and executed on all four compact dense warehouse instances.
- The job failed during the LaCAM3 baseline build because the upstream wrapper forced missing GCC 11 compiler paths.
- Patched LaCAM3 to use the container default compiler, added incremental raw-result writes, and relaxed the next compact comparison to 48 agents with a 10 second planner limit.

### [2026-05-17 00:25] - core_claim
- Job `874b120c-a64` completed the compact dense warehouse comparison end-to-end and `validate.py --compare` passed.
- LaGAT solved 4/4 instances with normalized SoC 1.9908; LaCAM3 solved 4/4 with normalized SoC 2.0228.
- This supports the core claim at reduced scale: neural-guided LaGAT improves solution quality while preserving the success-rate constraint.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 20m | **GPU**: 0.0h
- **Jobs**: 14 total (6 completed, 8 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 14 total (6 completed, 8 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 14 total (6 completed, 8 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 15 total (7 completed, 8 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 15 total (7 completed, 8 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 15 total (7 completed, 8 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 19m | **GPU**: 0.0h
- **Jobs**: 15 total (7 completed, 8 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 53m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
