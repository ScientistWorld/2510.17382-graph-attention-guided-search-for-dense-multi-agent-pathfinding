# Problem Definition: Dense Multi-Agent Pathfinding (MAPF)

## Research Question

How to find high-quality collision-free paths for multiple agents on a grid map, where agents must navigate from their start positions to goal positions without colliding with each other? The challenge is especially acute in dense scenarios with many agents in constrained spaces.

## Why It Matters

Multi-agent pathfinding is fundamental to warehouse automation, robot swarms, and video game AI. Dense scenarios with many agents in tight spaces are computationally hard because a planner must maintain reliability while still finding low-cost paths under a short budget.

## Success Criteria

A successful MAPF planner must:
- Find collision-free paths for all agents (vertex and edge collision-free)
- Minimize sum-of-costs (total travel time across all agents)
- Handle dense scenarios reliably (near-100% success rate)
- Run in real-time (within seconds, not minutes)
- Scale to 100+ agents in constrained environments

## Formal Definition

**Input:**
- Grid graph G = (V, E): 4-connected grid (each cell connects to up/down/left/right neighbors)
- Agent set A = {1, 2, ..., n}
- Start positions s_i ∈ V for each agent i
- Goal positions g_i ∈ V for each agent i

**Constraints:**
- Vertex collision: ∀t, ∀i≠j: v_i^t ≠ v_j^t
- Edge collision: ∀t, ∀i≠j: (v_i^t, v_i^{t+1}) ≠ (v_j^{t+1}, v_j^t)

**Output:**
- Path π_i = (v^0 = s_i, v^1, ..., v^{T_i} = g_i) for each agent i

**Objective:**
- Minimize sum-of-costs: SoC = Σ_i T_i where T_i is the timestep agent i reaches g_i

## Instance Generation

- **Map sizes**: 17×17 to 21×21 grids
- **Obstacle density**: 0-30% random obstacles, or maze-like corridors
- **Agent counts**: 16, 24, 32, 48, 64, 80, 96, 128, 160 agents
- **Start/goal**: Random placement with minimum distance constraints
- **Map types**: Warehouse (shelves/corridors), Room (divided spaces), Maze (winding paths), Empty (open space)
