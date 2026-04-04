#!/bin/bash
# Run baseline MAPF planners for comparison.

set -e

cd /home/user

echo "=== Running baseline evaluations ==="

# PIBT baseline is already included in evaluate.sh
# This script can be extended to run additional baselines

# Example: run just the PIBT baseline
python3 -c "
import sys
sys.path.insert(0, 'method/lagat_repo')
sys.path.insert(0, 'method/pogema_repo')

from pogema import pogema_v0
from grid_config_generator import grid_config_generator_factory
import numpy as np

class GCArgs:
    map_type = 'mixed'
    map_types = 'warehouse=1.0'
    map_h = 21
    map_w = 21
    max_episode_steps = 512
    obs_radius = 5
    collision_system = 'soft'
    on_target = 'nothing'
    num_agents = '128'
    min_dist = 10
    obstacle_density = 0.3
    robot_density = 0.3
    map_w_min = 21
    map_w_max = 21
    map_h_min = 21
    map_h_max = 21
    obstacle_density_min = 0.3
    obstacle_density_max = 0.3
    go_straight_min = 0.8
    go_straight_max = 0.9
    wall_width_min = 8
    wall_width_max = 8
    wall_height_min = 2
    wall_height_max = 2
    vertical_gap = 1
    horizontal_gap = 1
    num_wall_rows_min = 5
    num_wall_rows_max = 5
    num_wall_cols_min = 2
    num_wall_cols_max = 2
    side_pad = 3
    vertical_gap_min = None
    vertical_gap_max = None
    room_width_min = 5
    room_width_max = 9
    room_height_min = 5
    room_height_max = 9
    num_rows_min = 3
    num_rows_max = 5
    num_cols_min = 3
    num_cols_max = 5
    room_grid_uniform = True
    room_only_centre_obstacles = False
    block_extra_space = True
    regulate_obstacle_density_max = True

gc_args = GCArgs()
grid_config_gen = grid_config_generator_factory(gc_args, testing=True)
rng = np.random.default_rng(42)
seeds = rng.integers(10**10, size=32)

def pibt_policy(observations, env):
    moves = env.grid_config.MOVES
    actions = []
    for obs in observations:
        pos = obs['global_xy']
        goal = obs['goal_xy']
        best_action = 4
        best_dist = abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
        for action_idx, move in enumerate(moves[:4]):
            new_pos = (pos[0] + move[0], pos[1] + move[1])
            if (0 <= new_pos[0] < env.grid_config.map_width and
                0 <= new_pos[1] < env.grid_config.map_height and
                not env.grid.is_obstacle(new_pos[0], new_pos[1])):
                dist = abs(new_pos[0] - goal[0]) + abs(new_pos[1] - goal[1])
                if dist < best_dist:
                    best_dist = dist
                    best_action = action_idx
        actions.append(best_action)
    return actions

all_success = []
all_soc = []

for seed in seeds:
    gc = grid_config_gen(seed)
    env = pogema_v0(grid_config=gc)
    observations, _ = env.reset()
    makespan = 0
    costs = np.ones(env.get_num_agents())

    while True:
        actions = pibt_policy(observations, env)
        observations, _, terminated, truncated, _ = env.step(actions)
        makespan += 1
        at_goals = np.array(env.was_on_goal)
        costs[~at_goals] = makespan + 1
        if all(terminated) or all(truncated):
            break
        if makespan >= 512:
            break

    all_success.append(all(terminated))
    all_soc.append(np.sum(costs))
    env.close()

print(f'PIBT Baseline: success_rate={np.mean(all_success):.3f}, mean_soc={np.mean(all_soc):.1f}')
"

echo "=== Baseline evaluation complete ==="
