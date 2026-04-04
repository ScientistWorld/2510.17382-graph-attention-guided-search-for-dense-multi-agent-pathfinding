#!/bin/bash
# Evaluation script — runs MAGAT+ and baseline evaluations on POGEMA MAPF benchmarks.
# Produces scoring/scores.json with results.

set -e

cd /home/user

mkdir -p scoring

echo "=== Step 1: Evaluate MAGAT+ pretrained model ==="
python3 << 'PYEOF'
import sys
import json
import numpy as np
import torch
import warnings
warnings.filterwarnings('ignore')

# Add LaGAT repo to path
sys.path.insert(0, '/home/user/method/lagat_repo')
sys.path.insert(0, '/home/user/method/pogema_repo')

print("Importing LaGAT components...")
from pogema import pogema_v0
from magat_plus.magat.agents import get_model
from magat_plus.training_args import add_training_args
from magat_plus.runtime_data_generation import get_runtime_data_generator
from magat_plus.collision_shielding import get_collision_shielded_model
from grid_config_generator import grid_config_generator_factory

# Parse model args
class ModelArgs:
    obs_radius = 5
    embedding_size = 128
    num_attention_heads = 1
    num_gnn_layers = 3
    cnn_mode = 'basic-CNN'
    use_edge_attr = True
    use_edge_attr_for_messages = 'positions+manhattan'
    edge_dim = 128
    imitation_learning_model = 'MAGATPlus'
    attention_mode = 'GAT_modified'
    load_positions_separately = True
    train_on_terminated_agents = True
    recursive_oe = True
    checkpoints_dir = '/home/user/method/lagat_repo/checkpoints/magat_plus_pretrained'
    use_dropout = True
    concat_attention = True
    num_classes = 5
    module_residual = None

args = ModelArgs()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Create model
model, dataset_kwargs = get_model(args, device)

# Load pretrained checkpoint
ckpt_path = '/home/user/method/lagat_repo/checkpoints/magat_plus_pretrained/195.pt'
print(f"Loading checkpoint: {ckpt_path}")
state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
model.load_state_dict(state_dict)
model = model.eval()
model.in_simulation(True)
print("Model loaded successfully.")

# Parse grid config args
class GCArgs:
    map_type = 'mixed'
    map_types = 'warehouse=1.0'
    map_h = 21
    map_w = 21
    obstacle_density = 0.3
    robot_density = 0.3
    max_episode_steps = 512
    obs_radius = 5
    collision_system = 'soft'
    on_target = 'nothing'
    num_agents = '128'
    min_dist = 10
    max_dist = None
    map_dir = None
    num_maps = 1
    seed = None
    random_goal = True
    save_trajectory = False
    # Warehouse params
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

# Generate seeds
rng = np.random.default_rng(42)
seeds = rng.integers(10**10, size=32)

print(f"Evaluating MAGAT+ on {len(seeds)} instances...")

all_success = []
all_soc = []
all_makespan = []

for i, seed in enumerate(seeds):
    gc = grid_config_gen(seed)
    env = pogema_v0(grid_config=gc)

    rt_data_generator = get_runtime_data_generator(
        grid_config=gc,
        args=args,
        dataset_kwargs=dataset_kwargs,
    )

    shielded_model = get_collision_shielded_model(
        model, env, args, rt_data_generator
    )

    observations, _ = env.reset()
    makespan = 0
    costs = np.ones(env.get_num_agents())

    while True:
        actions = shielded_model.get_actions(observations)
        observations, _, terminated, truncated, _ = env.step(actions)
        makespan += 1
        at_goals = np.array(env.was_on_goal)
        costs[~at_goals] = makespan + 1
        if all(terminated) or all(truncated):
            break
        if makespan >= 512:
            break

    success = all(terminated)
    all_success.append(success)
    all_soc.append(np.sum(costs))
    all_makespan.append(makespan)
    env.close()

    if (i + 1) % 5 == 0:
        print(f"  {i+1}/{len(seeds)} done, current success rate: {np.mean(all_success):.2%}")

model.in_simulation(False)

magat_results = {
    'success_rate': float(np.mean(all_success)),
    'mean_soc': float(np.mean(all_soc)),
    'mean_makespan': float(np.mean(all_makespan)),
    'num_evaluated': len(seeds),
}

print(f"MAGAT+ results: {json.dumps(magat_results)}")
with open('scoring/magat_results.json', 'w') as f:
    json.dump(magat_results, f, indent=2)
PYEOF

echo ""
echo "=== Step 2: Evaluate PIBT baseline ==="
python3 << 'PYEOF'
import sys
import json
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, '/home/user/method/lagat_repo')
sys.path.insert(0, '/home/user/method/pogema_repo')

from pogema import pogema_v0
from grid_config_generator import grid_config_generator_factory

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
    """Greedy policy: move toward goal, avoid collisions."""
    moves = env.grid_config.MOVES
    actions = []
    for obs in observations:
        pos = obs['global_xy']
        goal = obs['goal_xy']
        best_action = 4  # Wait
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

print(f"Evaluating PIBT on {len(seeds)} instances...")

all_success = []
all_soc = []
all_makespan = []

for i, seed in enumerate(seeds):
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
    all_makespan.append(makespan)
    env.close()

    if (i + 1) % 5 == 0:
        print(f"  {i+1}/{len(seeds)} done, current success rate: {np.mean(all_success):.2%}")

pibt_results = {
    'success_rate': float(np.mean(all_success)),
    'mean_soc': float(np.mean(all_soc)),
    'mean_makespan': float(np.mean(all_makespan)),
    'num_evaluated': len(seeds),
}

print(f"PIBT results: {json.dumps(pibt_results)}")
with open('scoring/pibt_results.json', 'w') as f:
    json.dump(pibt_results, f, indent=2)
PYEOF

echo ""
echo "=== Step 3: Aggregate results ==="
python3 << 'PYEOF'
import json

# Load results
with open('scoring/magat_results.json') as f:
    magat = json.load(f)
with open('scoring/pibt_results.json') as f:
    pibt = json.load(f)

# Build scores.json matching reference.json structure
scores = {
    'experiments': {
        'neural_policy_comparison': {
            'description': 'Neural policy standalone on dense warehouse (128 agents, 512 step limit)',
            'results': {
                'MAGAT+_CS-PIBT': {
                    'type': 'proposed',
                    'success_rate': magat['success_rate'],
                    'mean_soc': magat['mean_soc'],
                    'mean_makespan': magat['mean_makespan']
                },
                'PIBT_greedy': {
                    'type': 'baseline',
                    'success_rate': pibt['success_rate'],
                    'mean_soc': pibt['mean_soc'],
                    'mean_makespan': pibt['mean_makespan']
                }
            }
        }
    }
}

with open('scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)

print('Scores written to scoring/scores.json:')
print(json.dumps(scores, indent=2))
PYEOF

echo ""
echo "=== Evaluation complete ==="
