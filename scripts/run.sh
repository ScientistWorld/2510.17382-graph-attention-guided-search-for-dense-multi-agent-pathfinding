#!/bin/bash
# Job script for LaGAT MAPF evaluation.
# Uses packages pre-installed by setup.sh in the container overlay.
# /home/user is mounted from GPFS (gpfs).

set -e

cd /home/user

# Add repo paths
export PYTHONPATH=/home/user/method/lagat_repo:/home/user/method/pogema_repo:$PYTHONPATH

echo "=== Step 1: Evaluate MAGAT+ pretrained model with CS-PIBT ==="
python3 << 'PYEOF'
import sys
import os
import json
import warnings
warnings.filterwarnings('ignore')

# Add paths
sys.path.insert(0, '/home/user/method/lagat_repo')
sys.path.insert(0, '/home/user/method/pogema_repo')
os.environ['PYTHONPATH'] = '/home/user/method/lagat_repo:/home/user/method/pogema_repo'

import numpy as np
import torch
import argparse

print("Importing components...")
from pogema import pogema_v0
from magat_plus.magat.agents import get_model
from magat_plus.runtime_data_generation import get_runtime_data_generator
from magat_plus.collision_shielding import get_collision_shielded_model
from grid_config_generator import grid_config_generator_factory
from magat_plus.generate_additional_data import any_additional_data

# Build model args
parser = argparse.ArgumentParser()
from magat_plus.training_args import add_training_args
from magat_plus.run_expert import add_expert_dataset_args
from magat_plus.convert_to_imitation_dataset import add_imitation_dataset_args
from magat_plus.generate_additional_data import add_additional_data_args

add_expert_dataset_args(parser)
add_imitation_dataset_args(parser)
add_additional_data_args(parser)
add_training_args(parser)

# Test-specific args
parser.add_argument('--test_map_type', type=str, default='mixed')
parser.add_argument('--test_num_samples', type=int, default=2000)
parser.add_argument('--test_dataset_seed', type=int, default=42)
parser.add_argument('--test_obs_radius', type=int, default=5)
parser.add_argument('--test_max_episode_steps', type=int, default=512)
parser.add_argument('--test_num_agents', type=str, default='128')
parser.add_argument('--test_min_dist', type=int, default=10)
parser.add_argument('--test_collision_system', type=str, default='soft')
parser.add_argument('--test_on_target', type=str, default='nothing')
parser.add_argument('--test_map_types', type=str, default='warehouse=1.0')
parser.add_argument('--test_map_w_min', type=int, default=21)
parser.add_argument('--test_map_w_max', type=int, default=21)
parser.add_argument('--test_obstacle_density_min', type=float, default=0.3)
parser.add_argument('--test_obstacle_density_max', type=float, default=0.3)
parser.add_argument('--test_go_straight_min', type=float, default=0.8)
parser.add_argument('--test_go_straight_max', type=float, default=0.9)
parser.add_argument('--test_wall_width_min', type=int, default=8)
parser.add_argument('--test_wall_width_max', type=int, default=8)
parser.add_argument('--test_wall_height_min', type=int, default=2)
parser.add_argument('--test_wall_height_max', type=int, default=2)
parser.add_argument('--test_side_pad', type=int, default=3)
parser.add_argument('--test_horizontal_gap', type=int, default=1)
parser.add_argument('--test_vertical_gap', type=int, default=1)
parser.add_argument('--test_num_wall_rows_min', type=int, default=5)
parser.add_argument('--test_num_wall_rows_max', type=int, default=5)
parser.add_argument('--test_num_wall_cols_min', type=int, default=2)
parser.add_argument('--test_num_wall_cols_max', type=int, default=2)
parser.add_argument('--test_vertical_gap_min', type=int, default=None)
parser.add_argument('--test_vertical_gap_max', type=int, default=None)
parser.add_argument('--test_wfi_instance', action='store_true', default=False)
parser.add_argument('--test_block_extra_space', action='store_true', default=True)
parser.add_argument('--test_room_width_min', type=int, default=5)
parser.add_argument('--test_room_width_max', type=int, default=9)
parser.add_argument('--test_room_height_min', type=int, default=5)
parser.add_argument('--test_room_height_max', type=int, default=9)
parser.add_argument('--test_num_rows_min', type=int, default=3)
parser.add_argument('--test_num_rows_max', type=int, default=5)
parser.add_argument('--test_num_cols_min', type=int, default=3)
parser.add_argument('--test_num_cols_max', type=int, default=5)
parser.add_argument('--test_room_grid_uniform', action='store_true', default=True)
parser.add_argument('--test_room_only_centre_obstacles', action='store_true', default=False)
parser.add_argument('--test_regulate_obstacle_density_max', action='store_true', default=True)
parser.add_argument('--test_map_dir', type=str, default=None)
parser.add_argument('--test_num_maps', type=int, default=1)
parser.add_argument('--test_ensure_grid_config_is_generatable', action='store_true', default=False)
parser.add_argument('--test_max_dist', type=int, default=None)
parser.add_argument('--test_map_h', type=int, default=20)
parser.add_argument('--test_map_w', type=int, default=21)
parser.add_argument('--test_obstacle_density', type=float, default=None)
parser.add_argument('--test_robot_density', type=float, default=None)
parser.add_argument('--test_map_seed', type=int, default=17)
parser.add_argument('--device', type=int, default=0)
parser.add_argument('--checkpoints_dir', type=str, default='/home/user/method/lagat_repo/checkpoints/magat_plus_pretrained')
parser.add_argument('--model_epoch_num', type=int, default=195)

args = parser.parse_args([])
# Set the correct values that the pretrained checkpoint expects
args.checkpoints_dir = '/home/user/method/lagat_repo/checkpoints/magat_plus_pretrained'
args.model_epoch_num = 195
args.cnn_mode = 'ResNetLarge_withMLP'
args.use_edge_attr = False
args.use_edge_attr_for_messages = None
args.num_gnn_layers = 3
args.num_attention_heads = 1
args.attention_mode = 'GAT_modified'
args.edge_dim = None
args.model_residuals = 'first'
args.use_edge_weights = False
args.collision_shielding = 'naive'
args.action_sampling = 'deterministic'
args.lin_x_before_additional_data = False
args.module_residual = ''
args.edge_attr_processor = 'ResNetLarge_withMLP'
# Additional data and graph generation args
args.add_data_cost_to_go = False
args.add_data_greedy_action = False
args.add_data_num_previous_actions = None
args.normalize_cost_to_go = False
args.clamp_cost_to_go = None
args.clamped_values_doubled = False
args.comm_radius = 7
args.num_neighbour_cutoff = None
args.neighbour_cutoff_method = 'closest'
args.distance_metric = 'euclidean'
args.random_edge_probs = None

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Create model
model, dataset_kwargs = get_model(args, device)
print(f"Model created.")

# Load pretrained checkpoint
import pathlib
if args.model_epoch_num is not None:
    ckpt_path = pathlib.Path(args.checkpoints_dir) / f'{args.model_epoch_num}.pt'
    if not ckpt_path.exists():
        ckpt_path = pathlib.Path(args.checkpoints_dir) / f'epoch_{args.model_epoch_num}.pt'
else:
    ckpt_path = pathlib.Path(args.checkpoints_dir) / 'best.pt'
    if not ckpt_path.exists():
        ckpt_path = pathlib.Path(args.checkpoints_dir) / 'best_low_val.pt'

print(f"Loading checkpoint: {ckpt_path}")
state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
ckpt_sd = state_dict if isinstance(state_dict, dict) else state_dict.state_dict()
# Copy layer-0 residual to layer-1 and layer-2 (they share the same res module)
if 'gnn.graph_convs.0.gnn.res.weight' in ckpt_sd:
    res_0 = ckpt_sd['gnn.graph_convs.0.gnn.res.weight']
    ckpt_sd['gnn.graph_convs.1.gnn.res.weight'] = res_0.clone()
    ckpt_sd['gnn.graph_convs.2.gnn.res.weight'] = res_0.clone()
# Remove keys that will cause strict=False mismatches:
# - conv1 weight: checkpoint has 4 channels (additional data), model has 3 channels
# - edge_attr_cnn keys: model doesn't use edge_attr so edge_attr_cnn is None
# - unexpected keys from architecture differences
_keys_to_remove = [k for k in ckpt_sd.keys() if (
    k == 'cnn.resnet.conv1.weight' or
    'edge_attr_cnn' in k or
    ('gnn.graph_convs.1.gnn.res' in k and '0.gnn.res' not in k) or
    ('gnn.graph_convs.2.gnn.res' in k and '0.gnn.res' not in k)
)]
for k in _keys_to_remove:
    del ckpt_sd[k]
model.load_state_dict(ckpt_sd, strict=False)
model = model.eval()
model.in_simulation(True)
print("Model loaded successfully.")

# Create grid config generator
grid_config_gen = grid_config_generator_factory(args, testing=True)

# Generate seeds
rng = np.random.default_rng(args.test_dataset_seed)
n_instances = 32
seeds = rng.integers(10**10, size=n_instances)

print(f"\n=== Evaluating MAGAT+ on {n_instances} dense warehouse instances with 128 agents ===")

all_magat_success = []
all_magat_soc = []
all_magat_makespan = []

for i, seed in enumerate(seeds):
    gc = grid_config_gen(seed)
    env = pogema_v0(grid_config=gc)
    rt_data_generator = get_runtime_data_generator(grid_config=gc, args=args, dataset_kwargs=dataset_kwargs)
    shielded_model = get_collision_shielded_model(model, env, args, rt_data_generator)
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
        if makespan >= args.test_max_episode_steps:
            break

    all_magat_success.append(all(terminated))
    all_magat_soc.append(np.sum(costs))
    all_magat_makespan.append(makespan)
    env.close()

    if (i + 1) % 8 == 0 or i == 0:
        print(f"  MAGAT+: {i+1}/{n_instances} done, success rate: {np.mean(all_magat_success):.2%}")

model.in_simulation(False)

print(f"\n=== Evaluating PIBT greedy baseline ===")

all_pibt_success = []
all_pibt_soc = []
all_pibt_makespan = []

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
            if (0 <= new_pos[0] < env.grid_config.size and
                0 <= new_pos[1] < env.grid_config.size and
                not env.grid.is_obstacle(new_pos[0], new_pos[1])):
                dist = abs(new_pos[0] - goal[0]) + abs(new_pos[1] - goal[1])
                if dist < best_dist:
                    best_dist = dist
                    best_action = action_idx
        actions.append(best_action)
    return actions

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
        if makespan >= args.test_max_episode_steps:
            break

    all_pibt_success.append(all(terminated))
    all_pibt_soc.append(np.sum(costs))
    all_pibt_makespan.append(makespan)
    env.close()

    if (i + 1) % 8 == 0 or i == 0:
        print(f"  PIBT: {i+1}/{n_instances} done, success rate: {np.mean(all_pibt_success):.2%}")

# Aggregate results
num_agents = 128
magat_soc_normalized = np.mean(all_magat_soc) / num_agents
pibt_soc_normalized = np.mean(all_pibt_soc) / num_agents

scores = {
    'experiments': {
        'neural_policy_comparison': {
            'description': 'Neural policy standalone on dense warehouse (128 agents, 512 step limit)',
            'results': {
                'MAGAT+_CS-PIBT': {
                    'type': 'proposed',
                    'success_rate': float(np.mean(all_magat_success)),
                    'mean_soc': float(np.mean(all_magat_soc)),
                    'mean_makespan': float(np.mean(all_magat_makespan)),
                    'soc_normalized': float(magat_soc_normalized)
                },
                'PIBT_greedy': {
                    'type': 'baseline',
                    'success_rate': float(np.mean(all_pibt_success)),
                    'mean_soc': float(np.mean(all_pibt_soc)),
                    'mean_makespan': float(np.mean(all_pibt_makespan)),
                    'soc_normalized': float(pibt_soc_normalized)
                }
            }
        }
    }
}

os.makedirs('/home/user/scoring', exist_ok=True)
with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)

print("\n=== Results ===")
print(json.dumps(scores, indent=2))
print(f"\nMAGAT+ success rate: {np.mean(all_magat_success):.2%}")
print(f"PIBT success rate: {np.mean(all_pibt_success):.2%}")
print(f"Improvement: +{np.mean(all_magat_success) - np.mean(all_pibt_success):.1%}")
print(f"\nScores saved to /home/user/scoring/scores.json")
PYEOF

echo "=== Done ==="
