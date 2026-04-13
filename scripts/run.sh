#!/bin/bash
# Job script for LaGAT MAPF evaluation.
# Uses packages pre-installed by setup.sh in the container overlay.
# /home/user is mounted from GPFS (gpfs).

set -e

cd /home/user

# Use venv Python 3.12 (bypasses overlay's broken Python 3.13)
PYTHON="/home/user/venv/bin/python3.12"

# Add CUDA lib paths so venv's Python can find libcudart, libnccl, etc.
# The venv bundles its own nvidia packages and torch libs - add them to the linker path
export LD_LIBRARY_PATH="/home/user/venv/lib/python3.12/site-packages/nvidia:/home/user/venv/lib/python3.12/site-packages/torch/lib:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu:/usr/lib:$LD_LIBRARY_PATH"

# Ensure venv packages are in the path
export PYTHONPATH="/home/user/venv/lib/python3.12/site-packages:/home/user/method/lagat_repo:/home/user/method/pogema_repo:$PYTHONPATH"

# Diagnose: check which torch package is loading
echo "=== Diagnostic: torch package location ==="
"$PYTHON" -c "
import sys, os
print('Python:', sys.executable)
print('LD_LIBRARY_PATH:', os.environ.get('LD_LIBRARY_PATH',''))
print('sys.path[:3]:', sys.path[:3])
import torch
print('torch.__file__:', torch.__file__)
print('torch._C exists:', hasattr(torch, '_C'))
try:
    print('torch._C.__file__:', torch._C.__file__)
except Exception as e:
    print('torch._C error:', e)
" 2>&1

echo ""
echo "=== GPU Availability Check ==="
"$PYTHON" -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"

echo ""
echo "=== Step 1: Evaluate MAGAT+ pretrained model with CS-PIBT ==="
"$PYTHON" << 'PYEOF'
import sys
import os
import json
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, '/home/user/method/lagat_repo')
sys.path.insert(0, '/home/user/method/pogema_repo')
os.environ['PYTHONPATH'] = '/home/user/method/lagat_repo:/home/user/method/pogema_repo'

import numpy as np
import torch
import argparse

from pogema import pogema_v0
from magat_plus.magat.agents import get_model
from magat_plus.runtime_data_generation import get_runtime_data_generator
from magat_plus.collision_shielding import get_collision_shielded_model
from grid_config_generator import grid_config_generator_factory
from magat_plus.training_args import add_training_args
from magat_plus.run_expert import add_expert_dataset_args
from magat_plus.convert_to_imitation_dataset import add_imitation_dataset_args
from magat_plus.generate_additional_data import add_additional_data_args

# Build model args
parser = argparse.ArgumentParser()
add_expert_dataset_args(parser)
add_imitation_dataset_args(parser)
add_additional_data_args(parser)
add_training_args(parser)

args = parser.parse_args([])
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
args.imitation_learning_model = 'MAGATPlus'
args.embedding_size = 128
args.obs_radius = 5
args.train_on_terminated_agents = True
args.recursive_oe = True
args.load_positions_separately = True
args.checkpoints_dir = '/home/user/method/lagat_repo/checkpoints/magat_plus_pretrained'
args.model_epoch_num = 195

# Grid config args for dense warehouse
args.test_dataset_seed = 42
args.test_max_episode_steps = 512
args.test_map_types = 'warehouse=1.0'
args.test_map_w_min = args.test_map_w_max = 21
args.test_obstacle_density_min = args.test_obstacle_density_max = 0.3
args.test_go_straight_min = args.test_go_straight_max = 0.85
args.test_wall_width_min = args.test_wall_width_max = 8
args.test_wall_height_min = args.test_wall_height_max = 2
args.test_side_pad = 3
args.test_horizontal_gap = 1
args.test_vertical_gap = 1
args.test_num_wall_rows_min = args.test_num_wall_rows_max = 5
args.test_num_wall_cols_min = args.test_num_wall_cols_max = 2
args.test_block_extra_space = True
args.test_room_width_min = 5
args.test_room_width_max = 9
args.test_room_height_min = 5
args.test_room_height_max = 9
args.test_num_rows_min = 3
args.test_num_rows_max = 5
args.test_num_cols_min = 3
args.test_num_cols_max = 5
args.test_room_grid_uniform = True
args.test_regulate_obstacle_density_max = True
args.test_map_dir = None
args.test_num_maps = 1
args.test_ensure_grid_config_is_generatable = False
args.test_wfi_instance = False
args.test_vertical_gap_min = None
args.test_vertical_gap_max = None
args.test_map_type = 'mixed'
args.test_num_samples = 2000
args.test_obs_radius = 5
args.test_num_agents = '128'
args.test_min_dist = 10
args.test_collision_system = 'soft'
args.test_on_target = 'nothing'
args.test_max_dist = None
args.test_map_h = 20
args.test_map_w = 21
args.test_obstacle_density = None
args.test_robot_density = None
args.test_map_seed = 17
args.test_room_only_centre_obstacles = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Create model
model, dataset_kwargs = get_model(args, device)
print("Model created.")

# Load pretrained checkpoint
import pathlib
ckpt_path = pathlib.Path(args.checkpoints_dir) / f'{args.model_epoch_num}.pt'
print(f"Loading checkpoint: {ckpt_path}")
state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
ckpt_sd = state_dict if isinstance(state_dict, dict) else state_dict.state_dict()

# Copy layer-0 residual to layer-1 and layer-2
if 'gnn.graph_convs.0.gnn.res.weight' in ckpt_sd:
    res_0 = ckpt_sd['gnn.graph_convs.0.gnn.res.weight']
    ckpt_sd['gnn.graph_convs.1.gnn.res.weight'] = res_0.clone()
    ckpt_sd['gnn.graph_convs.2.gnn.res.weight'] = res_0.clone()

# Remove keys that won't match (architecture differences)
_keys_to_remove = [k for k in list(ckpt_sd.keys()) if (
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

# Generate seeds for 32 instances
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

def pibt_policy(observations, env):
    actions = []
    for obs in observations:
        pos = obs['global_xy']
        goal = obs['goal_xy']
        best_action = 4
        best_dist = abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
        for action_idx, move in enumerate(env.grid_config.MOVES[:4]):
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

all_pibt_success = []
all_pibt_soc = []
all_pibt_makespan = []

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
magat_sr = float(np.mean(all_magat_success))
magat_soc_norm = float(np.mean(all_magat_soc) / num_agents)
pibt_sr = float(np.mean(all_pibt_success))
pibt_soc_norm = float(np.mean(all_pibt_soc) / num_agents)

scores = {
    'experiments': {
        'neural_policy_comparison': {
            'description': 'Neural policy standalone on dense warehouse (128 agents, 512 step limit)',
            'results': {
                'MAGAT+_CS-PIBT': {
                    'type': 'proposed',
                    'success_rate': magat_sr,
                    'mean_soc': float(np.mean(all_magat_soc)),
                    'mean_makespan': float(np.mean(all_magat_makespan)),
                    'soc_normalized': magat_soc_norm
                },
                'PIBT_greedy': {
                    'type': 'baseline',
                    'success_rate': pibt_sr,
                    'mean_soc': float(np.mean(all_pibt_soc)),
                    'mean_makespan': float(np.mean(all_pibt_makespan)),
                    'soc_normalized': pibt_soc_norm
                }
            }
        }
    }
}

os.makedirs('/home/user/scoring', exist_ok=True)
with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)

print("\n=== Results ===")
print(f"MAGAT+ success rate: {magat_sr:.2%} (paper: 87%)")
print(f"MAGAT+ normalized SoC: {magat_soc_norm:.3f} (paper: 256/128=2.0)")
print(f"PIBT success rate: {pibt_sr:.2%} (paper: 45%)")
print(f"PIBT normalized SoC: {pibt_soc_norm:.3f} (paper: 512/128=4.0)")
print(f"\nScores saved to /home/user/scoring/scores.json")
PYEOF

echo ""
echo "=== Done ==="
