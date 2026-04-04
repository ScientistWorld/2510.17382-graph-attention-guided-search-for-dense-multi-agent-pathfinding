#!/bin/bash
# Run the paper's method (MAGAT+ neural policy).

set -e

cd /home/user

echo "=== Running MAGAT+ evaluation ==="
python3 << 'PYEOF'
import sys
import json
import numpy as np
import torch
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, '/home/user/method/lagat_repo')
sys.path.insert(0, '/home/user/method/pogema_repo')

from pogema import pogema_v0
from magat_plus.magat.agents import get_model
from magat_plus.training_args import add_training_args
from magat_plus.runtime_data_generation import get_runtime_data_generator
from magat_plus.collision_shielding import get_collision_shielded_model
from grid_config_generator import grid_config_generator_factory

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

args = ModelArgs()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model, dataset_kwargs = get_model(args, device)
ckpt_path = '/home/user/method/lagat_repo/checkpoints/magat_plus_pretrained/195.pt'
state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
model.load_state_dict(state_dict)
model = model.eval()
model.in_simulation(True)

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

all_success = []
all_soc = []
all_makespan = []

for seed in seeds:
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
        if makespan >= 512:
            break

    all_success.append(all(terminated))
    all_soc.append(np.sum(costs))
    all_makespan.append(makespan)
    env.close()

model.in_simulation(False)

results = {
    'success_rate': float(np.mean(all_success)),
    'mean_soc': float(np.mean(all_soc)),
    'mean_makespan': float(np.mean(all_makespan)),
    'num_evaluated': len(seeds),
}
print(f'MAGAT+ results: {json.dumps(results)}')
PYEOF

echo "=== Method evaluation complete ==="
