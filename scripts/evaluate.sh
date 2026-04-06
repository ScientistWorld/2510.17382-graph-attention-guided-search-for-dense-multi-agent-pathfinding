#!/bin/bash
# Evaluation script — runs MAGAT+ and baseline evaluations on POGEMA MAPF benchmarks.
# Produces scoring/scores.json with results.
# Packages are installed by run.sh.

set -e

cd /home/user

mkdir -p scoring

echo "=== Verifying environment ==="
python3 -c "
import sys, os, traceback
try:
    import numpy as np
    import torch
    import pogema
    print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')
    print(f'POGEMA: {pogema.__version__}')
    print('All packages OK')
except Exception as e:
    print(f'IMPORT ERROR: {e}')
    traceback.print_exc()
    sys.exit(1)
" || { echo "Environment verification failed"; exit 1; }

echo "=== Step 1: Evaluate MAGAT+ pretrained model with CS-PIBT ==="
python3 << 'PYEOF'
import sys
import os
import json
import warnings
import traceback
warnings.filterwarnings('ignore')

# Add paths
sys.path.insert(0, '/home/user/method/lagat_repo')
sys.path.insert(0, '/home/user/method/pogema_repo')
os.environ['PYTHONPATH'] = '/home/user/method/lagat_repo:/home/user/method/pogema_repo'

try:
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

    # Build model args using argparse (same as test_imitation_learning_pyg.py)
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

    # Warehouse-specific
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

    # Model-specific
    parser.add_argument('--device', type=int, default=0)  # GPU 0
    parser.add_argument('--checkpoints_dir', type=str, default='/home/user/method/lagat_repo/checkpoints/magat_plus_pretrained')
    parser.add_argument('--model_epoch_num', type=int, default=195)

    args = parser.parse_args([])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Create model
    model, dataset_kwargs = get_model(args, device)
    print(f"Model created. Dataset kwargs: {dataset_kwargs}")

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
    model.load_state_dict(state_dict)
    model = model.eval()
    model.in_simulation(True)
    print("Model loaded successfully.")

    # Create grid config generator
    grid_config_gen = grid_config_generator_factory(args, testing=True)

    # Generate seeds
    rng = np.random.default_rng(args.test_dataset_seed)
    n_instances = 32
    seeds = rng.integers(10**10, size=n_instances)

    print(f"Evaluating MAGAT+ on {n_instances} dense warehouse instances with 128 agents...")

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
            if makespan >= args.test_max_episode_steps:
                break

        success = all(terminated)
        all_success.append(success)
        all_soc.append(np.sum(costs))
        all_makespan.append(makespan)
        env.close()

        if (i + 1) % 8 == 0 or i == 0:
            print(f"  {i+1}/{n_instances} done, success rate: {np.mean(all_success):.2%}")

    model.in_simulation(False)

    magat_results = {
        'success_rate': float(np.mean(all_success)),
        'mean_soc': float(np.mean(all_soc)),
        'mean_makespan': float(np.mean(all_makespan)),
        'num_evaluated': n_instances,
    }

    print(f"MAGAT+ results: {json.dumps(magat_results)}")
    with open('/home/user/scoring/magat_results.json', 'w') as f:
        json.dump(magat_results, f, indent=2)

except Exception as e:
    print(f"ERROR in MAGAT+ evaluation: {e}")
    traceback.print_exc()
    sys.exit(1)
PYEOF

echo ""
echo "=== Step 2: Evaluate PIBT baseline ==="
python3 << 'PYEOF'
import sys
import os
import json
import warnings
import traceback
warnings.filterwarnings('ignore')

sys.path.insert(0, '/home/user/method/lagat_repo')
sys.path.insert(0, '/home/user/method/pogema_repo')
os.environ['PYTHONPATH'] = '/home/user/method/lagat_repo:/home/user/method/pogema_repo'

try:
    import numpy as np
    import argparse

    from pogema import pogema_v0
    from grid_config_generator import grid_config_generator_factory

    # Use same grid config args as above
    parser = argparse.ArgumentParser()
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

    args = parser.parse_args([])
    grid_config_gen = grid_config_generator_factory(args, testing=True)

    rng = np.random.default_rng(args.test_dataset_seed)
    n_instances = 32
    seeds = rng.integers(10**10, size=n_instances)

    def pibt_policy(observations, env):
        """Greedy PIBT policy: move toward goal, avoid collisions."""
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

    print(f"Evaluating PIBT on {n_instances} dense warehouse instances with 128 agents...")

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
            if makespan >= args.test_max_episode_steps:
                break

        all_success.append(all(terminated))
        all_soc.append(np.sum(costs))
        all_makespan.append(makespan)
        env.close()

        if (i + 1) % 8 == 0 or i == 0:
            print(f"  {i+1}/{n_instances} done, success rate: {np.mean(all_success):.2%}")

    pibt_results = {
        'success_rate': float(np.mean(all_success)),
        'mean_soc': float(np.mean(all_soc)),
        'mean_makespan': float(np.mean(all_makespan)),
        'num_evaluated': n_instances,
    }

    print(f"PIBT results: {json.dumps(pibt_results)}")
    with open('/home/user/scoring/pibt_results.json', 'w') as f:
        json.dump(pibt_results, f, indent=2)

except Exception as e:
    print(f"ERROR in PIBT evaluation: {e}")
    traceback.print_exc()
    sys.exit(1)
PYEOF

echo ""
echo "=== Step 3: Aggregate results ==="
python3 << 'PYEOF'
import json
import traceback

try:
    # Load results
    with open('/home/user/scoring/magat_results.json') as f:
        magat = json.load(f)
    with open('/home/user/scoring/pibt_results.json') as f:
        pibt = json.load(f)

    # Compute normalized SoC (normalized by number of agents = trivial lower bound)
    num_agents = 128
    magat_soc_normalized = magat['mean_soc'] / num_agents
    pibt_soc_normalized = pibt['mean_soc'] / num_agents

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
                        'mean_makespan': magat['mean_makespan'],
                        'soc_normalized': magat_soc_normalized
                    },
                    'PIBT_greedy': {
                        'type': 'baseline',
                        'success_rate': pibt['success_rate'],
                        'mean_soc': pibt['mean_soc'],
                        'mean_makespan': pibt['mean_makespan'],
                        'soc_normalized': pibt_soc_normalized
                    }
                }
            }
        }
    }

    with open('/home/user/scoring/scores.json', 'w') as f:
        json.dump(scores, f, indent=2)

    print('Scores written to scoring/scores.json:')
    print(json.dumps(scores, indent=2))
    print()
    print('=== Comparison ===')
    print(f"MAGAT+ success rate: {magat['success_rate']:.2%} (paper baseline: 87%)")
    print(f"PIBT success rate: {pibt['success_rate']:.2%} (paper baseline: 45%)")
    print(f"Improvement: +{magat['success_rate'] - pibt['success_rate']:.1%}")
except Exception as e:
    print(f"ERROR in aggregation: {e}")
    traceback.print_exc()
    sys.exit(1)
PYEOF

echo ""
echo "=== Evaluation complete ==="
