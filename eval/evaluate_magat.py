#!/usr/bin/env python3
"""
Evaluate MAGAT+ neural policy on POGEMA MAPF benchmarks.
Evaluates both standalone MAGAT+ and MAGAT+ with PIBT collision shielding.
"""
import argparse
import json
import numpy as np
import torch
import sys
import os
from pathlib import Path

# Add LaGAT repo to path
sys.path.insert(0, '/home/user/method/lagat_repo')
sys.path.insert(0, '/home/user/method/pogema_repo')

from pogema import pogema_v0, GridConfig
from magat_plus.magat.agents import get_model
from magat_plus.training_args import add_training_args
from magat_plus.convert_to_imitation_dataset import add_imitation_dataset_args
from magat_plus.run_model import run_model_on_grid
from grid_config_generator import grid_config_generator_factory, add_grid_config_args


def add_eval_args(parser):
    parser.add_argument('--checkpoint_path', type=str, required=True,
                        help='Path to the MAGAT+ checkpoint')
    parser.add_argument('--map_type', type=str, default='mixed',
                        help='Map type for evaluation')
    parser.add_argument('--num_agents', type=int, default=32,
                        help='Number of agents')
    parser.add_argument('--num_samples', type=int, default=32,
                        help='Number of instances to evaluate')
    parser.add_argument('--max_episode_steps', type=int, default=512,
                        help='Maximum episode steps')
    parser.add_argument('--timeout', type=int, default=60,
                        help='Timeout per instance in seconds')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    parser.add_argument('--collision_shielding', type=str, default='pibt',
                        choices=['none', 'naive', 'pibt'],
                        help='Collision shielding type')
    parser.add_argument('--sampling', type=str, default='deterministic',
                        choices=['deterministic', 'probabilistic'],
                        help='Action sampling method')
    parser.add_argument('--output_file', type=str, default=None,
                        help='Output JSON file for results')
    return parser


def evaluate_magat(checkpoint_path, grid_config_gen, seeds, args, device):
    """Evaluate MAGAT+ model on a set of instances."""
    from magat_plus.run_expert import add_expert_dataset_args

    # Parse args needed for model
    parser = argparse.ArgumentParser()
    parser = add_expert_dataset_args(parser)
    parser = add_imitation_dataset_args(parser)
    parser = add_training_args(parser)
    parser = add_grid_config_args(parser)
    parser = add_eval_args(parser)
    config = parser.parse_args([])

    # Set key parameters matching the pretrained checkpoint
    config.obs_radius = 5
    config.embedding_size = 128
    config.num_attention_heads = 1
    config.num_gnn_layers = 3
    config.cnn_mode = 'basic-CNN'
    config.use_edge_attr = True
    config.use_edge_attr_for_messages = 'positions+manhattan'
    config.edge_dim = 128
    config.imitation_learning_model = 'MAGATPlus'
    config.attention_mode = 'GAT_modified'
    config.load_positions_separately = True
    config.train_on_terminated_agents = True
    config.recursive_oe = True

    # Set evaluation-specific args
    config.checkpoints_dir = str(Path(checkpoint_path).parent)
    config.model_epoch_num = int(Path(checkpoint_path).stem.split('_')[-1]) if 'epoch_' not in str(checkpoint_path) else int(Path(checkpoint_path).stem.split('_')[-1])

    # Get model
    model, dataset_kwargs = get_model(config, device)

    # Load checkpoint
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.eval()

    # Run evaluation
    results = run_evaluation_loop(model, grid_config_gen, seeds, config, dataset_kwargs, device)
    return results


def run_evaluation_loop(model, grid_config_gen, seeds, config, dataset_kwargs, device):
    """Run the actual evaluation loop."""
    from magat_plus.runtime_data_generation import get_runtime_data_generator
    from magat_plus.collision_shielding import get_collision_shielded_model

    env = None
    all_makespans = []
    all_soc = []
    all_success = []
    all_partial_success = []

    model.in_simulation(True)

    for seed in seeds:
        grid_config = grid_config_gen(seed)
        env = pogema_v0(grid_config=grid_config)

        rt_data_generator = get_runtime_data_generator(
            grid_config=grid_config,
            args=config,
            dataset_kwargs=dataset_kwargs,
        )

        shielded_model = get_collision_shielded_model(
            model, env, config, rt_data_generator=rt_data_generator
        )

        observations, infos = env.reset()

        original_pos = np.array([obs["global_xy"] for obs in observations])
        makespan = 0
        costs = np.ones(env.get_num_agents())

        while True:
            actions = shielded_model.get_actions(observations)
            observations, rewards, terminated, truncated, infos = env.step(actions)

            new_pos = np.array([obs["global_xy"] for obs in observations])
            at_goals = np.array(env.was_on_goal)
            makespan += 1
            costs[~at_goals] = makespan + 1

            if all(terminated) or all(truncated):
                break
            if makespan >= config.max_episode_steps:
                break

        success = all(terminated)
        partial_success = np.mean(env.was_on_goal)
        sum_of_costs = np.sum(costs)

        all_makespans.append(makespan)
        all_soc.append(sum_of_costs)
        all_success.append(success)
        all_partial_success.append(partial_success)

        env.close()

    model.in_simulation(False)

    return {
        'success_rate': np.mean(all_success),
        'mean_makespan': np.mean(all_makespans),
        'mean_soc': np.mean(all_soc),
        'mean_partial_success': np.mean(all_partial_success),
        'num_evaluated': len(seeds),
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate MAGAT+ on POGEMA')
    parser = add_eval_args(parser)
    parser = add_grid_config_args(parser)
    parser = add_training_args(parser)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Generate seeds
    rng = np.random.default_rng(42)
    seeds = rng.integers(10**10, size=args.num_samples)

    # Create grid config generator
    grid_config_gen = grid_config_generator_factory(args, testing=True)

    # Run evaluation
    results = evaluate_magat(
        args.checkpoint_path,
        grid_config_gen,
        seeds,
        args,
        device
    )

    print(f"Results: {json.dumps(results, indent=2)}")

    if args.output_file:
        with open(args.output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output_file}")

    return results


if __name__ == '__main__':
    main()
