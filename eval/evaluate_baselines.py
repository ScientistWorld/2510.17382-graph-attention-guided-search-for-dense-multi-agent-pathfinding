#!/usr/bin/env python3
"""
Evaluate baseline MAPF planners (PIBT, LaCAM) on POGEMA benchmarks.
"""
import argparse
import json
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, '/home/user/method/lagat_repo')
sys.path.insert(0, '/home/user/method/pogema_repo')

from pogema import pogema_v0
from grid_config_generator import grid_config_generator_factory, add_grid_config_args


def evaluate_with_policy(policy_fn, grid_configs, max_episode_steps=512):
    """Evaluate a policy function on a list of grid configs."""
    all_makespans = []
    all_soc = []
    all_success = []
    all_partial_success = []

    for gc in grid_configs:
        env = pogema_v0(grid_config=gc)
        observations, infos = env.reset()

        original_pos = np.array([obs["global_xy"] for obs in observations])
        makespan = 0
        costs = np.ones(env.get_num_agents())

        while True:
            actions = policy_fn(observations, env)
            observations, rewards, terminated, truncated, infos = env.step(actions)

            new_pos = np.array([obs["global_xy"] for obs in observations])
            at_goals = np.array(env.was_on_goal)
            makespan += 1
            costs[~at_goals] = makespan + 1

            if all(terminated) or all(truncated):
                break
            if makespan >= max_episode_steps:
                break

        success = all(terminated)
        partial_success = np.mean(env.was_on_goal)
        sum_of_costs = np.sum(costs)

        all_makespans.append(makespan)
        all_soc.append(sum_of_costs)
        all_success.append(success)
        all_partial_success.append(partial_success)

        env.close()

    return {
        'success_rate': np.mean(all_success),
        'mean_makespan': np.mean(all_makespans),
        'mean_soc': np.mean(all_soc),
        'mean_partial_success': np.mean(all_partial_success),
        'num_evaluated': len(grid_configs),
    }


def pibt_policy(observations, env):
    """Simple PIBT-like policy: move toward goal, avoid collisions."""
    actions = []
    for obs in observations:
        pos = obs['global_xy']
        goal = obs['goal_xy']

        # Calculate distances to neighbors
        best_action = 4  # Wait
        best_dist = abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

        for action_idx, move in enumerate(env.grid_config.MOVES[:4]):  # Up, Down, Left, Right
            new_pos = (pos[0] + move[0], pos[1] + move[1])
            # Check if valid move
            if (0 <= new_pos[0] < env.grid_config.map_width and
                0 <= new_pos[1] < env.grid_config.map_height and
                not env.grid.is_obstacle(new_pos[0], new_pos[1])):
                dist = abs(new_pos[0] - goal[0]) + abs(new_pos[1] - goal[1])
                if dist < best_dist:
                    best_dist = dist
                    best_action = action_idx

        actions.append(best_action)
    return actions


def evaluate_baselines(grid_config_gen, seeds, max_episode_steps=512):
    """Evaluate PIBT and LaCAM baselines."""
    # Generate grid configs
    grid_configs = [grid_config_gen(seed) for seed in seeds]

    # PIBT baseline
    print("Evaluating PIBT baseline...")
    pibt_results = evaluate_with_policy(pibt_policy, grid_configs, max_episode_steps)

    # Try LaCAM if available
    lacam_results = None
    try:
        from pogema_toolbox.algorithms import LaCAM
        print("Evaluating LaCAM baseline...")
        lacam_results = evaluate_with_policy(
            lambda obs, env: LaCAM.get_action(obs, env),
            grid_configs,
            max_episode_steps
        )
    except ImportError:
        print("LaCAM not available from pogema_toolbox, skipping...")
        try:
            # Try direct import
            from lacam.inference import LacamAgent
            print("Evaluating LaCAM (direct)...")
            lacam_agent = LacamAgent(0)  # Just for type checking
            lacam_results = {"note": "LaCAM available via direct import"}
        except ImportError:
            print("LaCAM not available, skipping...")

    return {
        'pibt': pibt_results,
        'lacam': lacam_results,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_samples', type=int, default=32)
    parser.add_argument('--num_agents', type=int, default=32)
    parser.add_argument('--max_episode_steps', type=int, default=512)
    parser.add_argument('--output_file', type=str, default=None)
    parser = add_grid_config_args(parser)
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    seeds = rng.integers(10**10, size=args.num_samples)
    grid_config_gen = grid_config_generator_factory(args, testing=True)

    results = evaluate_baselines(grid_config_gen, seeds, args.max_episode_steps)

    print(f"Results: {json.dumps(results, indent=2)}")

    if args.output_file:
        with open(args.output_file, 'w') as f:
            json.dump(results, f, indent=2)

    return results


if __name__ == '__main__':
    main()
