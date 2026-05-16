#!/usr/bin/env python3
"""Run a compact LaGAT-vs-LaCAM3 reproduction experiment.

This script lives in method/ because it imports the paper implementation and
executes the paper algorithm: LaCAM search guided by the finetuned MAGAT+
TorchScript model, with deadlock detection enabled by default.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
import sys
from pathlib import Path

import numpy as np
from pogema import pogema_v0


ROOT = Path("/home/user")
LAGAT_REPO = ROOT / "method" / "lagat_repo"
sys.path.insert(0, str(LAGAT_REPO))
sys.path.insert(0, str(ROOT / "method" / "pogema_repo"))

from grid_config_generator import grid_config_generator_factory  # noqa: E402
from magat_plus.run_expert import get_expert_algorithm_and_config  # noqa: E402


def build_args(method_name: str, parsed: argparse.Namespace) -> argparse.Namespace:
    args = argparse.Namespace()
    args.expert_algorithm = method_name
    args.lagat_model_path = parsed.model_path
    args.lagat_time_limit = parsed.time_limit
    args.lagat_sampling = "det"
    args.lagat_tau = 0.75
    args.lagat_no_dd = parsed.no_deadlock_detection
    args.lagat_astar = False
    args.lagat_lns_refiners = parsed.lns_refiners
    args.lagat_use_comm_radius = False

    args.test_map_type = "mixed"
    args.test_map_types = "warehouse=1.0"
    args.test_num_agents = str(parsed.num_agents)
    args.test_max_episode_steps = parsed.max_episode_steps
    args.test_obs_radius = 5
    args.test_collision_system = "soft"
    args.test_on_target = "nothing"
    args.test_min_dist = parsed.min_dist
    args.test_max_dist = None
    args.test_map_w_min = 21
    args.test_map_w_max = 21
    args.test_obstacle_density_min = 0.3
    args.test_obstacle_density_max = 0.3
    args.test_go_straight_min = 0.85
    args.test_go_straight_max = 0.85
    args.test_wall_width_min = 8
    args.test_wall_width_max = 8
    args.test_wall_height_min = 2
    args.test_wall_height_max = 2
    args.test_side_pad = 3
    args.test_horizontal_gap = 1
    args.test_vertical_gap = 1
    args.test_vertical_gap_min = 1
    args.test_vertical_gap_max = 1
    args.test_num_wall_rows_min = 5
    args.test_num_wall_rows_max = 5
    args.test_num_wall_cols_min = 2
    args.test_num_wall_cols_max = 2
    args.test_wfi_instance = False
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
    args.test_room_only_centre_obstacles = False
    args.test_regulate_obstacle_density_max = True
    args.test_map_dir = None
    args.test_num_maps = 1
    args.test_ensure_grid_config_is_generatable = True
    return args


def shortest_path_lower_bound(env) -> float:
    obstacles = env.grid.get_obstacles(ignore_borders=False)
    starts = env.grid.get_agents_xy(ignore_borders=False)
    goals = env.grid.get_targets_xy(ignore_borders=False)

    total = 0.0
    for start, goal in zip(starts, goals):
        dist = obstacle_aware_distance(obstacles, tuple(start), tuple(goal))
        if dist is None:
            raise RuntimeError(f"No obstacle-aware path from {start} to {goal}")
        total += dist
    return total


def obstacle_aware_distance(
    obstacles: np.ndarray, start: tuple[int, int], goal: tuple[int, int]
) -> int | None:
    """Shortest 4-connected path length on the same grid used by POGEMA."""
    if start == goal:
        return 0

    height, width = obstacles.shape
    distances = np.full((height, width), -1, dtype=np.int32)
    queue: deque[tuple[int, int]] = deque([goal])
    distances[goal] = 0

    while queue:
        x, y = queue.popleft()
        next_distance = int(distances[x, y]) + 1
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < height and 0 <= ny < width):
                continue
            if obstacles[nx, ny] != 0 or distances[nx, ny] >= 0:
                continue
            if (nx, ny) == start:
                return next_distance
            distances[nx, ny] = next_distance
            queue.append((nx, ny))
    return None


def run_single(method_name: str, grid_config, parsed: argparse.Namespace) -> dict:
    args = build_args(method_name, parsed)
    expert_cls, expert_config = get_expert_algorithm_and_config(args)
    env = pogema_v0(grid_config=grid_config)
    observations, _ = env.reset()
    lower_bound = shortest_path_lower_bound(env)

    expert = expert_cls(expert_config)
    expert.reset_states(env)
    costs = np.ones(env.get_num_agents())
    makespan = 0
    terminated = [False] * env.get_num_agents()

    while True:
        actions = expert.act(observations)
        observations, _, terminated, truncated, _ = env.step(actions)
        makespan += 1
        at_goals = np.asarray(env.was_on_goal)
        costs[~at_goals] = makespan + 1
        if all(terminated) or all(truncated):
            break
        if makespan >= parsed.max_episode_steps:
            break

    result = {
        "success": bool(all(terminated)),
        "makespan": int(makespan),
        "sum_of_costs": float(np.sum(costs)),
        "soc_lower_bound": lower_bound,
        "soc_normalized": float(np.sum(costs) / max(lower_bound, 1.0)),
        "partial_success_rate": float(np.mean(env.was_on_goal)),
    }
    env.close()
    return result


def aggregate(rows: list[dict]) -> dict:
    solved = [row for row in rows if row["success"]]
    soc_rows = solved if solved else rows
    return {
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "mean_makespan": float(np.mean([row["makespan"] for row in rows])),
        "mean_soc": float(np.mean([row["sum_of_costs"] for row in soc_rows])),
        "soc_normalized": float(np.mean([row["soc_normalized"] for row in soc_rows])),
        "mean_partial_success_rate": float(
            np.mean([row["partial_success_rate"] for row in rows])
        ),
        "num_evaluated": len(rows),
        "num_solved": int(sum(row["success"] for row in rows)),
        "soc_averaged_on": "solved" if solved else "all",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/home/user/scoring/raw_lagat_results.json")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--num-agents", type=int, default=80)
    parser.add_argument("--dataset-seed", type=int, default=42)
    parser.add_argument("--time-limit", type=float, default=10.0)
    parser.add_argument("--max-episode-steps", type=int, default=768)
    parser.add_argument("--min-dist", type=int, default=10)
    parser.add_argument("--lns-refiners", type=int, default=None)
    parser.add_argument(
        "--model-path",
        default=str(
            ROOT
            / "data"
            / "downloads"
            / "lagat_checkpoints"
            / "compiled"
            / "magat_plus_dense_warehouse_finetuned_epoch_51.pt"
        ),
    )
    parser.add_argument("--no-deadlock-detection", action="store_true")
    parsed = parser.parse_args()

    os.environ.setdefault("WANDB_MODE", "disabled")
    grid_args = build_args("LaGAT-Det-Init", parsed)
    grid_config_gen = grid_config_generator_factory(grid_args, testing=True)
    rng = np.random.default_rng(parsed.dataset_seed)
    seeds = rng.integers(10**10, size=parsed.num_samples)

    methods = {
        "LaGAT-Init": "LaGAT-Det-Init",
        "LaCAM3-Init": "LaCAM3-Init-30",
    }
    raw = {
        "config": {
            "num_samples": parsed.num_samples,
            "num_agents": parsed.num_agents,
            "time_limit": parsed.time_limit,
            "max_episode_steps": parsed.max_episode_steps,
            "dataset_seed": parsed.dataset_seed,
            "map": "dense_warehouse",
            "deadlock_detection": not parsed.no_deadlock_detection,
        },
        "methods": {},
    }

    for score_name, expert_name in methods.items():
        rows = []
        print(f"Running {score_name} ({expert_name})")
        for idx, seed in enumerate(seeds, start=1):
            grid_config = grid_config_gen(int(seed))
            row = run_single(expert_name, grid_config, parsed)
            row["seed"] = int(seed)
            rows.append(row)
            print(
                f"  {idx}/{len(seeds)} success={row['success']} "
                f"soc_norm={row['soc_normalized']:.3f}"
            )
        raw["methods"][score_name] = {
            "instances": rows,
            "summary": aggregate(rows),
        }
        output = Path(parsed.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(raw, indent=2))

    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
