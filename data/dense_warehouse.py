#!/usr/bin/env python3
"""Dense-warehouse MAPF instances (public generator, pure Python).

This reproduces the instance distribution of the paper's "Dense Warehouse"
setting (LaGAT repository, `grid_config_generator.py` with
`--map_types warehouse=1.0 --wall_width 8 --vertical_gap 1 --num_wall_rows 5
--num_wall_cols 2 --side_pad 3 --min_dist 10`):

* one fixed 23x23 grid whose usable part is the 16x23 warehouse (5 rows x 2
  columns of 8x2 shelves, 1-cell aisles, 3-cell side pads); the 7 unused rows
  below it are blocked, exactly as the upstream generator writes the map;
* start/goal pairs drawn uniformly from all free-cell pairs whose Manhattan
  distance is at least `min_dist`, greedily keeping pairs whose start is not yet
  a start and whose goal is not yet a goal (a start may coincide with another
  agent's goal, as upstream).

The only difference from upstream is the random-number generator used to
permute the pair list (Python's `random.Random` instead of numpy), so the same
seed does not give the same instance as upstream; the distribution is the same.

Use it to create extra instances (e.g. for training a policy); the gym's
scored train/test instances are fixed files under eval/.

    python3 data/dense_warehouse.py --num-instances 100 --seed 1 --out my_instances.json
    python3 data/dense_warehouse.py --from-json my_instances.json --export-dir my_files/
"""

from __future__ import annotations

import argparse
import json
import random
from collections import deque
from pathlib import Path

NUM_AGENTS = 80
MIN_DIST = 10

# Upstream dense-warehouse parameters.
WAREHOUSE = dict(
    num_wall_rows=5,
    num_wall_cols=2,
    wall_width=8,
    wall_height=2,
    side_pad=3,
    horizontal_gap=1,
    vertical_gap=1,
)


def warehouse_grid() -> list[list[int]]:
    """Return the dense-warehouse grid as rows of 0 (free) / 1 (obstacle)."""
    p = WAREHOUSE
    height = p["vertical_gap"] * (p["num_wall_rows"] + 1) + p["wall_height"] * p["num_wall_rows"]
    width = (
        p["side_pad"] * 2
        + p["wall_width"] * p["num_wall_cols"]
        + p["horizontal_gap"] * (p["num_wall_cols"] - 1)
    )
    size = max(width, height)  # upstream makes the grid square ...
    grid = [[0] * size for _ in range(size)]
    for row in range(p["num_wall_rows"]):
        r0 = p["vertical_gap"] * (row + 1) + p["wall_height"] * row
        for col in range(p["num_wall_cols"]):
            c0 = p["side_pad"] + col * (p["wall_width"] + p["horizontal_gap"])
            for r in range(r0, r0 + p["wall_height"]):
                for c in range(c0, c0 + p["wall_width"]):
                    grid[r][c] = 1
    for r in range(size):  # ... and blocks everything outside the warehouse
        for c in range(size):
            if r >= height or c >= width:
                grid[r][c] = 1
    return grid


def grid_rows(grid: list[list[int]]) -> list[str]:
    return ["".join("@" if v else "." for v in row) for row in grid]


def _components(grid: list[list[int]]) -> dict[tuple[int, int], int]:
    h, w = len(grid), len(grid[0])
    comp: dict[tuple[int, int], int] = {}
    cid = 0
    for r in range(h):
        for c in range(w):
            if grid[r][c] or (r, c) in comp:
                continue
            comp[(r, c)] = cid
            q = deque([(r, c)])
            while q:
                y, x = q.popleft()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and not grid[ny][nx] and (ny, nx) not in comp:
                        comp[(ny, nx)] = cid
                        q.append((ny, nx))
            cid += 1
    return comp


def sample_instance(grid: list[list[int]], num_agents: int, min_dist: int, seed: int) -> dict:
    """Sample starts/goals ([row, col]) with the upstream min-distance rule."""
    comp = _components(grid)
    free = sorted(comp)
    pairs = [
        (s, g)
        for s in free
        for g in free
        if abs(s[0] - g[0]) + abs(s[1] - g[1]) >= min_dist and comp[s] == comp[g]
    ]
    rng = random.Random(seed)
    for _ in range(5):
        rng.shuffle(pairs)
        starts, goals, used_s, used_g = [], [], set(), set()
        for s, g in pairs:
            if s in used_s or g in used_g:
                continue
            used_s.add(s)
            used_g.add(g)
            starts.append(list(s))
            goals.append(list(g))
            if len(starts) == num_agents:
                return {"seed": seed, "starts": starts, "goals": goals}
    raise RuntimeError(f"could not place {num_agents} agents (seed {seed})")


def make_instance_set(seeds: list[int], prefix: str, num_agents: int = NUM_AGENTS,
                      min_dist: int = MIN_DIST) -> dict:
    grid = warehouse_grid()
    instances = []
    for k, seed in enumerate(seeds):
        inst = sample_instance(grid, num_agents, min_dist, seed)
        inst["id"] = f"{prefix}_{k:03d}"
        instances.append(inst)
    return {
        "map": {"height": len(grid), "width": len(grid[0]), "rows": grid_rows(grid)},
        "num_agents": num_agents,
        "min_dist": min_dist,
        "coordinates": "starts/goals are [row, col]; map/scen files use x=col, y=row",
        "instances": instances,
    }


def write_map_file(path: Path, rows: list[str]) -> None:
    path.write_text(
        f"type octile\nheight {len(rows)}\nwidth {len(rows[0])}\nmap\n" + "\n".join(rows) + "\n"
    )


def write_scen_file(path: Path, map_name: str, width: int, height: int,
                    starts: list[list[int]], goals: list[list[int]]) -> None:
    lines = ["version 1"]
    for i, (s, g) in enumerate(zip(starts, goals)):
        dist = abs(s[0] - g[0]) + abs(s[1] - g[1])
        # MovingAI order: x (column) then y (row)
        lines.append(f"{i}\t{map_name}\t{width}\t{height}\t{s[1]}\t{s[0]}\t{g[1]}\t{g[0]}\t{dist}")
    path.write_text("\n".join(lines) + "\n")


def export_files(instance_set: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = instance_set["map"]["rows"]
    write_map_file(out_dir / "dense_warehouse.map", rows)
    for inst in instance_set["instances"]:
        write_scen_file(out_dir / f"{inst['id']}.scen", "dense_warehouse.map",
                        len(rows[0]), len(rows), inst["starts"], inst["goals"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-instances", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="master seed for per-instance seeds")
    ap.add_argument("--num-agents", type=int, default=NUM_AGENTS)
    ap.add_argument("--min-dist", type=int, default=MIN_DIST)
    ap.add_argument("--prefix", default="inst")
    ap.add_argument("--out", type=Path, help="write the instance set as JSON")
    ap.add_argument("--from-json", type=Path, help="read an existing instance set instead")
    ap.add_argument("--export-dir", type=Path, help="also write .map/.scen files here")
    args = ap.parse_args()

    if args.from_json:
        inst_set = json.loads(args.from_json.read_text())
    else:
        master = random.Random(args.seed)
        seeds = [master.randrange(10**9) for _ in range(args.num_instances)]
        inst_set = make_instance_set(seeds, args.prefix, args.num_agents, args.min_dist)
    if args.out:
        args.out.write_text(json.dumps(inst_set, separators=(",", ":")) + "\n")
    if args.export_dir:
        export_files(inst_set, args.export_dir)
    if not args.out and not args.export_dir:
        print(json.dumps(inst_set)[:2000])


if __name__ == "__main__":
    main()
