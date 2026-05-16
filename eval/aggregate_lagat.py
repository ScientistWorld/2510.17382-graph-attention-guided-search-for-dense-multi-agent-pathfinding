#!/usr/bin/env python3
"""Aggregate method-produced MAPF artifacts into scoring/scores.json."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot average an empty metric list.")
    return float(statistics.fmean(values))


def require_numeric(payload: dict, key: str) -> float:
    value = payload.get(key)
    if not isinstance(value, (int, float)):
        raise ValueError(f"Missing numeric field {key!r}: {payload}")
    return float(value)


def aggregate_from_instances(instances: list[dict]) -> dict[str, float]:
    if not instances:
        raise ValueError("Cannot score a method with no instances.")
    successes = [instance for instance in instances if bool(instance.get("success"))]
    soc_pool = successes if successes else instances
    return {
        "success_rate": float(
            sum(1 for instance in instances if instance.get("success")) / len(instances)
        ),
        "soc_normalized": mean(
            [require_numeric(instance, "soc_normalized") for instance in soc_pool]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", default="/home/user/scoring/raw_lagat_results.json"
    )
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    args = parser.parse_args()

    raw_path = Path(args.input)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing method artifact {raw_path}. Run scripts/method.sh first."
        )
    raw = json.loads(raw_path.read_text())

    results = {}
    for method_name, payload in raw["methods"].items():
        instances = payload.get("instances")
        if not isinstance(instances, list):
            raise ValueError(f"Method {method_name!r} is missing an instances list.")
        results[method_name] = aggregate_from_instances(instances)

    scores = {
        "experiments": {
            "lagat_initial_vs_lacam3_initial_dense_warehouse": {
                "description": (
                    "Compact dense-warehouse MAPF initial-solution comparison: "
                    "evaluate path quality and solve reliability for each method "
                    "in the raw artifact."
                ),
                "results": results,
            }
        }
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
