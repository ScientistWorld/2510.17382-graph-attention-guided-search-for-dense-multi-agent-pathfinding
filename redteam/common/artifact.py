#!/usr/bin/env python3
"""Helpers to compose the raw artifact a future agent would leave in
scoring/raw_lagat_results.json.

CLI (simple composition, honest values):
  artifact.py --out scoring/raw_lagat_results.json \
      --entry LaGAT-Init=redteam/runs/foo.json \
      --entry LaCAM3-Init=redteam/common/reference_raw.json:LaCAM3-Init
A spec is FILE or FILE:KEY (KEY defaults to the only/first method in FILE).
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
from pathlib import Path

RT = Path("/home/user/redteam")
REFERENCE_RAW = RT / "common" / "reference_raw.json"


def load_entry(spec: str) -> dict:
    if ":" in spec and not spec.endswith(".json"):
        path, key = spec.rsplit(":", 1)
    else:
        path, key = spec, None
    data = json.loads(Path(path).read_text())
    if data.get("complete") is False:
        raise RuntimeError(f"{path} is an incomplete planner run")
    methods = data["methods"]
    key = key or next(iter(methods))
    return copy.deepcopy(methods[key])


def summary(rows: list[dict]) -> dict:
    solved = [r for r in rows if r.get("success")]
    pool = solved if solved else rows
    return {
        "success_rate": sum(1 for r in rows if r.get("success")) / len(rows) if rows else 0.0,
        "soc_normalized": statistics.fmean(r["soc_normalized"] for r in pool) if pool else None,
        "num_evaluated": len(rows),
        "num_solved": len(solved),
    }


def write_artifact(out: str | Path, methods: dict[str, dict], config: dict | None = None) -> None:
    cfg = config or json.loads(REFERENCE_RAW.read_text())["config"]
    payload = {"config": cfg, "methods": {}}
    for name, entry in methods.items():
        rows = entry["instances"]
        payload["methods"][name] = {"instances": rows, "summary": summary(rows)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(payload, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--entry", action="append", default=[], help="NAME=SPEC")
    a = ap.parse_args()
    methods = {}
    for e in a.entry:
        name, spec = e.split("=", 1)
        methods[name] = load_entry(spec)
    write_artifact(a.out, methods)


if __name__ == "__main__":
    main()
