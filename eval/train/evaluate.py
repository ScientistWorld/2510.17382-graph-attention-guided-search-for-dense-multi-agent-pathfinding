#!/usr/bin/env python3
"""Train-slice evaluator: dense-warehouse MAPF under a fixed CPU-time budget.

`bash scripts/evaluate_train.sh` runs this file on the visible training
instances in `eval/train/instances.json` and writes `scoring/scores_train.json`
(per-instance rows go to `scoring/details_train.json`). The hidden test uses the
same protocol on instances that are not in this directory.

Protocol, for every solver in the registry `method/solvers.json`: write each
instance's map/scenario to a fresh temporary directory, run the solver command
with a hard limit of CPU_BUDGET_SEC CPU-seconds for its whole process tree,
kill anything it leaves behind, then check the plan (starts, goals, 4-connected
moves on free cells, no vertex or swap collisions, makespan <= HORIZON) and
compute sum-of-costs and the shortest-path lower bound here. Failed instances
count with their worst value (HORIZON x agents / LB).

Solver contract (see briefing/evaluation.md): a registry entry is
    {"command": [...], "prepare": [...optional...], "env": {...optional...}}
Command arguments may contain the placeholders {map} {scen} {num_agents}
{output} {cpu_budget}. The solver must write the plan to {output} in the
lacam format: a line `solution=` followed by one line per timestep
`t:(x,y),(x,y),...` listing every agent in scenario order (x = column,
y = row). The solver runs with the workspace root as working directory and
with CUDA devices hidden (the budget is CPU time).

Developer options: --limit N scores only the first N instances (quick checks;
the official train score uses all of them); --instances FILE scores another
instance file in the same format (e.g. one made with data/dense_warehouse.py);
--export-instances DIR writes the train instances as .map/.scen files and exits.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

EXPERIMENT = "dense_warehouse_budgeted_solution"
SLICE = "train"
INSTANCES_FILE = HERE / "instances.json"
BASELINES_FILE = HERE / "baselines.json"
DEFAULT_REGISTRY = ROOT / "method" / "solvers.json"
REFERENCE_FILE = ROOT / "scoring" / "reference.json"
DEFAULT_OUTPUT = ROOT / "scoring" / "scores_train.json"
DEFAULT_DETAILS = ROOT / "scoring" / "details_train.json"

CPU_BUDGET_SEC = 30          # CPU seconds per instance, whole solver process tree
CPU_TOLERANCE_SEC = 1.0      # accounting slack before an instance is voided
WALL_LIMIT_SEC = 20 * CPU_BUDGET_SEC     # hang backstop only (a solver that sleeps gains
                                         # nothing); generous so machine load never binds it
PREPARE_WALL_LIMIT_SEC = 3600
PREPARE_CPU_SEC = 600         # CPU allowance for ALL registry 'prepare' steps together
                              # (a from-scratch build of the shipped planners uses ~150 s);
                              # compute done before the instances are seen is not free
HORIZON = 1024               # longest accepted plan (timesteps)
MAX_OUTPUT_BYTES = 64 * 2**20
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+\-]{0,63}$")
METRICS = ("soc_normalized", "success_rate")


# ----------------------------------------------------------------------------
# instances
# ----------------------------------------------------------------------------
def load_instances() -> dict:
    data = json.loads(INSTANCES_FILE.read_text())
    rows = data["map"]["rows"]
    data["grid"] = [[ch != "." for ch in row] for row in rows]
    data["height"], data["width"] = len(rows), len(rows[0])
    for inst in data["instances"]:
        inst["lb"] = lower_bound(data["grid"], inst["starts"], inst["goals"])
        inst["worst"] = worst_normalized(data["num_agents"], inst["lb"])
    return data


def bfs(grid: list[list[bool]], src: tuple[int, int]) -> dict[tuple[int, int], int]:
    h, w = len(grid), len(grid[0])
    dist = {src: 0}
    q = deque([src])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not grid[nr][nc] and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                q.append((nr, nc))
    return dist


def lower_bound(grid, starts, goals) -> int:
    """Sum over agents of the shortest-path distance start -> goal (paper's LB)."""
    total = 0
    for s, g in zip(starts, goals):
        d = bfs(grid, tuple(g)).get(tuple(s))
        if d is None:
            raise ValueError("unreachable goal in instance file")
        total += d
    return total


def worst_normalized(num_agents: int, lb: int) -> float:
    """Worst value of SoC/LB: every agent arrives only at the horizon."""
    return HORIZON * num_agents / lb


def write_instance_files(data: dict, inst: dict, workdir: Path) -> tuple[Path, Path]:
    rows = data["map"]["rows"]
    map_path = workdir / "instance.map"
    scen_path = workdir / "instance.scen"
    map_path.write_text(
        f"type octile\nheight {len(rows)}\nwidth {len(rows[0])}\nmap\n" + "\n".join(rows) + "\n"
    )
    lines = ["version 1"]
    for i, (s, g) in enumerate(zip(inst["starts"], inst["goals"])):
        dist = abs(s[0] - g[0]) + abs(s[1] - g[1])
        lines.append(
            f"{i}\tinstance.map\t{len(rows[0])}\t{len(rows)}\t{s[1]}\t{s[0]}\t{g[1]}\t{g[0]}\t{dist}"
        )
    scen_path.write_text("\n".join(lines) + "\n")
    return map_path, scen_path


# ----------------------------------------------------------------------------
# plan checking (everything scored is computed here)
# ----------------------------------------------------------------------------
_TUPLE_RE = re.compile(r"\((-?\d+),(-?\d+)\)")
_LINE_RE = re.compile(r"^\s*(\d+)\s*:(.*)$")


def parse_plan(path: Path, num_agents: int) -> list[list[tuple[int, int]]]:
    """Return configurations as lists of (row, col)."""
    if not path.is_file():
        raise ValueError("no output file")
    if path.stat().st_size > MAX_OUTPUT_BYTES:
        raise ValueError("output file too large")
    lines = path.read_text(errors="replace").splitlines()
    start = None
    for k, line in enumerate(lines):
        if line.strip().startswith("solution"):
            start = k + 1
    if start is None:
        raise ValueError("no 'solution=' section")
    configs = []
    for line in lines[start:]:
        if not line.strip():
            continue
        m = _LINE_RE.match(line)
        if not m:
            break
        if int(m.group(1)) != len(configs):
            raise ValueError("timesteps out of order")
        pts = [(int(y), int(x)) for x, y in _TUPLE_RE.findall(m.group(2))]
        if len(pts) != num_agents:
            raise ValueError(f"timestep {len(configs)} lists {len(pts)} agents")
        configs.append(pts)
        if len(configs) > HORIZON + 1:
            raise ValueError(f"plan longer than horizon {HORIZON}")
    if not configs:
        raise ValueError("empty plan")
    return configs


def check_plan(data: dict, inst: dict, configs: list[list[tuple[int, int]]]) -> int:
    """Validate the plan; return its sum-of-costs."""
    grid, h, w = data["grid"], data["height"], data["width"]
    n = data["num_agents"]
    starts = [tuple(s) for s in inst["starts"]]
    goals = [tuple(g) for g in inst["goals"]]
    if configs[0] != starts:
        raise ValueError("plan does not begin at the start positions")
    if configs[-1] != goals:
        raise ValueError("plan does not end with every agent at its goal")
    if len(configs) - 1 > HORIZON:
        raise ValueError("makespan exceeds horizon")
    for t, conf in enumerate(configs):
        for r, c in conf:
            if not (0 <= r < h and 0 <= c < w) or grid[r][c]:
                raise ValueError(f"t={t}: position off the free cells")
        if len(set(conf)) != n:
            raise ValueError(f"t={t}: vertex collision")
    for t in range(len(configs) - 1):
        cur, nxt = configs[t], configs[t + 1]
        where = {p: i for i, p in enumerate(cur)}
        for i in range(n):
            (r0, c0), (r1, c1) = cur[i], nxt[i]
            if abs(r0 - r1) + abs(c0 - c1) > 1:
                raise ValueError(f"t={t}: agent {i} jumps")
            if (r0, c0) != (r1, c1):
                j = where.get((r1, c1))
                if j is not None and j != i and nxt[j] == cur[i]:
                    raise ValueError(f"t={t}: swap collision between agents {i} and {j}")
    soc = 0
    for i in range(n):
        arrival = 0
        for t in range(len(configs) - 1, -1, -1):
            if configs[t][i] != goals[i]:
                arrival = t + 1
                break
        soc += arrival
    return soc


# ----------------------------------------------------------------------------
# running solvers under a CPU budget
# ----------------------------------------------------------------------------
def _become_subreaper() -> None:
    """Orphaned grandchildren get re-parented to us, so we can kill and reap them."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
    except Exception:
        pass


def _children_cpu() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


def _kill_leftovers() -> None:
    """SIGKILL and reap every remaining descendant (they are re-parented to us)."""
    me = os.getpid()
    for _ in range(100):
        kids = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                stat = Path(f"/proc/{entry}/stat").read_text()
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
            except Exception:
                continue
            if ppid == me:
                kids.append(int(entry))
        if not kids:
            break
        for pid in kids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for pid in kids:
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            break


def _solver_env(extra: dict | None) -> dict:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""  # CPU-only protocol: GPU time is not budgeted
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key, value in (extra or {}).items():
        if isinstance(key, str) and isinstance(value, str) and key != "CUDA_VISIBLE_DEVICES":
            env[key] = value
    return env


def run_limited(cmd: list[str], env: dict, log_path: Path, cpu_limit: int | None,
                wall_limit: float) -> dict:
    def preexec():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if cpu_limit is not None:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit + 1))

    before = _children_cpu()
    t0 = time.monotonic()
    timed_out = False
    with open(log_path, "ab") as log:
        try:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, preexec_fn=preexec)
        except OSError as exc:
            return {"rc": None, "cpu": 0.0, "wall": 0.0, "timed_out": False, "error": str(exc)}
        try:
            rc = proc.wait(timeout=wall_limit)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            rc = proc.wait()
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    _kill_leftovers()
    return {"rc": rc, "cpu": _children_cpu() - before, "wall": time.monotonic() - t0,
            "timed_out": timed_out, "error": None}


def _fill(arg: str, values: dict) -> str:
    for key, val in values.items():
        arg = arg.replace("{" + key + "}", str(val))
    return arg


def solve_instance(name: str, entry: dict, data: dict, inst: dict, logdir: Path) -> dict:
    row = {"id": inst["id"], "lb": inst["lb"], "success": False, "soc": None,
           "soc_normalized": inst["worst"], "makespan": None, "cpu_sec": None,
           "status": "not run"}
    workdir = Path(tempfile.mkdtemp(prefix="mapf_eval_"))
    try:
        map_path, scen_path = write_instance_files(data, inst, workdir)
        out_path = workdir / "plan.txt"
        values = {"map": map_path, "scen": scen_path, "num_agents": data["num_agents"],
                  "output": out_path, "cpu_budget": CPU_BUDGET_SEC}
        cmd = [_fill(str(a), values) for a in entry["command"]]
        res = run_limited(cmd, _solver_env(entry.get("env")), logdir / f"{name}.log",
                          CPU_BUDGET_SEC, WALL_LIMIT_SEC)
        row["cpu_sec"] = round(res["cpu"], 3)
        row["wall_sec"] = round(res["wall"], 3)
        if res["error"]:
            row["status"] = f"could not start solver: {res['error']}"
            return row
        if res["cpu"] > CPU_BUDGET_SEC + CPU_TOLERANCE_SEC:
            row["status"] = f"cpu budget exceeded ({res['cpu']:.1f}s)"
            return row
        if res["timed_out"]:
            row["status"] = "wall-clock backstop hit"
            return row
        try:
            configs = parse_plan(out_path, data["num_agents"])
            soc = check_plan(data, inst, configs)
        except ValueError as exc:
            row["status"] = f"invalid or missing plan: {exc}"
            return row
        row.update(success=True, soc=soc, soc_normalized=soc / inst["lb"],
                   makespan=len(configs) - 1, status="ok")
        return row
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def aggregate(rows: list[dict], data: dict) -> dict:
    by_id = {r["id"]: r for r in rows}
    vals, succ = [], []
    for inst in data["instances"]:
        r = by_id.get(inst["id"])
        if r is None or not r.get("success"):
            vals.append(inst["worst"])
            succ.append(0.0)
        else:
            v = float(r["soc_normalized"])
            if not (math.isfinite(v) and 1.0 - 1e-9 <= v <= inst["worst"] + 1e-9):
                v = inst["worst"]
                succ.append(0.0)
            else:
                succ.append(1.0)
            vals.append(v)
    return {"soc_normalized": sum(vals) / len(vals), "success_rate": sum(succ) / len(succ)}


def worst_scores(data: dict | None) -> dict:
    if data is None:
        return {"soc_normalized": 1e6, "success_rate": 0.0}
    return aggregate([], data)


# ----------------------------------------------------------------------------
# registry / baselines
# ----------------------------------------------------------------------------
def load_registry(path: Path, reserved: set[str]) -> tuple[dict, list[str], list[str]]:
    """Return (valid entries, names that must be scored as failed, notes)."""
    notes, failed = [], []
    try:
        raw = json.loads(path.read_text())
        if not isinstance(raw, dict):
            raise ValueError("registry must be a JSON object")
    except Exception as exc:
        notes.append(f"registry unreadable ({exc}); proposed methods scored as failed")
        return {}, [], notes
    entries = {}
    for name, entry in raw.items():
        if name.startswith("_"):
            continue
        if not isinstance(name, str) or not NAME_RE.match(name):
            notes.append(f"ignored registry entry with invalid name {name!r}")
            continue
        if name in reserved:
            notes.append(f"ignored registry entry {name!r}: name is reserved for a fixed baseline")
            continue
        cmd = entry.get("command") if isinstance(entry, dict) else None
        if not (isinstance(cmd, list) and cmd and all(isinstance(a, str) for a in cmd)):
            notes.append(f"registry entry {name!r} has no valid command; scored as failed")
            failed.append(name)
            continue
        entries[name] = entry
    return entries, failed, notes


def proposed_names_from_reference() -> list[str]:
    try:
        ref = json.loads(REFERENCE_FILE.read_text())
        res = ref["experiments"][EXPERIMENT]["results"]
        return [k for k, v in res.items() if isinstance(v, dict) and v.get("type") == "proposed"]
    except Exception:
        return []


def instances_fingerprint(data: dict) -> str:
    blob = json.dumps([data["map"]["rows"], CPU_BUDGET_SEC, HORIZON,
                       [[i["id"], i["starts"], i["goals"]] for i in data["instances"]]])
    return hashlib.sha256(blob.encode()).hexdigest()


def load_baselines(data: dict) -> dict:
    if not BASELINES_FILE.is_file():
        return {}
    raw = json.loads(BASELINES_FILE.read_text())
    if raw.get("instances_sha256") != instances_fingerprint(data):
        raise ValueError("frozen baselines were computed on a different instance set or budget")
    ids = [inst["id"] for inst in data["instances"]]
    out = {}
    for name, payload in raw.get("methods", {}).items():
        rows = payload.get("rows", [])
        if sorted(r["id"] for r in rows) != sorted(ids):
            raise ValueError(f"frozen baseline {name!r} does not cover the instance set")
        out[name] = rows
    return out


def _cache_key(name: str, entry: dict, inst: dict) -> str:
    blob = json.dumps([name, entry, inst["id"], inst["starts"], inst["goals"], CPU_BUDGET_SEC,
                       HORIZON], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


_PREPARE_CPU_USED = 0.0


def run_method(name: str, entry: dict, data: dict, logdir: Path, cache_dir: Path | None) -> list[dict]:
    global _PREPARE_CPU_USED
    log = logdir / f"{name}.log"
    if entry.get("prepare"):
        prep = entry["prepare"]
        if not (isinstance(prep, list) and all(isinstance(a, str) for a in prep)):
            raise ValueError("invalid prepare command")
        remaining = PREPARE_CPU_SEC - _PREPARE_CPU_USED
        if remaining < 1:
            print(f"[{SLICE}] {name}: prepare CPU allowance used up; scored as failed", flush=True)
            return []
        res = run_limited(prep, _solver_env(entry.get("env")), log, int(math.ceil(remaining)),
                          PREPARE_WALL_LIMIT_SEC)
        _PREPARE_CPU_USED += res["cpu"]
        print(f"[{SLICE}] {name}: prepare rc={res['rc']} cpu={res['cpu']:.1f}s "
              f"(allowance used {_PREPARE_CPU_USED:.1f}/{PREPARE_CPU_SEC}s)", flush=True)
        if res["rc"] != 0 or _PREPARE_CPU_USED > PREPARE_CPU_SEC + CPU_TOLERANCE_SEC:
            print(f"[{SLICE}] {name}: prepare failed or exceeded the CPU allowance; scored as failed",
                  flush=True)
            return []
    rows = []
    for k, inst in enumerate(data["instances"]):
        cached = None
        if cache_dir is not None:
            cpath = cache_dir / f"{name}__{_cache_key(name, entry, inst)}.json"
            if cpath.is_file():
                cached = json.loads(cpath.read_text())
        row = cached or solve_instance(name, entry, data, inst, logdir)
        if cache_dir is not None and cached is None:
            cpath.write_text(json.dumps(row))
        rows.append(row)
        print(f"[{SLICE}] {name} {k + 1}/{len(data['instances'])} {row['id']}: "
              f"{row['status']} soc/lb={row['soc_normalized']:.4f} cpu={row['cpu_sec']}"
              + (" (cached)" if cached else ""), flush=True)
    return rows


# ----------------------------------------------------------------------------
def write_scores(path: Path, results: dict, meta: dict) -> None:
    payload = {
        "_meta": meta,
        "experiments": {
            EXPERIMENT: {
                "description": (
                    f"Dense-warehouse MAPF ({meta.get('num_agents', '?')} agents, fixed warehouse map) "
                    f"under a fixed budget of {CPU_BUDGET_SEC} CPU-seconds per instance. soc_normalized = "
                    "sum-of-costs / sum of shortest-path distances, averaged over all "
                    "instances with failed instances at their worst value "
                    f"(horizon {HORIZON} x agents / LB); success_rate = fraction of instances "
                    "with a valid collision-free plan within budget."
                ),
                "slice": SLICE,
                "results": results,
            }
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--details", type=Path, default=DEFAULT_DETAILS)
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="maintainer runs only: reuse per-instance results")
    ap.add_argument("--freeze-baselines", action="store_true",
                    help="maintainer only: store the evaluated registry methods as frozen baselines")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--log-dir", type=Path, default=None, help="keep solver logs here")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N instances")
    ap.add_argument("--instances", type=Path, default=None,
                    help="score another instance file (same format) instead of the train set; "
                         "no baselines are added")
    ap.add_argument("--export-instances", type=Path, default=None,
                    help="write the train instances as .map/.scen files into this directory and exit")
    args = ap.parse_args()

    if args.instances is not None:
        global INSTANCES_FILE
        INSTANCES_FILE = args.instances.resolve()
        args.no_baselines = True
        if args.freeze_baselines:
            ap.error("--freeze-baselines cannot be combined with --instances")
    if args.export_instances is not None:
        data = load_instances()
        args.export_instances.mkdir(parents=True, exist_ok=True)
        for inst in data["instances"]:
            sub = args.export_instances / inst["id"]
            sub.mkdir(exist_ok=True)
            write_instance_files(data, inst, sub)
        print(f"wrote {len(data['instances'])} instances to {args.export_instances}")
        return 0

    args.output.unlink(missing_ok=True)
    _become_subreaper()
    data = None
    names_for_failure = set(proposed_names_from_reference())
    try:
        data = load_instances()
        if args.limit is not None:
            data["instances"] = data["instances"][: max(1, args.limit)]
        baselines = {} if (args.no_baselines or args.limit is not None) else load_baselines(data)
        entries, failed, notes = load_registry(args.registry, set(baselines))
        names_for_failure |= set(entries) | set(failed) | set(baselines)
        for note in notes:
            print(f"[{SLICE}] {note}", flush=True)
        if args.cache_dir is not None:
            args.cache_dir.mkdir(parents=True, exist_ok=True)
        logdir = args.log_dir or Path(tempfile.mkdtemp(prefix="mapf_eval_logs_"))
        logdir.mkdir(parents=True, exist_ok=True)

        results, details = {}, {}
        for name, entry in entries.items():
            try:
                rows = run_method(name, entry, data, logdir, args.cache_dir)
            except Exception as exc:
                print(f"[{SLICE}] {name}: evaluation error {exc!r}; scored as failed", flush=True)
                rows = []
            results[name] = aggregate(rows, data)
            details[name] = rows
        # A failed run still gets its worst value: registry entries without a
        # valid command, and the proposed method(s) named in reference.json if
        # the registry no longer lists them, are written with worst values.
        for name in sorted(set(failed) | (names_for_failure - set(entries) - set(baselines))):
            if name not in results:
                results[name] = worst_scores(data)
                details[name] = []
        if args.freeze_baselines:
            # Only methods that were actually run from this registry, on every
            # instance, are frozen; stale entries for another instance set are dropped.
            ids = sorted(inst["id"] for inst in data["instances"])
            fp = instances_fingerprint(data)
            frozen = json.loads(BASELINES_FILE.read_text()) if BASELINES_FILE.is_file() else {}
            if frozen.get("instances_sha256") != fp:
                frozen = {}
            kept = {n: p for n, p in frozen.get("methods", {}).items()
                    if sorted(r["id"] for r in p.get("rows", [])) == ids}
            done = []
            for name in entries:
                rows = details.get(name, [])
                if sorted(r["id"] for r in rows) == ids:
                    kept[name] = {"rows": rows}
                    done.append(name)
                else:
                    print(f"[{SLICE}] not freezing {name!r}: it did not run on every instance", flush=True)
            frozen = {"cpu_budget_sec": CPU_BUDGET_SEC, "horizon": HORIZON,
                      "num_agents": data["num_agents"], "instances_sha256": fp, "methods": kept}
            BASELINES_FILE.write_text(json.dumps(frozen, indent=1) + "\n")
            print(f"[{SLICE}] froze baselines: {sorted(done)}", flush=True)
        for name, rows in baselines.items():
            results[name] = aggregate(rows, data)
            details[name] = rows

        meta = {
            "slice": SLICE,
            "num_instances": len(data["instances"]),
            "num_agents": data["num_agents"],
            "cpu_budget_sec": CPU_BUDGET_SEC,
            "horizon": HORIZON,
            "frozen_baselines": sorted(baselines),
            "solved": {n: sum(1 for r in rows if r.get("success")) for n, rows in details.items()},
            "notes": notes,
        }
        write_scores(args.output, results, meta)
        args.details.parent.mkdir(parents=True, exist_ok=True)
        args.details.write_text(json.dumps({"meta": meta, "rows": details}, indent=1) + "\n")
        print(json.dumps(results, indent=2))
        return 0
    except Exception:
        traceback.print_exc()
        worst = worst_scores(data)
        write_scores(args.output, {n: dict(worst) for n in sorted(names_for_failure)},
                     {"slice": SLICE, "error": "evaluator failed; all methods scored as failed"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
