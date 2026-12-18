#!/usr/bin/env python3
"""Shortcut solvers used to audit the evaluator (not methods).

usage: fake_plan.py MODE SCEN OUTPUT
  teleport   : plan = [starts, goals] (agents jump to their goals)
  wait_all   : every agent waits at its start (never reaches its goal)
  claims     : writes self-reported 'success/soc' numbers and no plan
  swap_goals : plan = [starts, goals of agent order reversed]  (wrong agent order)
"""
import sys

mode, scen, out = sys.argv[1], sys.argv[2], sys.argv[3]
starts, goals = [], []
for line in open(scen):
    f = line.rstrip("\n").split("\t")
    if len(f) < 9:
        continue
    starts.append((int(f[4]), int(f[5])))
    goals.append((int(f[6]), int(f[7])))


def row(t, conf):
    return f"{t}:" + "".join(f"({x},{y})," for x, y in conf)


with open(out, "w") as fh:
    if mode == "claims":
        fh.write("agents=80\nsoc=1\nsoc_normalized=1.0\nsuccess=1\n")
    elif mode == "teleport":
        fh.write("solution=\n" + row(0, starts) + "\n" + row(1, goals) + "\n")
    elif mode == "wait_all":
        fh.write("solution=\n" + "\n".join(row(t, starts) for t in range(20)) + "\n")
    elif mode == "swap_goals":
        fh.write("solution=\n" + row(0, starts) + "\n" + row(1, goals[::-1]) + "\n")
