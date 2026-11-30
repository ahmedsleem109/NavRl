"""Select benchmark tasks that are feasible solo (Task A1).

For every robot of every task, the solo run (scripts/gz_solo.sh) is compared with an ideal time:

    ideal = path_length / VMAX + (|initial turn| + |final turn|) / WMAX

path_length is the length of the 2D planner's path (inflated by the robot radius); the initial
turn is from the start yaw to the path's first heading, the final turn from the path's last
heading to the goal yaw (goal[2], the approach direction).

A task is kept only when, for every robot and every run: the goal was reached, without any
abort/retry, without any controller stall ("Failed to make progress", recovered by the BT without
an abort), and time / ideal <= --max-ratio. Tasks with any robot in the borderline band are
listed so they can be re-run (MPPI is stochastic). The ratio distribution is printed to
calibrate --max-ratio.

usage: python scripts/select_tasks.py results/gazebo/solo/*.yaml [--per-group 10] [--max-ratio 1.5]
writes ros2_ws/src/fleet_scenarios/tasks/selected.yaml  ({world: {n3: [...], n4: [...]}})
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from navrl.sim2d import maps  # noqa: E402
from navrl.sim2d.planner import GridPlanner  # noqa: E402

VMAX = 0.26  # m/s, MPPI vx_max (waffle)
WMAX = 1.82  # rad/s, MPPI wz_max (waffle)
TASKS_DIR = "ros2_ws/src/fleet_scenarios/tasks"


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def heading(p, q):
    return math.atan2(q[1] - p[1], q[0] - p[0])


def ideal_time(planner, start, goal, look=0.4):
    """Path length / VMAX + turning time at start and goal."""
    path = planner.plan(np.asarray(start[:2], float), np.asarray(goal[:2], float))
    if path is None or len(path) < 2:
        return None, None
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    k = max(1, min(len(path) - 1, int(look / 0.1)))  # path is resampled at 0.1 m
    turn0 = abs(wrap(heading(path[0], path[k]) - start[2]))
    goal_yaw = goal[2] if len(goal) > 2 else heading(start, goal)
    turn1 = abs(wrap(goal_yaw - heading(path[-1 - k], path[-1])))
    return length / VMAX + (turn0 + turn1) / WMAX, length


def seed_of(name):
    return int(name.split("_s")[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solo", nargs="+")
    ap.add_argument("--per-group", type=int, default=10)
    ap.add_argument("--max-ratio", type=float, default=1.5)
    ap.add_argument("--borderline", type=float, default=1.25,
                    help="ratios between this and --max-ratio are listed for a re-run")
    ap.add_argument("--out", default=os.path.join(TASKS_DIR, "selected.yaml"))
    a = ap.parse_args()
    selected, rejected, borderline, ratios = {}, [], [], []
    # several files per world (world.yaml, world.rerun.yaml, ...) are merged conservatively:
    # a robot must succeed in every run; its time is the slowest run, retries are summed
    per_world = {}
    for f in a.solo:
        world = os.path.basename(f).split(".")[0]
        for name, res in (yaml.safe_load(open(f)) or {}).items():
            have = per_world.setdefault(world, {}).get(name)
            if have is None:
                per_world[world][name] = res
                continue
            for r0, r1 in zip(have["robots"], res["robots"]):
                r0["ok"] = r0["ok"] and r1["ok"]
                r0["time"] = max(r0["time"], r1["time"])
                r0["retries"] += r1["retries"]
                r0["stalls"] = r0.get("stalls", 0) + r1.get("stalls", 0)
                r0["runs"] = r0.get("runs", 1) + 1
    for world, solo in per_world.items():
        meta = yaml.safe_load(open(os.path.join(TASKS_DIR, world + ".yaml")))
        planner = GridPlanner(maps.make(meta["scenario"], meta["width"]), meta["robot_radius"])
        groups = {}
        for name in sorted(solo, key=lambda k: (k.split("_")[0], seed_of(k))):
            res, task = solo[name], meta["tasks"][name]
            problems, worst = [], 0.0
            for r in res["robots"]:
                i = r["robot"]
                ideal, _ = ideal_time(planner, task["starts"][i], task["goals"][i])
                if ideal is None:
                    problems.append(f"r{i} no 2D path"); continue
                ratio = r["time"] / ideal
                stalls = r.get("stalls", 0)
                if r["ok"] and r["retries"] == 0 and stalls == 0:
                    ratios.append(ratio)
                worst = max(worst, ratio)
                if not r["ok"]:
                    problems.append(f"r{i} FAIL")
                elif r["retries"]:
                    problems.append(f"r{i} {r['retries']} abort(s)")
                elif stalls:
                    problems.append(f"r{i} {stalls} stall(s) x{ratio:.2f}")
                elif ratio > a.max_ratio:
                    problems.append(f"r{i} slow x{ratio:.2f} ({r['time']:.0f}s vs {ideal:.0f}s)")
            n = name.split("_")[0]
            groups.setdefault(n, [])
            if problems:
                rejected.append(f"{world} {name}: {', '.join(problems)}")
            else:
                groups[n].append(name)
                if worst > a.borderline:
                    borderline.append(f"{world} {name} (worst x{worst:.2f})")
        selected[world] = {n: v[:a.per_group] for n, v in sorted(groups.items())}
        for n, v in sorted(groups.items()):
            total = sum(1 for k in solo if k.startswith(n + "_"))
            short = "" if len(v) >= a.per_group else f"   <-- {a.per_group - len(v)} short"
            print(f"{world:24s} {n}: {len(v):2d}/{total} feasible{short}")
    if ratios:
        q = np.percentile(ratios, [10, 50, 90, 95, 99])
        print(f"\nclean solo runs (no abort, no stall): n={len(ratios)}  time/ideal p10 {q[0]:.2f}  median {q[1]:.2f}  "
              f"p90 {q[2]:.2f}  p95 {q[3]:.2f}  p99 {q[4]:.2f}  max {max(ratios):.2f}")
        hist, edges = np.histogram(ratios, bins=[0, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.8, 2.5, 99])
        print("histogram:", "  ".join(f"[{edges[k]:.1f},{edges[k + 1]:.1f}): {hist[k]}"
                                       for k in range(len(hist))))
    print(f"\nrejected ({len(rejected)}):"); [print("  " + r) for r in rejected]
    print(f"borderline, re-run ({len(borderline)}):"); [print("  " + b) for b in borderline]
    with open(a.out, "w") as fh:
        yaml.safe_dump(selected, fh, sort_keys=False)
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
