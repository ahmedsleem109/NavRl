"""Select benchmark tasks that are feasible solo (Task A1).

A task is kept when every robot, alone, reaches its goal within SLOW_RATIO x its ideal time
(shortest inflated path / max speed + a fixed allowance for turning on the spot).
Tasks that fail measure single-robot failures of stock Nav2, not coordination.

usage: python scripts/select_tasks.py results/gazebo/solo/*.yaml [--per-group 10]
writes ros2_ws/src/fleet_scenarios/tasks/selected.yaml  ({world: {n3: [...], n4: [...]}})
"""
import argparse
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from navrl.sim2d import maps  # noqa: E402
from navrl.sim2d.planner import GridPlanner  # noqa: E402

VMAX = 0.26        # waffle, m/s (MPPI vx_max)
TURN_ALLOWANCE = 8.0  # s: initial rotation + goal alignment
SLOW_RATIO = 1.8
TASKS_DIR = "ros2_ws/src/fleet_scenarios/tasks"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solo", nargs="+")
    ap.add_argument("--per-group", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(TASKS_DIR, "selected.yaml"))
    a = ap.parse_args()
    selected, report = {}, []
    for f in a.solo:
        world = os.path.basename(f)[:-5]
        meta = yaml.safe_load(open(os.path.join(TASKS_DIR, world + ".yaml")))
        solo = yaml.safe_load(open(f)) or {}
        scn = maps.make(meta["scenario"], meta["width"])
        planner = GridPlanner(scn, meta["robot_radius"])
        groups = {}
        for name, res in solo.items():
            task = meta["tasks"][name]
            verdicts = []
            for r in res["robots"]:
                start = np.asarray(task["starts"][r["robot"]][:2], float)
                goal = np.asarray(task["goals"][r["robot"]], float)
                dist = float(planner.geodesic(goal, start[None])[0])
                ideal = dist / VMAX + TURN_ALLOWANCE
                ratio = r["time"] / ideal
                if not r["ok"]:
                    verdicts.append(f"r{r['robot']} FAIL")
                elif ratio > SLOW_RATIO:
                    verdicts.append(f"r{r['robot']} slow x{ratio:.1f}")
                r["ideal"] = round(ideal, 1)
            n = name.split("_")[0]
            groups.setdefault(n, [])
            if not verdicts:
                groups[n].append(name)
            report.append((world, name, "ok" if not verdicts else ", ".join(verdicts)))
        selected[world] = {n: sorted(v)[:a.per_group] for n, v in sorted(groups.items())}
        for n, v in sorted(groups.items()):
            total = sum(1 for k in solo if k.startswith(n + "_"))
            print(f"{world:24s} {n}: {len(v)}/{total} feasible solo"
                  + ("" if len(v) >= a.per_group else f"  <-- need {a.per_group - len(v)} more seeds"))
    for world, name, verdict in report:
        if verdict != "ok":
            print(f"  rejected {world} {name}: {verdict}")
    with open(a.out, "w") as fh:
        yaml.safe_dump(selected, fh, sort_keys=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
