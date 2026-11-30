"""Export sim2d scenarios to Gazebo worlds, Nav2 maps and task files, so the 2D env and
Gazebo share exact geometry and start/goal sets.

python -m navrl.export_gazebo --out ros2_ws/src/fleet_scenarios

Goals are [x, y, yaw] with yaw = the robot's approach direction (heading of the last 0.4 m of the
planned path). A goal yaw unrelated to the approach (e.g. "direction start -> goal") makes stock
MPPI stall next to the goal; that measured a task-definition artefact, not coordination.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import yaml

from .sim2d import maps
from .sim2d.planner import GridPlanner

WALL_HEIGHT = 0.5


def grid_to_boxes(grid: np.ndarray, res: float) -> list[tuple[float, float, float, float]]:
    """Greedy merge of occupied cells into axis-aligned rectangles (x0, y0, x1, y1)."""
    occ = grid.copy()
    h, w = occ.shape
    boxes = []
    for iy in range(h):
        ix = 0
        while ix < w:
            if not occ[iy, ix]:
                ix += 1
                continue
            jx = ix
            while jx < w and occ[iy, jx]:
                jx += 1
            # extend downwards while the whole run is occupied
            jy = iy + 1
            while jy < h and occ[jy, ix:jx].all():
                jy += 1
            occ[iy:jy, ix:jx] = False
            boxes.append((ix * res, iy * res, jx * res, jy * res))
            ix = jx
    return boxes


def world_sdf(scn: maps.Scenario, name: str) -> str:
    boxes = grid_to_boxes(scn.grid, scn.res)
    links = []
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        sx, sy = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        geom = f"<geometry><box><size>{sx:.3f} {sy:.3f} {WALL_HEIGHT}</size></box></geometry>"
        links.append(
            f'<link name="w{k}"><pose>{cx:.3f} {cy:.3f} {WALL_HEIGHT / 2} 0 0 0</pose>'
            f"<collision name='c'>{geom}</collision>"
            f"<visual name='v'>{geom}<material><ambient>0.5 0.5 0.5 1</ambient></material></visual></link>")
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <world name="{name}">
    <physics type="ode">
      <real_time_update_rate>1000.0</real_time_update_rate>
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1</real_time_factor>
    </physics>
    <plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so">
      <ros><namespace>/gazebo</namespace></ros><update_rate>1.0</update_rate>
    </plugin>
    <gui><camera name="user_camera">
      <!-- oblique overview for screen recordings (gui:=true) -->
      <pose>{scn.size[0] / 2:.2f} {-0.75 * scn.size[1]:.2f} {1.05 * scn.size[0]:.2f} 0 0.95 1.5708</pose>
    </camera></gui>
    <include><uri>model://ground_plane</uri></include>
    <include><uri>model://sun</uri></include>
    <model name="walls"><static>true</static>
      {chr(10).join('      ' + l for l in links)}
    </model>
  </world>
</sdf>
"""


def approach_yaw(planner: GridPlanner, start, goal, look: float = 0.4) -> float:
    """Heading of the last `look` metres of the planned path from start to goal."""
    path = planner.plan(np.asarray(start[:2], float), np.asarray(goal[:2], float))
    if path is None or len(path) < 2:
        return float(np.arctan2(goal[1] - start[1], goal[0] - start[0]))
    k = max(1, min(len(path) - 1, int(round(look / 0.1))))  # path resampled at 0.1 m
    d = path[-1] - path[-1 - k]
    return float(np.arctan2(d[1], d[0]))


def export(out: str, scenarios, widths, robots, seeds, robot_radius: float,
           layout: str = "burger", suffix: str = ""):
    """layout: room sizes / task rules of maps.make(..., robot=layout). The learned policy is
    trained on the waffle layout (bigger rooms, goals clear of starts): export it with
    --layout waffle --suffix _wf --seed0 5000 (held-out seeds, as the GPU-env evaluation)."""
    for d in ("worlds", "maps", "tasks"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    for name in scenarios:
        for w in widths:
            scn = maps.make(name, w, layout)
            tag = f"{name}_w{int(round(w * 100)):03d}{suffix}"
            with open(os.path.join(out, "worlds", tag + ".world"), "w") as f:
                f.write(world_sdf(scn, tag))
            scn.export_pgm(os.path.join(out, "maps", tag))
            tasks = {}
            planner = GridPlanner(scn, robot_radius)
            for n in robots:
                for s in seeds:
                    rng = np.random.default_rng(s)
                    try:
                        starts, goals = scn.sample_task(n, rng, robot_radius)
                    except RuntimeError:
                        continue
                    tasks[f"n{n}_s{s}"] = {
                        "starts": [[round(float(v), 3) for v in p] for p in starts],
                        "goals": [[round(float(g[0]), 3), round(float(g[1]), 3),
                                   round(approach_yaw(planner, st, g), 3)]
                                  for st, g in zip(starts, goals)],
                    }
            meta = {"scenario": name, "width": w, "layout": layout, "lifelong": scn.lifelong,
                    "robot_radius": robot_radius, "tasks": tasks}
            with open(os.path.join(out, "tasks", tag + ".yaml"), "w") as f:
                yaml.safe_dump(meta, f, default_flow_style=None, sort_keys=False)
            print(f"{tag}: {len(grid_to_boxes(scn.grid, scn.res))} wall boxes, {len(tasks)} tasks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ros2_ws/src/fleet_scenarios")
    ap.add_argument("--scenarios", nargs="+", default=list(maps.SCENARIOS))
    # TB3 waffle (r = 0.22 m) needs wider passages than burger: same width/diameter ratios
    ap.add_argument("--widths", nargs="+", type=float, default=[0.9, 1.1, 1.4])
    ap.add_argument("--robots", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--robot-radius", type=float, default=0.22)
    ap.add_argument("--layout", default="burger", help="maps.make layout (waffle = policy training layout)")
    ap.add_argument("--suffix", default="", help="world name suffix, e.g. _wf")
    a = ap.parse_args()
    export(a.out, a.scenarios, a.widths, a.robots, range(a.seed0, a.seed0 + a.seeds), a.robot_radius,
           a.layout, a.suffix)
