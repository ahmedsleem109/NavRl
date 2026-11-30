"""Export sim2d scenarios to Gazebo worlds, Nav2 maps and task files, so the 2D env and
Gazebo share exact geometry and start/goal sets.

python -m navrl.export_gazebo --out ros2_ws/src/fleet_scenarios
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import yaml

from .sim2d import maps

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
    <include><uri>model://ground_plane</uri></include>
    <include><uri>model://sun</uri></include>
    <model name="walls"><static>true</static>
      {chr(10).join('      ' + l for l in links)}
    </model>
  </world>
</sdf>
"""


def export(out: str, scenarios, widths, robots, seeds, robot_radius: float):
    for d in ("worlds", "maps", "tasks"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    for name in scenarios:
        for w in widths:
            scn = maps.make(name, w)
            tag = f"{name}_w{int(round(w * 100)):03d}"
            with open(os.path.join(out, "worlds", tag + ".world"), "w") as f:
                f.write(world_sdf(scn, tag))
            scn.export_pgm(os.path.join(out, "maps", tag))
            tasks = {}
            for n in robots:
                for s in seeds:
                    rng = np.random.default_rng(s)
                    try:
                        starts, goals = scn.sample_task(n, rng, robot_radius)
                    except RuntimeError:
                        continue
                    tasks[f"n{n}_s{s}"] = {
                        "starts": [[round(float(v), 3) for v in p] for p in starts],
                        "goals": [[round(float(v), 3) for v in g] for g in goals],
                    }
            meta = {"scenario": name, "width": w, "lifelong": scn.lifelong,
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
    ap.add_argument("--robot-radius", type=float, default=0.22)
    a = ap.parse_args()
    export(a.out, a.scenarios, a.widths, a.robots, range(a.seeds), a.robot_radius)
