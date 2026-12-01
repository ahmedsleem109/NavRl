"""Open-RMF navigation graph for a navRl scenario (the same map as the Gazebo world).

python scripts/make_nav_graph.py ros2_ws/src/fleet_scenarios/tasks/corridor_swap_w110_wf.yaml \
    n4_s5000 --out /tmp/nav_graph.yaml [--png /tmp/nav_graph.png]

Open-RMF plans and negotiates traffic on a graph of waypoints and lanes. Real deployments draw it
by hand in traffic-editor. To keep the comparison reproducible and free of hand-tuning, it is
generated from the map:
  - a square lattice (spacing 0.5 m) of waypoints with clearance >= robot radius + margin; 0.5 m
    guarantees at least one row of waypoints down a 1.1 m corridor;
  - bidirectional lanes between 4-neighbours whose straight segment keeps that clearance;
  - per task: one waypoint at every robot's start ("start_<i>") and goal ("goal_<i>"), each joined
    to the nearest reachable lattice waypoints. Starts are parking spots (is_parking_spot), so
    idle robots wait off the lanes where the map allows it.
Output: the nav graph YAML format that rmf_fleet_adapter reads (building_map_tools output), one
level "L1".
"""
import argparse

import numpy as np
import yaml

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from navrl.sim2d import maps  # noqa: E402


def segment_clear(scn, p, q, clear):
    n = max(2, int(np.ceil(np.linalg.norm(q - p) / (scn.res / 2))))
    return all(scn.clearance_at(p + (q - p) * t) >= clear for t in np.linspace(0, 1, n))


def build(scn, starts, goals, radius=0.22, margin=0.05, spacing=0.5, narrow=0.7):
    """Two-level lattice, close to how a person draws an Open-RMF graph: waypoints every 1 m in
    open space and every 0.5 m only in narrow passages (clearance < `narrow`), so a corridor gets
    one lane down its middle and rooms get a sparse grid. (A uniform 0.5 m lattice made parallel
    lanes 0.5 m apart everywhere: Open-RMF saw conflicts between neighbouring lanes and its
    negotiation failed hundreds of times per episode.)"""
    clear = radius + margin
    W, H = scn.size
    xs = np.arange(spacing / 2, W, spacing)
    ys = np.arange(spacing / 2, H, spacing)
    verts, idx = [], {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            p = np.array([x, y])
            c = scn.clearance_at(p)
            if c >= clear and ((i % 2 == 0 and j % 2 == 0) or c < narrow):
                idx[(i, j)] = len(verts)
                verts.append({"p": p, "name": "", "parking": False})
    lanes = set()
    for (i, j), a in idx.items():
        for di, dj in ((1, 0), (0, 1)):      # nearest kept waypoint to the right / above, <= 1 m
            for k in (1, 2):
                b = idx.get((i + k * di, j + k * dj))
                if b is not None:
                    if segment_clear(scn, verts[a]["p"], verts[b]["p"], clear):
                        lanes.add((a, b))
                    break
    lattice = list(range(len(verts)))

    def attach(p, name, parking):
        k = len(verts)
        verts.append({"p": np.asarray(p, float), "name": name, "parking": parking})
        d = sorted(lattice, key=lambda m: np.linalg.norm(verts[m]["p"] - verts[k]["p"]))
        joined = 0
        for m in d[:8]:
            if np.linalg.norm(verts[m]["p"] - verts[k]["p"]) > 1.5 * spacing:
                break
            # task points can sit closer to walls than the lattice margin
            if segment_clear(scn, verts[k]["p"], verts[m]["p"], radius):
                lanes.add((k, m))
                joined += 1
                if joined == 2:
                    break
        if joined == 0:
            raise RuntimeError(f"{name} at {p} could not be joined to the graph")

    for i, s in enumerate(starts):
        attach(s[:2], f"start_{i}", True)
    for i, g in enumerate(goals):
        attach(g[:2], f"goal_{i}", False)
    return verts, sorted(lanes)


def to_yaml(verts, lanes, speed=0.26):
    v = [[round(float(x["p"][0]), 3), round(float(x["p"][1]), 3),
          {"name": x["name"], "is_parking_spot": x["parking"], "is_holding_point": False,
           "is_charger": x["parking"]}] for x in verts]
    ln = []
    for a, b in lanes:   # bidirectional
        ln.append([a, b, {"speed_limit": speed}])
        ln.append([b, a, {"speed_limit": speed}])
    return {"building_name": "navrl", "levels": {"L1": {"lanes": ln, "vertices": v}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_file")
    ap.add_argument("task")
    ap.add_argument("--out", required=True)
    ap.add_argument("--png")
    ap.add_argument("--radius", type=float, default=0.22)
    a = ap.parse_args()
    meta = yaml.safe_load(open(a.task_file))
    scn = maps.make(meta["scenario"], meta["width"], meta.get("layout", "burger"))
    t = meta["tasks"][a.task]
    verts, lanes = build(scn, np.array(t["starts"]), np.array(t["goals"]), a.radius)
    with open(a.out, "w") as f:
        yaml.safe_dump(to_yaml(verts, lanes), f, default_flow_style=None, sort_keys=False)
    print(f"{a.out}: {len(verts)} waypoints, {len(lanes)} lanes (x2 directions)")
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        W, H = scn.size
        fig, ax = plt.subplots(figsize=(W / 1.5, H / 1.5))
        ax.imshow(scn.grid, origin="lower", extent=[0, W, 0, H], cmap="Greys")
        for a_, b_ in lanes:
            p, q = verts[a_]["p"], verts[b_]["p"]
            ax.plot([p[0], q[0]], [p[1], q[1]], "c-", lw=0.8)
        for v in verts:
            c = "g" if v["name"].startswith("start") else "r" if v["name"].startswith("goal") else "b"
            ax.plot(*v["p"], "o", color=c, ms=3 if c == "b" else 6)
        fig.savefig(a.png, dpi=80, bbox_inches="tight")


if __name__ == "__main__":
    main()
