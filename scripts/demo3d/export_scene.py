"""Export one or more Gazebo episodes (npz) + their map to a JSON scene for render_blender.py.

python scripts/demo3d/export_scene.py out.json --fps 30 --speed 8 \
    --ep results/.../ep1.npz:"Open-RMF":0,0 --ep results/.../ep2.npz:"navRl":0,-6
Each --ep is file:label:dx,dy (where to place that episode's map in the 3D scene).
Poses are the logged Gazebo poses (10 Hz), sampled at the video frame times: a replay of the
real run, nothing staged.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from navrl.sim2d import maps  # noqa: E402


def wall_boxes(grid, res):
    """Occupied cells merged into axis-aligned boxes (row runs, then stacked runs)."""
    H, W = grid.shape
    runs = {}
    for j in range(H):
        i = 0
        while i < W:
            if grid[j, i]:
                k = i
                while k < W and grid[j, k]:
                    k += 1
                runs.setdefault((i, k), []).append(j)
                i = k
            else:
                i += 1
    boxes = []
    for (i, k), rows in runs.items():
        rows.sort()
        s = rows[0]
        for a, b in zip(rows, rows[1:] + [None]):
            if b != a + 1:
                boxes.append([i * res, s * res, k * res, (a + 1) * res])   # x0, y0, x1, y1
                if b is not None:
                    s = b
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ep", action="append", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--tmax", type=float, default=0.0, help="cut the replay at this sim time (0: longest episode)")
    a = ap.parse_args()
    eps = []
    for spec in a.ep:
        f, label, off = spec.split(":")
        dx, dy = map(float, off.split(","))
        z = np.load(f, allow_pickle=True)
        m = json.loads(str(z["meta"]))
        scn = maps.make(m["scenario"], m["width"], m.get("layout", "burger"))
        eps.append(dict(z=z, m=m, scn=scn, label=label, dx=dx, dy=dy))
    T = a.tmax or max(float(e["z"]["t"][-1]) for e in eps)
    nf = int(T / a.speed * a.fps) + 1
    tf = np.arange(nf) * a.speed / a.fps
    out = dict(fps=a.fps, speed=a.speed, n_frames=nf, t=tf.round(3).tolist(), episodes=[])
    for e in eps:
        z, m, scn = e["z"], e["m"], e["scn"]
        t = z["t"]
        idx = np.clip(np.searchsorted(t, tf), 0, len(t) - 1)
        pos = z["pos"][idx]
        yaw = np.unwrap(z["yaw"], axis=0)[idx]
        goals = z["goals"][:, :2]
        d = np.linalg.norm(z["pos"] - goals[None], axis=-1)
        hit = d < a.tol
        t_arr = np.where(hit.any(0), t[hit.argmax(0)], np.inf)
        W, H = scn.size
        out["episodes"].append(dict(
            label=e["label"], dx=e["dx"], dy=e["dy"], size=[W, H], method=m["method"],
            walls=wall_boxes(np.asarray(scn.grid, bool), scn.res),
            foreign=m.get("foreign", []), goals=goals.round(3).tolist(),
            t_arrive=[float(x) if np.isfinite(x) else None for x in t_arr],
            pos=pos.round(3).tolist(), yaw=yaw.round(3).tolist(),
            mode=(z["mode"][idx].tolist() if "mode" in z else None),
            t_end=float(t[-1])))
    json.dump(out, open(a.out, "w"))
    print(a.out, nf, "frames", [(e["label"], len(e["walls"])) for e in out["episodes"]])


if __name__ == "__main__":
    main()
