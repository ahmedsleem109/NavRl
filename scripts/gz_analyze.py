"""Metrics + trajectory plot for Gazebo episodes (npz from run_scenario).
python scripts/gz_analyze.py results/gazebo/test/*.npz [--plot out.png]"""
import argparse, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from navrl import metrics
from navrl.sim2d import maps
from navrl.sim2d.planner import GridPlanner

WAFFLE_R = 0.22
# Gazebo collision geometry of models/waffle_gt.model: base box 0.265 x 0.265 and sensor skirt
# cylinder r = 0.16, both centred 0.064 m behind base_footprint (wheels stick out < 6 mm more)
BODY_OFF, BOX_H, SKIRT_R = -0.064, 0.1325, 0.16


def _outline(n=48):
    """Outline points of one robot in its body frame (box perimeter + skirt circle)."""
    t = np.linspace(-BOX_H, BOX_H, n // 4, endpoint=False)
    box = np.concatenate([np.c_[t, -np.full_like(t, BOX_H)], np.c_[np.full_like(t, BOX_H), t],
                          np.c_[-t, np.full_like(t, BOX_H)], np.c_[-np.full_like(t, BOX_H), -t]])
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    circ = SKIRT_R * np.c_[np.cos(a), np.sin(a)]
    return np.concatenate([box, circ])


def _signed_dist(q, c, yaw):
    """Signed distance from world points q (..., K, 2) to a robot body (centre c, yaw)."""
    d = q - c[..., None, :]
    cs, sn = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    x, y = cs * d[..., 0] + sn * d[..., 1], -sn * d[..., 0] + cs * d[..., 1]
    qx, qy = np.abs(x) - BOX_H, np.abs(y) - BOX_H
    box = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
    return np.minimum(box, np.hypot(x, y) - SKIRT_R)


def body_gap(pos, yaw):
    """Gap (m) between the Gazebo collision bodies of every robot pair over time: (T, N, N),
    negative = overlap (contact). pos (T, N, 2), yaw (T, N)."""
    T, N = yaw.shape
    c = pos + BODY_OFF * np.stack([np.cos(yaw), np.sin(yaw)], -1)
    ol = _outline()
    cs, sn = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    pts = c[..., None, :] + np.stack([cs * ol[:, 0] - sn * ol[:, 1], sn * ol[:, 0] + cs * ol[:, 1]], -1)
    gap = np.full((T, N, N), np.inf)
    for a in range(N):
        for b in range(N):
            if a != b:
                gap[:, a, b] = _signed_dist(pts[:, a], c[:, b], yaw[:, b]).min(-1)
    return np.minimum(gap, gap.transpose(0, 2, 1))


def to_log(ep, planner):
    pos = ep["pos"]; T, N = pos.shape[:2]
    goals = ep["goals"]
    d2g = np.stack([planner.geodesic(goals[i], pos[:, i]) for i in range(N)], 1)
    ge = [(float(t), int(i)) for t, i in ep["goal_events"]]
    # contact = the Gazebo collision bodies overlap (from logged poses; 10 Hz log)
    coll = []
    gap = body_gap(pos, ep["yaw"])
    for a in range(N):
        for b in range(a + 1, N):
            c = gap[:, a, b] < 0
            coll += [(float(ep["t"][k]), a, b) for k in np.nonzero(c & ~np.r_[False, c[:-1]])[0]]
    iu = np.triu_indices(N, 1)
    return dict(t=ep["t"], pos=pos, v=ep["v"], d2g=d2g, goal_idx=np.zeros((T, N), int),
                active=ep["active"], events={"goal": ge, "collision": coll},
                body_gap=float(gap[:, iu[0], iu[1]].min()) if N > 1 else np.nan)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--plot")
    a = ap.parse_args()
    if a.plot:
        fig, axs = plt.subplots(1, len(a.files), figsize=(6 * len(a.files), 4), squeeze=False)
    for k, f in enumerate(a.files):
        ep = dict(np.load(f, allow_pickle=True)); meta = json.loads(str(ep["meta"]))
        scn = maps.make(meta["scenario"], meta["width"], meta.get("layout", "burger"))
        log = to_log(ep, GridPlanner(scn, WAFFLE_R))
        m = metrics.episode_metrics(log, WAFFLE_R, scn.lifelong)
        print(f, {k2: (round(v, 2) if isinstance(v, float) else v) for k2, v in m.items()},
              "retries", ep["retries"].tolist())
        if a.plot:
            ax = axs[0, k]; W, H = scn.size
            ax.imshow(scn.grid, origin="lower", extent=[0, W, 0, H], cmap="gray_r")
            for i in range(ep["pos"].shape[1]):
                l, = ax.plot(ep["pos"][:, i, 0], ep["pos"][:, i, 1], lw=1)
                ax.plot(*ep["goals"][i], "x", color=l.get_color()); ax.plot(*ep["pos"][-1, i], "o", color=l.get_color())
            ax.set_title(f"{meta['world']} {meta['task']} reached={m['goals']}")
    if a.plot:
        plt.savefig(a.plot, dpi=70)
