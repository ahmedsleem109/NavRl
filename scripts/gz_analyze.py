"""Metrics + trajectory plot for Gazebo episodes (npz from run_scenario).
python scripts/gz_analyze.py results/gazebo/test/*.npz [--plot out.png]"""
import argparse, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from navrl import metrics
from navrl.sim2d import maps
from navrl.sim2d.planner import GridPlanner

WAFFLE_R = 0.22


def to_log(ep, planner):
    pos = ep["pos"]; T, N = pos.shape[:2]
    goals = ep["goals"]
    d2g = np.stack([planner.geodesic(goals[i], pos[:, i]) for i in range(N)], 1)
    ge = [(float(t), int(i)) for t, i in ep["goal_events"]]
    # contact = centres closer than the waffle footprint allows
    coll = []
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
    for a in range(N):
        for b in range(a + 1, N):
            c = dist[:, a, b] < 2 * 0.17
            coll += [(float(ep["t"][k]), a, b) for k in np.nonzero(c[1:] & ~c[:-1])[0] + 1]
    return dict(t=ep["t"], pos=pos, v=ep["v"], d2g=d2g, goal_idx=np.zeros((T, N), int),
                active=ep["active"], events={"goal": ge, "collision": coll})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--plot")
    a = ap.parse_args()
    if a.plot:
        fig, axs = plt.subplots(1, len(a.files), figsize=(6 * len(a.files), 4), squeeze=False)
    for k, f in enumerate(a.files):
        ep = dict(np.load(f, allow_pickle=True)); meta = json.loads(str(ep["meta"]))
        scn = maps.make(meta["scenario"], meta["width"])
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
