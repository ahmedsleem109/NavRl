"""Plot trajectories of given methods on all scenarios (debug aid).
usage: python scripts/debug_plot.py --methods B0 B2 --n 4 --width 0.6 --seed 0"""
import argparse, time
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from navrl.sim2d import maps
from navrl.sim2d.world import Sim
from navrl import baselines, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", default=["B0", "B2"])
ap.add_argument("--scenarios", nargs="+", default=list(maps.SCENARIOS))
ap.add_argument("--n", type=int, default=4); ap.add_argument("--width", type=float, default=0.6)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="results/debug/traj.png")
a = ap.parse_args()
fig, axs = plt.subplots(len(a.methods), len(a.scenarios), figsize=(5 * len(a.scenarios), 5 * len(a.methods)), squeeze=False)
for row, meth in enumerate(a.methods):
    for ax, name in zip(axs[row], a.scenarios):
        scn = maps.make(name, a.width); coord, p = baselines.make(meth)
        t0 = time.time(); sim = Sim(scn, a.n, seed=a.seed, coordinator=coord, base_params=p); sim.cfg.duration = 120
        log = sim.run(); m = metrics.episode_metrics(log, sim.spec.radius, scn.lifelong, sim.t)
        print(f"{meth:5s} {name:17s} wall={time.time()-t0:4.1f}s succ={m['success']} goals={m['goals']} "
              f"dl={m['deadlock']} coll={m['collisions']} makespan={m['makespan']}")
        W, H = scn.size; ax.imshow(scn.grid, origin="lower", extent=[0, W, 0, H], cmap="gray_r")
        for i in range(a.n):
            l, = ax.plot(log["pos"][:, i, 0], log["pos"][:, i, 1], lw=1)
            ax.plot(*sim.robots[i].goal, "x", color=l.get_color())
        ax.set_title(f"{meth} {name} goals={m['goals']} dl={m['deadlock']}")
plt.savefig(a.out, dpi=60)
