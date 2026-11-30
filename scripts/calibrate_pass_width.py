"""Find the corridor width at which the local controller (no coordination) reliably passes
two robots head-on. B2's 'narrow' threshold is calibrated from this."""
import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from navrl import baselines, metrics
from navrl.sim2d import maps
from navrl.sim2d.controller import ROBOTS
from navrl.sim2d.world import Sim

def run(args):
    w, seed, method, robot = args
    scn = maps.make("corridor_swap", w, robot); coord, p = baselines.make(method)
    sim = Sim(scn, 2, seed=seed, coordinator=coord, base_params=p, spec=ROBOTS[robot])
    sim.cfg.timeout = 120
    return w, metrics.episode_metrics(sim.run(), sim.spec.radius, False)["success"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="B0")
    ap.add_argument("--robot", default="burger", choices=list(ROBOTS))
    ap.add_argument("--widths", nargs="+", type=float, default=[0.6, 0.7, 0.8, 0.9, 1.0, 1.2])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    widths, method = a.widths, a.method
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run, [(w, s, method, a.robot) for w in widths for s in range(a.seeds)]))
    for w in widths:
        print(f"width {w:.1f}: success {np.mean([r for ww, r in res if ww == w]):.1f}")
