"""Find the corridor width at which the local controller (no coordination) reliably passes
two robots head-on. B2's 'narrow' threshold is calibrated from this."""
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from navrl import baselines, metrics
from navrl.sim2d import maps
from navrl.sim2d.world import Sim

def run(args):
    w, seed, method = args
    scn = maps.make("corridor_swap", w); coord, p = baselines.make(method)
    sim = Sim(scn, 2, seed=seed, coordinator=coord, base_params=p); sim.cfg.timeout = 120
    return w, metrics.episode_metrics(sim.run(), sim.spec.radius, False)["success"]

if __name__ == "__main__":
    method = sys.argv[1] if len(sys.argv) > 1 else "B0"
    widths = [0.6, 0.7, 0.8, 0.9, 1.0, 1.2]
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(run, [(w, s, method) for w in widths for s in range(10)]))
    for w in widths:
        print(f"width {w:.1f}: success {np.mean([r for ww, r in res if ww == w]):.1f}")
