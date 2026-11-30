"""Phase 1d (2D): B1 = Nav2 with hand-tuned controller params, no coordination.

Grid search over critic weights / collision margin; pick the config with the best mean
success (lifelong: normalized throughput), tie-break on makespan. Tuning seeds (100+)
are disjoint from evaluation seeds (0..N).

python scripts/tune_b1.py --out results/b1_tuning
"""
import argparse, itertools, json, os, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from navrl import metrics
from navrl.sim2d import maps
from navrl.sim2d.controller import ROBOTS, ControllerParams
from navrl.sim2d.world import Sim

GRID = {
    "PathFollow": [3.0, 5.0, 8.0],
    "PathAlign": [0.5, 2.0],
    "Obstacles": [0.5, 1.5, 3.0],
    "collision_margin": [0.02, 0.05, 0.10],
}


def run(job):
    cfg_id, kw, scen, width, n, seed, robot = job
    scn = maps.make(scen, width, robot)
    sim = Sim(scn, n, seed=seed, base_params=ControllerParams(**kw), spec=ROBOTS[robot])
    if scn.lifelong:
        sim.cfg.duration = 180.0
    m = metrics.episode_metrics(sim.run(), sim.spec.radius, scn.lifelong)
    return dict(cfg=cfg_id, scenario=scen, width=width, seed=seed, **m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["corridor_swap", "intersection", "warehouse_aisles", "lifelong"])
    ap.add_argument("--widths", nargs="+", type=float, default=[0.6, 0.8])
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--robot", default="burger", choices=list(ROBOTS))
    ap.add_argument("--out", default="results/b1_tuning")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfgs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    jobs = [(c, kw, s, w, a.n, 100 + sd, a.robot) for c, kw in enumerate(cfgs)
            for s in a.scenarios for w in a.widths for sd in range(a.seeds)]
    print(f"{len(cfgs)} configs, {len(jobs)} episodes")
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame(list(ex.map(run, jobs, chunksize=4)))
    df.to_csv(f"{a.out}/episodes.csv", index=False)
    # score: success for single-shot, throughput normalized by best config for lifelong
    single = df[df.scenario != "lifelong"].groupby("cfg").agg(success=("success", "mean"),
                                                               makespan=("makespan", "mean"))
    ll = df[df.scenario == "lifelong"].groupby("cfg").throughput_per_h.mean()
    single["lifelong_tp"] = ll
    single["score"] = single.success + (ll / ll.max() if len(ll) else 0) * 0.5
    single = single.sort_values(["score", "makespan"], ascending=[False, True])
    single["params"] = [json.dumps(cfgs[c]) for c in single.index]
    single.to_csv(f"{a.out}/ranking.csv")
    print(single.head(10).round(3).to_string())
    best = cfgs[single.index[0]]
    json.dump(best, open(f"{a.out}/best.json", "w"), indent=1)
    print("best:", best, f"({time.time() - t0:.0f}s)")
