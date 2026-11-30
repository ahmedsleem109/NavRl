"""Phase 1a: baseline sweep in the 2D env (go/no-go pre-check).

python scripts/run_2d_baselines.py --seeds 10 --out results/phase1a
"""
import argparse, itertools, os, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from navrl import baselines, metrics
from navrl.sim2d import maps
from navrl.sim2d.controller import ROBOTS
from navrl.sim2d.world import Sim


def run_one(job):
    scen, width, n, method, seed, robot = job
    try:
        scn = maps.make(scen, width, robot)
        coord, params = baselines.make(method, robot)
        t0 = time.time()
        sim = Sim(scn, n, seed=seed, coordinator=coord, base_params=params, spec=ROBOTS[robot])
        log = sim.run()
        m = metrics.episode_metrics(log, sim.spec.radius, scn.lifelong)
        m.update(scenario=scen, width=width, method=method, seed=seed, wall_s=time.time() - t0)
        return m
    except Exception as e:  # placement failures etc.
        return dict(scenario=scen, width=width, n_robots=n, method=method, seed=seed,
                    error=f"{type(e).__name__}: {e}")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(["scenario", "width", "n_robots", "method"]):
        r = dict(zip(["scenario", "width", "n_robots", "method"], key), episodes=len(g))
        for col in ["deadlock", "success", "makespan", "throughput_per_h", "collisions", "min_separation"]:
            if col in g:
                mu, h = metrics.mean_ci(g[col])
                r[col] = mu
                r[col + "_ci"] = h
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=list(maps.SCENARIOS))
    ap.add_argument("--widths", nargs="+", type=float, default=[0.5, 0.6, 0.8])
    ap.add_argument("--robots", nargs="+", type=int, default=[2, 4, 8])
    ap.add_argument("--methods", nargs="+", default=["B0", "B2"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--robot", default="burger", choices=list(ROBOTS))
    ap.add_argument("--out", default="results/phase1a")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = list(itertools.product(a.scenarios, a.widths, a.robots, a.methods, range(a.seeds), [a.robot]))
    # each finished episode is appended to partial.jsonl at once; a restart skips finished jobs
    import json
    part = f"{a.out}/partial.jsonl"
    res = [json.loads(l) for l in open(part)] if os.path.exists(part) else []
    key = lambda r: (r["scenario"], float(r["width"]), int(r["n_robots"]), r["method"], int(r["seed"]))
    done = {key(r) for r in res}
    todo = [j for j in jobs if (j[0], float(j[1]), j[2], j[3], j[4]) not in done]
    print(f"{len(jobs)} episodes ({len(jobs) - len(todo)} already done) on {a.workers} workers")
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex, open(part, "a") as fh:
        futs = [ex.submit(run_one, j) for j in todo]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            res.append(r)
            fh.write(json.dumps({k2: (None if isinstance(v, float) and v != v else
                                      v.item() if hasattr(v, "item") else v) for k2, v in r.items()}) + "\n")
            fh.flush()
            if k % 50 == 0:
                print(f"  {k}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(res)
    df.to_csv(f"{a.out}/episodes.csv", index=False)
    if "error" in df:
        err = df[df["error"].notna()]
        if len(err):
            print(f"{len(err)} episodes failed to set up:\n", err.groupby(["scenario", "n_robots"]).size())
        df = df[df["error"].isna()]
    s = summarize(df)
    s.to_csv(f"{a.out}/summary.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print(s[["scenario", "width", "n_robots", "method", "episodes", "deadlock", "success",
             "makespan", "throughput_per_h", "collisions"]].round(2).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")
