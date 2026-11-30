"""Results table for a batch of Gazebo episodes (Task A2 and later baselines).

python scripts/a2_report.py results/gazebo/a2_b0 [--md docs/a2_table.md]

Per episode: navrl.metrics on the trajectories (deadlock = a robot within 1 m of another makes
< 0.1 m progress for 20 s and that never resolves, or lasts >= 60 s), plus
* time ratio: each robot's time-to-goal / its ideal solo time (path length / 0.26 + turns / 1.82,
  as in select_tasks.py); unreached robots count as the episode timeout
* health: real-time factor, missed control cycles, controller stalls, aborted goals

Per world x robot count: success and deadlock rates with Wilson 95 % intervals (n = 10 per group
is small: the intervals are wide and are reported, not hidden).
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from navrl import metrics  # noqa: E402
from navrl.sim2d import maps  # noqa: E402
from navrl.sim2d.planner import GridPlanner  # noqa: E402
from gz_analyze import WAFFLE_R, to_log  # noqa: E402
from select_tasks import TASKS_DIR, ideal_time  # noqa: E402
import yaml  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def episode(f, cache):
    ep = dict(np.load(f, allow_pickle=True))
    meta = json.loads(str(ep["meta"]))
    w = meta["world"]
    if w not in cache:
        tm = yaml.safe_load(open(os.path.join(TASKS_DIR, w + ".yaml")))
        scn = maps.make(meta["scenario"], meta["width"], meta.get("layout", "burger"))
        cache[w] = (scn, GridPlanner(scn, WAFFLE_R), tm)
    scn, planner, tm = cache[w]
    task = tm["tasks"][meta["task"]]
    log = to_log(ep, planner)
    m = metrics.episode_metrics(log, WAFFLE_R, scn.lifelong)
    # min separation between the real collision bodies (metrics' version uses the 0.22 m circle)
    m["min_separation"] = log["body_gap"]
    n = meta["n"]
    t_goal = np.full(n, meta["timeout"])
    for t, i in ep["goal_events"]:
        t_goal[int(i)] = min(t_goal[int(i)], t)
    ideal = np.array([ideal_time(planner, task["starts"][i], task["goals"][i])[0] for i in range(n)])
    m.update(world=w, task=meta["task"], n=n, ratio=t_goal / ideal,
             makespan_ratio=(m["makespan"] / ideal.max()) if m["success"] else np.nan,
             rtf=float(ep["rtf"]) if "rtf" in ep else np.nan,
             missed=int(ep["missed"].sum()) if "missed" in ep else -1,
             stalls=ep["stalls"].tolist() if "stalls" in ep else None,
             retries=ep["retries"].tolist())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--md")
    a = ap.parse_args()
    cache, eps = {}, []
    for f in sorted(glob.glob(os.path.join(a.dir, "*.npz"))):
        eps.append(episode(f, cache))
    lines = ["| world | robots | episodes | success | deadlock | robots reached | makespan / ideal "
             "(median, successes) | robot time / ideal (median) | contacts | min body gap (m) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for m in eps:
        groups.setdefault((m["world"], m["n"]), []).append(m)
    for (w, n), g in sorted(groups.items()):
        k = len(g)
        s = sum(m["success"] for m in g); d = sum(m["deadlock"] for m in g)
        sl, sh = wilson(s, k); dl, dh = wilson(d, k)
        ms = [m["makespan_ratio"] for m in g if m["success"]]
        r = np.concatenate([m["ratio"] for m in g])
        mk = f"{np.median(ms):.2f}" if ms else "–"
        lines.append(
            f"| {w} | {n} | {k} | {s}/{k} ({sl:.0%}–{sh:.0%}) | **{d}/{k}** ({dl:.0%}–{dh:.0%}) | "
            f"{np.mean([m['frac_reached'] for m in g]):.0%} | {mk} | {np.median(r):.2f} | "
            f"{sum(m['collisions'] for m in g)} | {min(m['min_separation'] for m in g):.2f} |")
    k = len(eps)
    if k:
        s = sum(m["success"] for m in eps); d = sum(m["deadlock"] for m in eps)
        lines.append(f"| **all** | | {k} | {s}/{k} ({wilson(s, k)[0]:.0%}–{wilson(s, k)[1]:.0%}) | "
                     f"**{d}/{k}** ({wilson(d, k)[0]:.0%}–{wilson(d, k)[1]:.0%}) | "
                     f"{np.mean([m['frac_reached'] for m in eps]):.0%} | | | "
                     f"{sum(m['collisions'] for m in eps)} | |")
    lines += ["", "Per episode:", "",
              "| episode | success | deadlock | reached | stall events (metric) | time / ideal per robot "
              "| ctrl stalls | aborts | missed cycles | RTF |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in eps:
        lines.append(f"| {m['world']} {m['task']} | {m['success']} | {m['deadlock']} | "
                     f"{m['frac_reached']:.0%} | {m['stall_events']} | "
                     f"{' '.join(f'{x:.1f}' for x in m['ratio'])} | {m['stalls']} | {m['retries']} | "
                     f"{m['missed']} | {m['rtf']:.2f} |")
    rtf = [m["rtf"] for m in eps if not np.isnan(m["rtf"])]
    if rtf:
        lines += ["", f"Health: RTF min {min(rtf):.2f}, median {np.median(rtf):.2f}; missed control "
                      f"cycles total {sum(max(m['missed'], 0) for m in eps)}"]
    out = "\n".join(lines)
    print(out)
    if a.md:
        with open(a.md, "w") as f:
            f.write(out + "\n")


if __name__ == "__main__":
    main()
