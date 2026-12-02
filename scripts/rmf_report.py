"""Open-RMF alone vs navRl alone in Gazebo (output of gz_rmf_batch.sh), per condition.

python scripts/rmf_report.py results/gazebo/rmf_wh8 [--md docs/rmf_table.md]

Conditions: A all robots in Open-RMF; B 2 foreign plain-Nav2 robots (1 at 4 robots);
C 30 % of robot state updates (Open-RMF) or neighbour messages (navRl) lost; D = B + C. "robots reached" counts all robots, foreign included.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from a2_report import episode, wilson  # noqa: E402

COND = {"A": "all integrated", "B": "foreign robots", "C": "30 % state loss", "D": "foreign + loss", "E": "foreign + no comms"}
NAME = {"rmf": "Open-RMF", "navrl": "navRl (no Open-RMF)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--md")
    ap.add_argument("--tol", type=float, default=0.3,
                    help="a robot is on its goal when within this distance of its goal (m), the same rule "
                         "for both methods: Nav2's goal tolerance (0.25) + 5 cm. Both drive the last "
                         "metres with Nav2, which stops anywhere inside its tolerance. 0: as logged")
    a = ap.parse_args()
    cache, tot = {}, {}
    for f in sorted(glob.glob(os.path.join(a.dir, "*_[ABCDE]_*.npz"))):
        stem = os.path.basename(f)[:-4]
        cond, method = stem.split("_")[-2:]
        m = episode(f, cache)
        z = np.load(f, allow_pickle=True)
        d = np.linalg.norm(z["pos"] - z["goals"][None, :, :2], axis=-1)           # (T, N)
        hit = d < a.tol
        m["frac_touched"] = float(hit.any(0).mean())
        # success: every robot parked on its goal at the same time at the end of the episode (the
        # runner ends an episode once all robots have been parked together for 2 s). Touching the
        # goal and leaving again does not count.
        m["frac_reached"] = float(hit[-1].mean())
        m["success"] = bool(hit[-1].all())
        if m["success"]:
            ok = hit.all(1)
            bad = np.where(~ok)[0]
            k = bad[-1] + 1 if len(bad) else 0
            m["makespan"] = float(z["t"][k])
        t = tot.setdefault((cond, method), {"n": 0, "s": 0, "fr": [], "ft": [], "mk": [], "c": 0, "gap": []})
        t["ft"].append(m["frac_touched"])
        t["n"] += 1; t["s"] += int(m["success"]); t["fr"].append(m["frac_reached"])
        t["c"] += m["collisions"]; t["gap"].append(m["min_separation"])
        if m["success"]:
            t["mk"].append(m["makespan"])
    lines = ["| condition | method | episodes | success (95 % CI) | robots on goal at end | touched goal | makespan (s, successes) | "
             "contacts | min body gap (m) |", "|---|---|---|---|---|---|---|---|---|"]
    for c in "ABCDE":
        for meth in ("rmf", "navrl"):
            if (c, meth) not in tot:
                continue
            t = tot[(c, meth)]
            lo, hi = wilson(t["s"], t["n"])
            mk = f"{np.mean(t['mk']):.0f}" if t["mk"] else "–"
            lines.append(f"| {c}: {COND[c]} | {NAME[meth]} | {t['n']} | {t['s']}/{t['n']} ({lo:.0%}–{hi:.0%}) | "
                         f"{np.mean(t['fr']):.0%} | {np.mean(t['ft']):.0%} | {mk} | {t['c']} | {min(t['gap']):.2f} |")
    out = "\n".join(lines)
    print(out)
    if a.md:
        open(a.md, "w").write(out + "\n")


if __name__ == "__main__":
    main()
