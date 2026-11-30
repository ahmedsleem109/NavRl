"""Learned policy vs plain Nav2 in Gazebo on the same tasks (output of gz_policy_batch.sh).

python scripts/r9_report.py results/gazebo/r9_n4 [--md docs/r9_table.md]
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from a2_report import episode, wilson  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--md")
    a = ap.parse_args()
    cache, rows = {}, {}
    for f in sorted(glob.glob(os.path.join(a.dir, "*.npz"))):
        method = f.rsplit("_", 1)[1][:-4]
        m = episode(f, cache)
        rows.setdefault(m["task"], {})[method] = m
    lines = ["| task | method | all reached | robots reached | makespan (s) | contacts | min body gap (m) |",
             "|---|---|---|---|---|---|---|"]
    tot = {}
    for task in sorted(rows):
        for method in ("nav2", "learned"):
            if method not in rows[task]:
                continue
            m = rows[task][method]
            t = tot.setdefault(method, {"n": 0, "s": 0, "fr": [], "mk": [], "c": 0, "gap": []})
            t["n"] += 1; t["s"] += int(m["success"]); t["fr"].append(m["frac_reached"])
            t["c"] += m["collisions"]; t["gap"].append(m["min_separation"])
            if m["success"]:
                t["mk"].append(m["makespan"])
            lines.append(f"| {task} | {method} | {'yes' if m['success'] else 'no'} | {m['frac_reached']:.0%} | "
                         f"{m['makespan']:.0f} | {m['collisions']} | {m['min_separation']:.2f} |"
                         if m["success"] else
                         f"| {task} | {method} | no | {m['frac_reached']:.0%} | – | {m['collisions']} | "
                         f"{m['min_separation']:.2f} |")
    lines += ["", "| method | episodes | success (95 % CI) | robots reached | makespan (mean, successes) | "
                  "contacts | min body gap |", "|---|---|---|---|---|---|---|"]
    for method in ("nav2", "learned"):
        if method not in tot:
            continue
        t = tot[method]
        lo, hi = wilson(t["s"], t["n"])
        mk = f"{np.mean(t['mk']):.0f} s" if t["mk"] else "–"
        lines.append(f"| {'plain Nav2' if method == 'nav2' else 'learned + Nav2'} | {t['n']} | "
                     f"{t['s']}/{t['n']} ({lo:.0%}–{hi:.0%}) | {np.mean(t['fr']):.0%} | {mk} | {t['c']} | "
                     f"{min(t['gap']):.2f} |")
    out = "\n".join(lines)
    print(out)
    if a.md:
        open(a.md, "w").write(out + "\n")


if __name__ == "__main__":
    main()
