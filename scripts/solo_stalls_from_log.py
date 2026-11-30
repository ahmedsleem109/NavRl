"""Add per-robot `stalls` to solo results recorded before solo_check counted them.

A stall is a controller_server "Failed to make progress" line in the world's launch log. It is
assigned to the solo run whose wall-clock window (from the solo_check log line: end time and wall
duration) contains it. solo_check now counts stalls itself from /rosout; this is for older files.

usage: python scripts/solo_stalls_from_log.py <results.yaml> <launch.log> <solo_check.out>...
"""
import re
import sys

import yaml

RUN = re.compile(r"\[(\d+\.\d+)\] \[solo_check\]: \S+ (n\d+_s\d+) robot(\d+): \w+ t=[\d.]+s "
                 r"retries=\d+ (?:stalls=\d+ )?\(wall (\d+)s\)")
STALL = re.compile(r"\[(\d+\.\d+)\] \[robot0\.controller_server\]: Failed to make progress")


def main():
    res_path, log_path, outs = sys.argv[1], sys.argv[2], sys.argv[3:]
    windows = []  # (t_start, t_end, task, robot)
    for o in outs:
        for line in open(o):
            m = RUN.search(line)
            if m:
                t_end, wall = float(m[1]), float(m[4])
                windows.append((t_end - wall - 1.0, t_end, m[2], int(m[3])))
    stalls, orphan = {}, 0
    for line in open(log_path):
        m = STALL.search(line)
        if not m:
            continue
        t = float(m[1])
        hit = [w for w in windows if w[0] <= t <= w[1]]
        if len(hit) != 1:
            orphan += 1
            continue
        key = hit[0][2:]
        stalls[key] = stalls.get(key, 0) + 1
    res = yaml.safe_load(open(res_path))
    missing = 0
    for name, task in res.items():
        for r in task["robots"]:
            if not any(w[2] == name and w[3] == r["robot"] for w in windows):
                missing += 1
            r["stalls"] = stalls.get((name, r["robot"]), 0)
    with open(res_path, "w") as f:
        yaml.safe_dump(res, f, sort_keys=False)
    print(f"{res_path}: {sum(stalls.values())} stalls on {len(stalls)} runs, "
          f"{orphan} unassigned, {missing} runs without a log window")


if __name__ == "__main__":
    main()
