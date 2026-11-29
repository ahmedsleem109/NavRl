"""Episode metrics. Shared by the 2D env and the Gazebo rosbag pipeline: both produce the
same log arrays (t, pos, v, d2g, goal_idx, active) plus goal/collision event lists.
"""
from __future__ import annotations

import numpy as np


def deadlock_events(t, pos, d2g, goal_idx, active, stall_time=20.0, near_dist=1.0,
                    min_progress=0.1):
    """Stall: a robot makes < min_progress of geodesic progress to its goal for
    stall_time seconds while within near_dist of another robot and still active.
    Returns a list of (t_start, robot, duration, resolved)."""
    T, N = d2g.shape
    events = []
    best = d2g[0].copy()
    since = np.full(N, t[0])
    flagged = np.zeros(N, bool)
    open_ev: list = []
    for k in range(1, T):
        reset = goal_idx[k] != goal_idx[k - 1]
        best[reset] = d2g[k, reset]
        since[reset] = t[k]
        flagged[reset] = False
        improved = d2g[k] < best - min_progress
        best = np.where(improved, d2g[k], best)
        since = np.where(improved | ~active[k], t[k], since)
        flagged &= ~improved
        dist = np.linalg.norm(pos[k][:, None] - pos[k][None], axis=-1)
        np.fill_diagonal(dist, np.inf)
        near = dist.min(1) < near_dist
        # close open stalls that just resolved
        for e in open_ev:
            i = e[1]
            if e[3] is None and (improved[i] or reset[i] or not active[k, i]):
                e[2], e[3] = float(t[k] - e[0]), True
        new = (t[k] - since >= stall_time) & near & active[k] & ~flagged
        for i in np.nonzero(new)[0]:
            ev = [float(since[i]), int(i), None, None]
            open_ev.append(ev)
            events.append(ev)
        flagged |= new
    for e in open_ev:
        if e[3] is None:
            e[2], e[3] = float(t[-1] - e[0]), False
    return [tuple(e) for e in events]


def episode_metrics(log: dict, robot_radius: float, lifelong: bool, horizon: float = 0.0,
                    deadlock_time: float = 60.0) -> dict:
    t, pos, v = log["t"], log["pos"], log["v"]
    N = pos.shape[1]
    goals = log["events"]["goal"]
    dl = deadlock_events(t, pos, log["d2g"], log["goal_idx"], log["active"])
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
    iu = np.triu_indices(N, 1)
    min_sep = float(dist[:, iu[0], iu[1]].min() - 2 * robot_radius) if N > 1 else np.nan
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.05
    acc = np.diff(v, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    duration = float(t[-1] + dt) if len(t) else 0.0
    m = {
        "n_robots": N,
        # deadlock: a stall that never resolves, or lasts >= deadlock_time
        "deadlock": int(any((not res) or dur >= deadlock_time for _, _, dur, res in dl)),
        "stall_events": len(dl),
        "collisions": len(log["events"]["collision"]),
        "min_separation": min_sep,
        "jerk_rms": float(np.sqrt((jerk ** 2).mean())) if len(jerk) else 0.0,
        "goals": len(goals),
        "throughput_per_h": len(goals) / max(duration, 1e-9) * 3600.0,
    }
    if lifelong:
        m["success"] = np.nan
        m["makespan"] = np.nan
    else:
        reached = {r for _, r in goals}
        m["success"] = int(len(reached) == N)
        m["makespan"] = max(tt for tt, _ in goals) if m["success"] else np.nan
        m["frac_reached"] = len(reached) / N
    return m


def mean_ci(x, conf=0.95):
    """Mean and half-width of a t-based confidence interval."""
    from scipy import stats
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), np.nan
    h = stats.sem(x) * stats.t.ppf((1 + conf) / 2, len(x) - 1)
    return float(x.mean()), float(h)
