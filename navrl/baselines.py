"""Baseline coordinators.

B0  default Nav2 (no coordinator, default params)
B1  hand-tuned Nav2 (no coordinator, tuned params) -- params found by grid search
B2  rule-based priority yielding: ID-based right-of-way (+ optional "committed robot
    goes first" rule) and wait zones; the lower-priority robot backs off along its own
    trail to a spot wide enough for the other to pass, then waits.

B2 emits the *same* action set as the MARL policy (PROCEED / YIELD_WAIT / BACK_OFF), so
the comparison isolates the decision logic, not the actuation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sim2d.controller import ControllerParams
from .sim2d.world import Action, Mode, Sim

B0_PARAMS = ControllerParams()
# Placeholder until the Phase 1d grid search; slightly more aggressive path tracking.
B1_PARAMS = ControllerParams(PathFollow=6.0, PathAlign=1.0, Obstacles=1.0)


def path_ahead(sim: Sim, i: int, length: float = 3.0) -> np.ndarray:
    r = sim.robots[i]
    if r.mode == Mode.DONE or len(r.path) == 0:
        return r.pose[None, :2]
    return np.vstack([r.pose[None, :2], r.path[: int(length / 0.1)]])


def _tangents(p: np.ndarray) -> np.ndarray:
    if len(p) < 2:
        return np.zeros_like(p)
    t = np.gradient(p, axis=0)
    return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)


@dataclass
class PriorityYield:
    detect_dist: float = 3.0
    lookahead: float = 3.0
    commit_rule: bool = True
    platoon: bool = True             # same-direction followers inherit their leader's priority
    release_hold: float = 1.0        # conflict must be gone this long before resuming
    # Passage width below which a passage counts as single-lane. Calibrated to the local
    # controller, not to geometry: head-on passing is only reliable at width >= ~1.1 m
    # (scripts/calibrate_pass_width.py), although two robots fit in 0.42 m.
    pass_width: float = 1.1
    width_metric: str = "passage"    # "passage" (local width map) | "clearance" (v1: 2 x point clearance)
    off_path: float = 0.40           # lateral distance at which a waiting robot is out of the way

    def reset(self, sim: Sim):
        self.yield_to = [None] * sim.n
        self.clear_since = [None] * sim.n

    # ----------------------------------------------------------------- geometry
    def _width(self, sim: Sim, pts: np.ndarray) -> np.ndarray:
        if self.width_metric == "passage":
            return sim.scn.width_at(pts)
        return 2 * sim.scn.clearance_at(pts)

    def _narrow(self, sim: Sim, pts: np.ndarray) -> np.ndarray:
        return self._width(sim, pts) < self.pass_width

    def conflict(self, sim: Sim, i: int, j: int) -> bool:
        """Do i and j need the same narrow passage in opposing/crossing directions?"""
        ri, rj = sim.robots[i], sim.robots[j]
        if ri.mode == Mode.DONE or rj.mode == Mode.DONE:
            return False
        if np.linalg.norm(ri.pose[:2] - rj.pose[:2]) > self.detect_dist:
            return False
        pi, pj = path_ahead(sim, i, self.lookahead), path_ahead(sim, j, self.lookahead)
        d = np.linalg.norm(pi[:, None] - pj[None], axis=-1)
        close = d < self.off_path
        if not close.any():
            return False
        a, b = np.nonzero(close)
        narrow = self._narrow(sim, pi[a]) | self._narrow(sim, pj[b])
        if not narrow.any():
            return False
        ti, tj = _tangents(pi)[a[narrow]], _tangents(pj)[b[narrow]]
        dots = (ti * tj).sum(1)
        return bool(dots.min() < 0.5)  # opposing or crossing, not following

    def committed(self, sim: Sim, i: int) -> bool:
        """Inside (or at the mouth of) a narrow passage: narrow cells within 0.6 m behind or
        ahead along the robot's own trail/path. Robust at junction centres, which are wider
        than the arms."""
        r = sim.robots[i]
        if r.mode == Mode.DONE:
            return False
        local = [r.pose[None, :2], path_ahead(sim, i, 0.6)]
        if len(r.trail) > 1:
            local.append(np.array(r.trail[-6:]))
        return bool(self._narrow(sim, np.vstack(local)).any())

    def priority_key(self, sim: Sim, i: int):
        return (0 if (self.commit_rule and self.committed(sim, i)) else 1, i, 0)

    def following(self, sim: Sim, j: int, i: int) -> bool:
        """j drives behind i in the same direction (i lies on j's path ahead, aligned)."""
        ri, rj = sim.robots[i], sim.robots[j]
        if ri.mode == Mode.DONE or rj.mode == Mode.DONE:
            return False
        pj = path_ahead(sim, j, self.lookahead)
        d = np.linalg.norm(pj - ri.pose[:2], axis=1)
        k = int(np.argmin(d))
        if d[k] > self.off_path or k == 0:
            return False
        pi = path_ahead(sim, i, 1.0)
        if len(pi) < 2:
            return False
        return bool((_tangents(pj)[k] * _tangents(pi)[0]).sum() > 0.7)

    def compute_keys(self, sim: Sim):
        keys = [self.priority_key(sim, i) for i in range(sim.n)]
        if self.platoon and self.commit_rule:
            for _ in range(2):  # propagate along chains of followers
                for j in range(sim.n):
                    for i in range(sim.n):
                        if i != j and keys[i][0] == 0 and self.following(sim, j, i):
                            cand = (0, keys[i][1], keys[i][2] + 1)
                            if cand < keys[j]:
                                keys[j] = cand
        return keys

    def safe_spot(self, sim: Sim, j: int, i: int) -> bool:
        """j may wait here if i can get past: wide enough, or off i's path."""
        rj = sim.robots[j]
        pi = path_ahead(sim, i, 6.0)
        d = np.linalg.norm(pi - rj.pose[:2], axis=1)
        if d.min() > self.off_path:
            return True
        # on i's path, but in open space away from the passage mouth: i can steer around
        wide = self._width(sim, rj.pose[None, :2])[0] >= self.pass_width
        narrow_i = self._narrow(sim, pi)
        return bool(wide and (not narrow_i.any() or d[narrow_i].min() > 0.8))

    # ----------------------------------------------------------------- policy
    def act(self, sim: Sim):
        n = sim.n
        self._keys = self.compute_keys(sim)
        actions = np.full(n, Action.PROCEED, dtype=int)
        for j in range(n):
            # find the highest-priority robot j must yield to
            blockers = [i for i in range(n) if i != j and
                        self._keys[i] < self._keys[j] and
                        self.conflict(sim, i, j)]
            # keep yielding to the previous robot until the conflict has cleared for a while
            prev = self.yield_to[j]
            if prev is not None and prev not in blockers:
                if self.clear_since[j] is None:
                    self.clear_since[j] = sim.t
                if sim.t - self.clear_since[j] < self.release_hold:
                    blockers = [prev]
            if not blockers:
                self.yield_to[j] = None
                self.clear_since[j] = None
                continue
            i = min(blockers, key=lambda b: self._keys[b])
            if i != prev:
                self.clear_since[j] = None
            self.yield_to[j] = i
            actions[j] = Action.YIELD_WAIT if self.safe_spot(sim, j, i) else Action.BACK_OFF
        return actions, None


class NoCoordinator:
    def reset(self, sim):
        pass

    def act(self, sim):
        return np.zeros(sim.n, int), None


def make(method: str):
    """Return (coordinator, base_params)."""
    if method == "B0":
        return None, B0_PARAMS
    if method == "B1":
        return None, B1_PARAMS
    if method == "B2":
        return PriorityYield(), B0_PARAMS
    if method == "B2_id":  # strict ID priority, no commit rule
        return PriorityYield(commit_rule=False), B0_PARAMS
    if method == "B2_v1":  # Phase 1a version: geometric narrow threshold, no platooning
        return PriorityYield(platoon=False, pass_width=0.62, off_path=0.31,
                             width_metric="clearance"), B0_PARAMS
    if method.startswith("B2:"):  # ablation spec, e.g. "B2:pass_width=0.55,platoon=0"
        kw = {}
        for item in method[3:].split(","):
            k, v = item.split("=")
            kw[k] = (bool(int(v)) if k in ("platoon", "commit_rule") else
                     v if k == "width_metric" else float(v))
        return PriorityYield(**kw), B0_PARAMS
    raise KeyError(method)
