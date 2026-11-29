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
    release_hold: float = 1.0        # conflict must be gone this long before resuming

    def reset(self, sim: Sim):
        self.yield_to = [None] * sim.n
        self.clear_since = [None] * sim.n
        r = sim.spec.radius
        self.pass_width = 2 * r + 0.10   # centre-line clearance needed for two robots side by side
        self.off_path = 2 * r + 0.10

    # ----------------------------------------------------------------- geometry
    def _narrow(self, sim: Sim, pts: np.ndarray) -> np.ndarray:
        return sim.scn.clearance_at(pts) < self.pass_width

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
        return (0 if (self.commit_rule and self.committed(sim, i)) else 1, i)

    def safe_spot(self, sim: Sim, j: int, i: int) -> bool:
        """j may wait here if i can get past: wide enough, or off i's path."""
        rj = sim.robots[j]
        pi = path_ahead(sim, i, 6.0)
        d = np.linalg.norm(pi - rj.pose[:2], axis=1)
        if d.min() > self.off_path:
            return True
        # on i's path, but in open space away from the passage mouth: i can steer around
        wide = sim.scn.clearance_at(rj.pose[None, :2])[0] >= 4 * sim.spec.radius + 0.1
        narrow_i = self._narrow(sim, pi)
        return bool(wide and (not narrow_i.any() or d[narrow_i].min() > 0.8))

    # ----------------------------------------------------------------- policy
    def act(self, sim: Sim):
        n = sim.n
        self._keys = [self.priority_key(sim, i) for i in range(n)]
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
    raise KeyError(method)
