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
from typing import Optional

import numpy as np

from .sim2d.controller import ControllerParams
from .sim2d.world import Action, Mode, Sim

B0_PARAMS = ControllerParams()

# Corridor width from which the local controller (no coordination) reliably passes two robots
# head-on (scripts/calibrate_pass_width.py). Calibrated to the controller, not to geometry.
PASS_WIDTH = {"burger": 1.1, "waffle": 1.8}
# Best of a 54-config grid search on held-out seeds (scripts/tune_b1.py, 2026-11-29):
# success 0.44 -> 0.78, lifelong throughput 157 -> 357 goals/h vs. defaults, 0 collisions.
B1_PARAMS = ControllerParams(PathFollow=3.0, PathAlign=0.5, Obstacles=0.5, collision_margin=0.05)
# B1 is tuned per robot (scripts/tune_b1.py --robot ...); burger = the values above
B1_BY_ROBOT = {"burger": B1_PARAMS,
               # results/b1_tuning_waffle (widths 1.1 / 1.8, 4 robots, tuning seeds 100+)
               "waffle": ControllerParams(PathFollow=8.0, PathAlign=2.0, Obstacles=0.5, collision_margin=0.05)}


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
    # None -> per robot: PASS_WIDTH[robot]
    pass_width: Optional[float] = None
    width_metric: str = "passage"    # "passage" (local width map) | "clearance" (v1: 2 x point clearance)
    # lateral distance at which a waiting robot is out of the way; None -> 2 r + 0.19 (0.40 m burger)
    off_path: Optional[float] = None

    def reset(self, sim: Sim):
        if self.pass_width is None:
            self.pass_width = PASS_WIDTH[sim.spec.name]
            if self.pass_width is None:
                raise ValueError(f"pass_width not calibrated for {sim.spec.name} "
                                 "(scripts/calibrate_pass_width.py --robot ...)")
        if self.off_path is None:
            self.off_path = 2 * sim.spec.radius + 0.19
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


def free_gap_below(free, lab, u, v, gap_cells: int) -> bool:
    """True if passage cores u and v are within gap_cells of each other walking through free
    space (geodesic dilation), i.e. they form one junction rather than separate aisles."""
    from scipy.ndimage import binary_dilation
    reach = lab == u
    target = lab == v
    for _ in range(gap_cells):
        reach = binary_dilation(reach) & free
        if (reach & target).any():
            return True
    return False


def conflict_zones(scn, robot_radius: float, pass_width: float, margin: float,
                   min_area: float = 0.08, merge_touching: bool = True, merge_gap: float = 0.7):
    """Label narrow passages (local width < pass_width) as conflict zones, padded by `margin`.
    Tiny fragments (room corners) are dropped, and padding is assigned to the nearest
    passage so neighbouring aisles stay separate zones."""
    from scipy.ndimage import distance_transform_edt, label
    cache = scn.__dict__.setdefault("_zone_cache", {})
    key = (robot_radius, pass_width, margin, min_area, merge_touching, merge_gap)
    if key in cache:
        return cache[key]
    free = scn.clearance > robot_radius
    narrow = free & (scn.passage_width() < pass_width)
    lab, n = label(narrow)
    areas = np.bincount(lab.ravel(), minlength=n + 1) * scn.res ** 2
    keep = areas >= min_area
    keep[0] = False
    remap = np.cumsum(keep) * keep
    lab = remap[lab]
    n = int(keep.sum())
    d, (iy, ix) = distance_transform_edt(lab == 0, return_indices=True)
    zones = np.where(free & (d * scn.res <= margin), lab[iy, ix], 0)
    if merge_touching and n > 1:
        # passages whose padded regions touch AND whose cores are < merge_gap apart through free
        # space form one zone: the four arms of a junction whose centre is slightly wider than
        # pass_width. Neighbouring shelf aisles (~1 m apart around the shelf end) stay separate.
        parent = list(range(n + 1))
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a_, b_ in ((zones[:, :-1], zones[:, 1:]), (zones[:-1], zones[1:])):
            m = (a_ > 0) & (b_ > 0) & (a_ != b_)
            for u, v in set(zip(a_[m].tolist(), b_[m].tolist())):
                if free_gap_below(free, lab, u, v, int(round(merge_gap / scn.res))):
                    parent[find(u)] = find(v)
        roots = np.array([find(k) for k in range(n + 1)])
        uniq = {r: i for i, r in enumerate(sorted(set(roots[1:].tolist())), 1)}
        remap2 = np.array([0] + [uniq[r] for r in roots[1:]])
        zones, lab = remap2[zones], remap2[lab]
        n = len(uniq)
    cache[key] = (zones, lab, n)
    return cache[key]


@dataclass
class TrafficLight:
    """B3: Virtual-traffic-light style arbiter (after Gupta et al., arXiv 2511.07811).

    Narrow passages (local width < pass_width) become conflict zones, dilated by `margin`
    into free space so waiting robots stand clear of the mouth. A central arbiter grants
    zones first-come-first-served; with `share_same_dir` robots entering in the same
    direction may share a zone (platooning). A robot without a grant stops at the zone
    boundary. Paths are untouched; the arbiter only says stop/go.

    Known limitation: zones come from the local-width map, so very short pinch points
    (a 0.2 m-deep doorway) and junction centres slightly wider than pass_width are not
    zones; B3 then behaves like B0 there.
    """
    pass_width: Optional[float] = None   # None -> PASS_WIDTH[robot]
    margin: float = 0.6
    lookahead: float = 4.0
    stop_dist: float = 0.3
    share_same_dir: bool = True

    def reset(self, sim: Sim):
        if self.pass_width is None:
            self.pass_width = PASS_WIDTH[sim.spec.name]
            if self.pass_width is None:
                raise ValueError(f"pass_width not calibrated for {sim.spec.name} "
                                 "(scripts/calibrate_pass_width.py --robot ...)")
        self.labels, self.core, self.n_zones = conflict_zones(
            sim.scn, sim.spec.radius, self.pass_width, self.margin)
        self.holders: dict[int, dict[int, np.ndarray]] = {}   # zone -> {robot: travel dir}
        self.queue: dict[int, list[int]] = {}                 # zone -> FIFO of requesters

    def _lookup(self, grid, sim: Sim, pts) -> np.ndarray:
        res = sim.scn.res
        pts = np.atleast_2d(pts)
        ix = np.clip((pts[:, 0] / res).astype(int), 0, grid.shape[1] - 1)
        iy = np.clip((pts[:, 1] / res).astype(int), 0, grid.shape[0] - 1)
        return grid[iy, ix]

    def _target(self, sim: Sim, i: int):
        """Zone the robot needs next that it does not hold yet: (zone, dist, direction)."""
        p = path_ahead(sim, i, self.lookahead)
        z = self._lookup(self.labels, sim, p)
        tang = _tangents(p) if len(p) > 1 else np.zeros_like(p)
        dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        for k in range(len(p)):
            if z[k] and i not in self.holders.get(int(z[k]), {}):
                return int(z[k]), float(dist[k]), tang[min(k, len(tang) - 1)]
        return None, None, None

    def _can_grant(self, sim: Sim, i: int, zid: int, tdir: np.ndarray) -> bool:
        hs = self.holders.get(zid, {})
        q = self.queue.get(zid, [])
        same = lambda d: float(np.dot(d, tdir)) > 0.5
        if hs and not (self.share_same_dir and all(same(d) for d in hs.values())):
            return False
        ahead = q[:q.index(i)] if i in q else q
        if not hs:
            return not ahead
        # zone held by my direction: join unless an opposing robot queued before me
        return all(same(self._dir_for(sim, j, zid)) for j in ahead)

    def _dir_for(self, sim: Sim, j: int, zid: int) -> np.ndarray:
        z, _, t = self._target(sim, j)
        return t if z == zid else np.zeros(2)

    def act(self, sim: Sim):
        n = sim.n
        actions = np.full(n, Action.PROCEED, dtype=int)
        pos = np.array([r.pose[:2] for r in sim.robots])
        cur = self._lookup(self.labels, sim, pos)
        in_core = self._lookup(self.core, sim, pos) > 0
        # 1. releases: done, or left the zone and it is no longer on the path ahead
        for zid, hs in self.holders.items():
            for i in list(hs):
                r = sim.robots[i]
                if r.mode == Mode.DONE:
                    del hs[i]
                    continue
                ahead = self._lookup(self.labels, sim, path_ahead(sim, i, 1.0))
                if cur[i] != zid and zid not in ahead:
                    del hs[i]
        for q in self.queue.values():
            q[:] = [j for j in q if sim.robots[j].mode != Mode.DONE]
        # 2. robots already inside a narrow core must be allowed to finish
        for i, r in enumerate(sim.robots):
            if r.mode != Mode.DONE and cur[i] and in_core[i]:
                hs = self.holders.setdefault(int(cur[i]), {})
                if i not in hs:
                    p = path_ahead(sim, i, 0.5)
                    hs[i] = _tangents(p)[0] if len(p) > 1 else np.array([np.cos(r.pose[2]), np.sin(r.pose[2])])
                    q = self.queue.get(int(cur[i]), [])
                    if i in q:
                        q.remove(i)
        # 3. requests / grants
        for i, r in enumerate(sim.robots):
            if r.mode == Mode.DONE:
                continue
            zid, dist, tdir = self._target(sim, i)
            if zid is None:
                continue
            q = self.queue.setdefault(zid, [])
            if i not in q:
                q.append(i)
            if self._can_grant(sim, i, zid, tdir):
                q.remove(i)
                self.holders.setdefault(zid, {})[i] = tdir
            elif dist < self.stop_dist:
                actions[i] = Action.YIELD_WAIT
        return actions, None


class NoCoordinator:
    def reset(self, sim):
        pass

    def act(self, sim):
        return np.zeros(sim.n, int), None


def make(method: str, robot: str = "burger"):
    """Return (coordinator, base_params)."""
    B1_PARAMS = B1_BY_ROBOT[robot]
    if B1_PARAMS is None and method in ("B1", "B2t", "B3t"):
        raise ValueError(f"B1 is not tuned for {robot} yet (scripts/tune_b1.py --robot {robot})")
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
    # rule-based coordinators on top of the tuned controller (fair comparison for the
    # full model, which also adapts parameters)
    if method == "B2t":
        return PriorityYield(), B1_PARAMS
    if method == "B3t":
        return TrafficLight(), B1_PARAMS
    if method == "B3":
        return TrafficLight(), B0_PARAMS
    if method == "B3_strict":  # one robot per zone at a time
        return TrafficLight(share_same_dir=False), B0_PARAMS
    if method.startswith("B2:"):  # ablation spec, e.g. "B2:pass_width=0.55,platoon=0"
        kw = {}
        for item in method[3:].split(","):
            k, v = item.split("=")
            kw[k] = (bool(int(v)) if k in ("platoon", "commit_rule") else
                     v if k == "width_metric" else float(v))
        return PriorityYield(**kw), B0_PARAMS
    raise KeyError(method)
