"""Global planner: Dijkstra over an 8-connected grid with an inflation-style cost
(like NavFn on an inflated costmap). Robots do NOT see each other here, as in Nav2's
global planner with a static map.

Planning from the goal gives a geodesic distance field that we reuse as the progress
measure ("distance to goal along free space").
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .maps import Scenario


class GridPlanner:
    def __init__(self, scn: Scenario, robot_radius: float, stride: int = 2,
                 inflation_pref: float = 0.45, inflation_weight: float = 3.0):
        self.scn = scn
        self.res = scn.res * stride
        self.stride = stride
        clear = scn.clearance[stride // 2::stride, stride // 2::stride]
        self.shape = clear.shape
        self.clear = clear
        self.free = clear > robot_radius + 0.02
        cost = 1.0 + inflation_weight * np.clip((inflation_pref - clear) / inflation_pref, 0, 1)
        self._build_graph(cost)
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _build_graph(self, cost):
        h, w = self.shape
        idx = np.arange(h * w).reshape(h, w)
        rows, cols, vals = [], [], []
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            y0, y1 = max(0, -dy), h - max(0, dy)
            x0, x1 = max(0, -dx), w - max(0, dx)
            a = idx[y0:y1, x0:x1]
            b = idx[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            ok = self.free[y0:y1, x0:x1] & self.free[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            if dx and dy:  # no diagonal corner cutting
                ok &= self.free[y0 + dy:y1 + dy, x0:x1] & self.free[y0:y1, x0 + dx:x1 + dx]
            step = np.hypot(dx, dy) * self.res
            c = step * 0.5 * (cost[y0:y1, x0:x1] + cost[y0 + dy:y1 + dy, x0 + dx:x1 + dx])
            rows.append(a[ok]); cols.append(b[ok]); vals.append(c[ok])
        r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals)
        self._edges = (r, c, v)
        self.graph = csr_matrix((np.concatenate([v, v]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                                shape=(h * w, h * w))

    # ----------------------------------------------------------------- helpers
    def cell(self, p) -> int:
        ix = int(np.clip(p[0] / self.res, 0, self.shape[1] - 1))
        iy = int(np.clip(p[1] / self.res, 0, self.shape[0] - 1))
        if not self.free[iy, ix]:  # snap to nearest free cell
            fy, fx = np.nonzero(self.free)
            k = np.argmin((fy - iy) ** 2 + (fx - ix) ** 2)
            iy, ix = fy[k], fx[k]
        return iy * self.shape[1] + ix

    def xy(self, cells) -> np.ndarray:
        cells = np.asarray(cells)
        iy, ix = np.divmod(cells, self.shape[1])
        return np.column_stack([(ix + 0.5) * self.res, (iy + 0.5) * self.res])

    def field(self, goal) -> tuple[np.ndarray, np.ndarray]:
        g = self.cell(goal)
        if g not in self._cache:
            d, pred = dijkstra(self.graph, directed=False, indices=g, return_predecessors=True)
            self._cache[g] = (d, pred)
        return self._cache[g]

    def geodesic(self, goal, pts: np.ndarray) -> np.ndarray:
        """Geodesic (cost-free-ish) distance from pts to goal; uses the cost field."""
        d, _ = self.field(goal)
        pts = np.atleast_2d(pts)
        ix = np.clip((pts[:, 0] / self.res).astype(int), 0, self.shape[1] - 1)
        iy = np.clip((pts[:, 1] / self.res).astype(int), 0, self.shape[0] - 1)
        out = d[iy * self.shape[1] + ix]
        # fall back to euclid for cells off the graph (inside inflation)
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = np.linalg.norm(pts[bad] - np.asarray(goal), axis=1) + 5.0
        return out

    def plan(self, start, goal) -> np.ndarray | None:
        d, pred = self.field(goal)
        s = self.cell(start)
        if not np.isfinite(d[s]):
            return None
        cells = [s]
        while pred[cells[-1]] >= 0:
            cells.append(pred[cells[-1]])
        pts = self.xy(cells)
        pts[0] = start[:2]
        pts[-1] = goal[:2]
        return resample(pts, 0.1)

    def plan_avoiding(self, start, goal, obstacles, radius: float, penalty: float = 50.0):
        """Plan treating given points as (soft) temporary obstacles, like a global costmap
        obstacle layer. Not cached."""
        r, c, v = self._edges
        if len(obstacles):
            xy_r, xy_c = self.xy(r), self.xy(c)
            obs = np.asarray(obstacles)
            near = np.zeros(len(r), bool)
            for o in obs:
                near |= (np.linalg.norm(xy_r - o, axis=1) < radius) | (np.linalg.norm(xy_c - o, axis=1) < radius)
            v = np.where(near, v * penalty, v)
        h, w = self.shape
        g = csr_matrix((np.concatenate([v, v]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                       shape=(h * w, h * w))
        gs = self.cell(goal)
        d, pred = dijkstra(g, directed=False, indices=gs, return_predecessors=True)
        s = self.cell(start)
        if not np.isfinite(d[s]):
            return None
        cells = [s]
        while pred[cells[-1]] >= 0:
            cells.append(pred[cells[-1]])
        pts = self.xy(cells)
        pts[0] = start[:2]
        pts[-1] = goal[:2]
        return resample(pts, 0.1)

    def plan_from(self, start, limit: float):
        """Dijkstra from a start (for yield-spot search). Returns (dist, pred)."""
        s = self.cell(start)
        return dijkstra(self.graph, directed=False, indices=s, return_predecessors=True,
                        limit=limit)

    def path_from_tree(self, start, pred, target_cell) -> np.ndarray:
        cells = [target_cell]
        while pred[cells[-1]] >= 0:
            cells.append(pred[cells[-1]])
        pts = self.xy(cells[::-1])
        pts[0] = start[:2]
        return resample(pts, 0.1)


def resample(pts: np.ndarray, ds: float) -> np.ndarray:
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return pts[:1]
    n = max(2, int(np.ceil(s[-1] / ds)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])
