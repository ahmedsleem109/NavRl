"""Scenario maps, parameterized by passage width.

The same builders will later export PGM/YAML + Gazebo worlds, so the 2D env and Gazebo
share a single geometric source of truth.

Grid convention: ``grid[iy, ix]``; True = occupied. World (x, y) of cell centre is
``((ix + 0.5) * res, (iy + 0.5) * res)``; the map origin is (0, 0).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

Rect = tuple[float, float, float, float]  # x0, y0, x1, y1 (metres)

RES = 0.05
WALL = 0.2  # outer wall thickness


@dataclass
class Scenario:
    name: str
    width: float
    grid: np.ndarray
    res: float
    # Each "side" is a list of rects where robots of that side can start / end.
    sides: list[list[Rect]]
    # side index -> goal side index (single-shot tasks)
    goal_side: Callable[[int], int]
    lifelong: bool = False
    # regions for lifelong goal sampling (pick stations)
    goal_regions: list[Rect] = field(default_factory=list)
    clearance: Optional[np.ndarray] = None  # metres to nearest occupied cell
    # Keep goals clear of *all* starts, not only of other goals. Otherwise a goal can sit on a
    # robot that is still waiting at its start (with 4 waffles: 80 % of corridor tasks had a goal
    # within 0.5 m of another start, which makes them near-unsolvable for any policy).
    # False keeps the original burger tasks reproducible.
    goals_clear_of_starts: bool = False

    def __post_init__(self):
        if self.clearance is None:
            self.clearance = distance_transform_edt(~self.grid) * self.res

    @property
    def size(self) -> tuple[float, float]:
        return self.grid.shape[1] * self.res, self.grid.shape[0] * self.res

    # ------------------------------------------------------------------ sampling
    def _sample_in(self, rects: list[Rect], rng, n: int, taken: list, min_clear: float,
                   min_sep: float, max_tries: int = 5000) -> list[np.ndarray]:
        out = []
        areas = np.array([(r[2] - r[0]) * (r[3] - r[1]) for r in rects])
        p = areas / areas.sum()
        for _ in range(max_tries):
            if len(out) == n:
                break
            r = rects[rng.choice(len(rects), p=p)]
            pt = np.array([rng.uniform(r[0], r[2]), rng.uniform(r[1], r[3])])
            if self.clearance_at(pt) < min_clear:
                continue
            if any(np.linalg.norm(pt - q) < min_sep for q in taken + out):
                continue
            out.append(pt)
        if len(out) < n:
            raise RuntimeError(f"{self.name}: could not place {n} points")
        return out

    def sample_task(self, n: int, rng: np.random.Generator, robot_radius: float):
        """Return starts (n, 3: x, y, yaw) and goals (n, 2)."""
        min_clear = robot_radius + 0.1
        min_sep = 4 * robot_radius + 0.1
        n_sides = len(self.sides)
        side_of = [i % n_sides for i in range(n)]
        starts, goals = [], []
        for s in range(n_sides):
            idx = [i for i in range(n) if side_of[i] == s]
            if idx:
                starts_s = self._sample_in(self.sides[s], rng, len(idx), starts, min_clear, min_sep)
                starts.extend(starts_s)
        # re-order to robot index order
        order = [i for s in range(n_sides) for i in range(n) if side_of[i] == s]
        start_arr = np.zeros((n, 2))
        for k, i in enumerate(order):
            start_arr[i] = starts[k]
        goal_arr = np.zeros((n, 2))
        placed: list[np.ndarray] = []
        avoid_starts = [p for p in start_arr] if self.goals_clear_of_starts else []
        for s in range(n_sides):
            idx = [i for i in range(n) if side_of[i] == s]
            if not idx:
                continue
            g = self._sample_in(self.sides[self.goal_side(s)], rng, len(idx), placed + avoid_starts,
                                min_clear, min_sep)
            placed.extend(g)
            for i, gi in zip(idx, g):
                goal_arr[i] = gi
        d = goal_arr - start_arr
        yaw = np.arctan2(d[:, 1], d[:, 0])
        return np.column_stack([start_arr, yaw]), goal_arr

    def sample_goal(self, rng, robot_radius: float, avoid: list[np.ndarray]) -> np.ndarray:
        regions = self.goal_regions or [r for side in self.sides for r in side]
        return self._sample_in(regions, rng, 1, list(avoid), robot_radius + 0.1,
                               4 * robot_radius)[0]

    def passage_width(self, radius: float = 0.55) -> np.ndarray:
        """Local passage width per cell: 2 x the largest clearance within `radius`. In a
        corridor this is its true width everywhere (also next to a wall); in a room it is
        large even right next to a wall, unlike raw clearance."""
        key = round(radius, 3)
        cache = self.__dict__.setdefault("_pw_cache", {})
        if key not in cache:
            k = int(np.ceil(radius / self.res))
            yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
            fp = (xx ** 2 + yy ** 2) <= k * k
            cache[key] = 2 * maximum_filter(self.clearance, footprint=fp)
        return cache[key]

    def width_at(self, pts: np.ndarray, radius: float = 0.55) -> np.ndarray:
        pts = np.asarray(pts)
        ix = np.clip((pts[..., 0] / self.res).astype(int), 0, self.grid.shape[1] - 1)
        iy = np.clip((pts[..., 1] / self.res).astype(int), 0, self.grid.shape[0] - 1)
        return self.passage_width(radius)[iy, ix]

    def clearance_at(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts)
        ix = np.clip((pts[..., 0] / self.res).astype(int), 0, self.grid.shape[1] - 1)
        iy = np.clip((pts[..., 1] / self.res).astype(int), 0, self.grid.shape[0] - 1)
        return self.clearance[iy, ix]

    def export_pgm(self, path_stem: str) -> None:
        """Write Nav2-compatible map (PGM + YAML)."""
        img = np.where(self.grid, 0, 254).astype(np.uint8)[::-1]  # PGM rows top-down
        h, w = img.shape
        with open(path_stem + ".pgm", "wb") as f:
            f.write(f"P5\n{w} {h}\n255\n".encode())
            f.write(img.tobytes())
        name = path_stem.split("/")[-1]
        with open(path_stem + ".yaml", "w") as f:
            f.write(f"image: {name}.pgm\nresolution: {self.res}\norigin: [0.0, 0.0, 0.0]\n"
                    "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\nmode: trinary\n")


class _Canvas:
    def __init__(self, w: float, h: float, res: float = RES):
        self.res = res
        self.grid = np.ones((int(round(h / res)), int(round(w / res))), dtype=bool)

    def carve(self, r: Rect):
        x0, y0, x1, y1 = r
        ix0, ix1 = int(round(x0 / self.res)), int(round(x1 / self.res))
        iy0, iy1 = int(round(y0 / self.res)), int(round(y1 / self.res))
        self.grid[iy0:iy1, ix0:ix1] = False

    def fill(self, r: Rect):
        x0, y0, x1, y1 = r
        ix0, ix1 = int(round(x0 / self.res)), int(round(x1 / self.res))
        iy0, iy1 = int(round(y0 / self.res)), int(round(y1 / self.res))
        self.grid[iy0:iy1, ix0:ix1] = True


def _inset(r: Rect, m: float = 0.15) -> Rect:
    return (r[0] + m, r[1] + m, r[2] - m, r[3] - m)


# ---------------------------------------------------------------------- scenarios
def corridor_swap(width: float = 0.6, length: float = 5.0, room_w: float = 2.0,
                  room_h: float = 3.0) -> Scenario:
    W, H = 2 * WALL + 2 * room_w + length, 2 * WALL + room_h
    c = _Canvas(W, H)
    left = (WALL, WALL, WALL + room_w, WALL + room_h)
    right = (WALL + room_w + length, WALL, W - WALL, WALL + room_h)
    cy = H / 2
    c.carve(left)
    c.carve(right)
    c.carve((WALL + room_w, cy - width / 2, WALL + room_w + length, cy + width / 2))
    return Scenario("corridor_swap", width, c.grid, c.res,
                    sides=[[_inset(left)], [_inset(right)]], goal_side=lambda s: 1 - s)


def doorway(width: float = 0.6) -> Scenario:
    room, wall = 4.0, 0.2
    W, H = 2 * WALL + 2 * room + wall, 2 * WALL + room
    c = _Canvas(W, H)
    a = (WALL, WALL, WALL + room, WALL + room)
    b = (WALL + room + wall, WALL, W - WALL, WALL + room)
    c.carve(a)
    c.carve(b)
    cy = H / 2
    c.carve((WALL + room, cy - width / 2, WALL + room + wall, cy + width / 2))
    return Scenario("doorway", width, c.grid, c.res,
                    sides=[[_inset(a)], [_inset(b)]], goal_side=lambda s: 1 - s)


def intersection(width: float = 0.6, arm: float = 3.0, end: float = 1.6) -> Scenario:
    S = 2 * WALL + 2 * end + 2 * arm
    c = _Canvas(S, S)
    m = S / 2
    c.carve((WALL + end, m - width / 2, S - WALL - end, m + width / 2))  # horizontal
    c.carve((m - width / 2, WALL + end, m + width / 2, S - WALL - end))  # vertical
    west = (WALL, m - end / 2, WALL + end, m + end / 2)
    east = (S - WALL - end, m - end / 2, S - WALL, m + end / 2)
    south = (m - end / 2, WALL, m + end / 2, WALL + end)
    north = (m - end / 2, S - WALL - end, m + end / 2, S - WALL)
    for r in (west, east, south, north):
        c.carve(r)
    sides = [[_inset(r)] for r in (west, east, south, north)]
    return Scenario("intersection", width, c.grid, c.res, sides=sides,
                    goal_side=lambda s: {0: 1, 1: 0, 2: 3, 3: 2}[s])


def _warehouse_canvas(width: float, n_shelves: int = 4, shelf_w: float = 0.8,
                      shelf_len: float = 5.0, cross: float = 1.2):
    W = 2 * WALL + n_shelves * shelf_w + (n_shelves + 1) * width
    H = 2 * WALL + 2 * cross + shelf_len
    c = _Canvas(W, H)
    c.carve((WALL, WALL, W - WALL, H - WALL))
    aisles = []
    x = WALL
    for k in range(n_shelves + 1):
        aisles.append((x, WALL + cross, x + width, WALL + cross + shelf_len))
        x += width
        if k < n_shelves:
            c.fill((x, WALL + cross, x + shelf_w, WALL + cross + shelf_len))
            x += shelf_w
    bottom = (WALL, WALL, W - WALL, WALL + cross)
    top = (WALL, H - WALL - cross, W - WALL, H - WALL)
    return c, aisles, bottom, top


def warehouse_aisles(width: float = 0.6, cross: float = 1.2) -> Scenario:
    """Single-shot: robots start in bottom/top cross-aisle, goals on the opposite side,
    so traffic flows through narrow aisles in both directions."""
    c, aisles, bottom, top = _warehouse_canvas(width, cross=cross)
    return Scenario("warehouse_aisles", width, c.grid, c.res,
                    sides=[[_inset(bottom, 0.25)], [_inset(top, 0.25)]],
                    goal_side=lambda s: 1 - s, goal_regions=aisles)


def lifelong_warehouse(width: float = 0.6) -> Scenario:
    """Lifelong: new random pick-station goal (inside an aisle) after each arrival."""
    c, aisles, bottom, top = _warehouse_canvas(width)
    stations = [(a[0], a[1] + 0.5, a[2], a[3] - 0.5) for a in aisles]
    return Scenario("lifelong", width, c.grid, c.res,
                    sides=[[_inset(bottom, 0.25)], [_inset(top, 0.25)]],
                    goal_side=lambda s: 1 - s, lifelong=True, goal_regions=stations)


def warehouse(width: float = 1.2, n_racks: int = 5, rack_d: float = 0.8, rack_len: float = 3.5,
              main: float = 1.8, mid: float = 1.4, top: float = 1.2, park_w: float = 1.6,
              pack_w: float = 3.0, door: Optional[float] = None) -> Scenario:
    """A small warehouse / factory floor (sized for waffles, ~16 x 12 m):
    * storage: `n_racks` racks in two banks, `n_racks + 1` pick aisles of `width` between them,
      a wide main aisle at the bottom, a cross-aisle between the banks and one at the top
    * parking / charging zone along the left wall
    * packing room on the right behind a wall with two doorways (`door`, default = `width`),
      level with the main aisle and the middle cross-aisle
    Traffic (single-shot tasks, 3 robot groups): parking -> pick spot in an aisle,
    aisle -> packing room, packing room -> parking. Flows cross in every aisle and doorway."""
    door = width if door is None else door
    store_w = n_racks * rack_d + (n_racks + 1) * width
    W = 2 * WALL + park_w + store_w + WALL + pack_w
    H = 2 * WALL + main + 2 * rack_len + mid + top
    c = _Canvas(W, H)
    x_store = WALL + park_w
    x_wall = x_store + store_w
    c.carve((WALL, WALL, x_wall, H - WALL))                       # parking + storage hall
    pack = (x_wall + WALL, WALL, W - WALL, H - WALL)
    c.carve(pack)
    y_bank1 = WALL + main
    y_bank2 = y_bank1 + rack_len + mid
    aisles = []
    for y0 in (y_bank1, y_bank2):
        x = x_store
        for k in range(n_racks + 1):
            aisles.append((x, y0, x + width, y0 + rack_len))
            x += width
            if k < n_racks:
                c.fill((x, y0, x + rack_d, y0 + rack_len))
                x += rack_d
    for yc in (WALL + main / 2, y_bank1 + rack_len + mid / 2):   # doorways into packing
        c.carve((x_wall, yc - door / 2, x_wall + WALL, yc + door / 2))
    parking = (WALL, WALL, WALL + park_w, H - WALL)
    picks = [(a[0], a[1] + 0.3, a[2], a[3] - 0.3) for a in aisles]
    return Scenario("warehouse", width, c.grid, c.res,
                    sides=[[_inset(parking, 0.2)], [_inset(pack, 0.25)], [_inset(r, 0.1) for r in picks]],
                    goal_side=lambda s: {0: 2, 1: 0, 2: 1}[s], goal_regions=picks)


SCENARIOS: dict[str, Callable[..., Scenario]] = {
    "warehouse": warehouse,
    "corridor_swap": corridor_swap,
    "doorway": doorway,
    "intersection": intersection,
    "warehouse_aisles": warehouse_aisles,
    "lifelong": lifelong_warehouse,
}


# Per-robot layout changes. The rooms are sized for 4 burgers; with 8 waffles whose goals keep
# 0.98 m from every start and goal (goals_clear_of_starts), placement failed in 89-100 % of seeds.
# These sizes place 8 waffles in 98-100 % of seeds (tested on 100 seeds).
# The Gazebo worlds (export_gazebo, <= 4 robots) still use the default layout.
ROBOT_LAYOUT = {"burger": {},
                "waffle": {"corridor_swap": {"room_w": 3.0, "room_h": 4.5},
                           "intersection": {"end": 2.8},
                           "warehouse_aisles": {"cross": 1.6},
                           "lifelong": {}}}


def make(name: str, width: float, robot: str = "burger", **kw) -> Scenario:
    scn = SCENARIOS[name](width=width, **{**ROBOT_LAYOUT[robot].get(name, {}), **kw})
    scn.goals_clear_of_starts = robot != "burger"
    return scn
