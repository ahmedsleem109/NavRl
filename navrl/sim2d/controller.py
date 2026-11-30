"""Local controller: sampling-based, with critic names/weights mirroring Nav2 MPPI.

This is the Phase-1 stand-in for the MPPI surrogate (Phase 2 upgrades it to sampled
noise + softmax weighting and calibrates against Nav2 logs). Parameter names are kept
identical to the knobs the MARL policy will later tune.

Like Nav2's local costmap, other robots are seen as *static* obstacles at their current
positions (no motion prediction).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .maps import Scenario


@dataclass
class RobotSpec:
    radius: float = 0.105        # TurtleBot3 burger
    vx_max: float = 0.22
    vx_min: float = -0.10
    wz_max: float = 1.5
    acc_v: float = 2.5
    acc_w: float = 3.2
    name: str = "burger"


# waffle = the Gazebo robot: circumscribed radius of the footprint, the MPPI / velocity
# smoother limits of B0 in fleet_scenarios/params/nav2_mppi.yaml, smoother accelerations
ROBOTS = {
    "burger": RobotSpec(),
    "waffle": RobotSpec(radius=0.22, vx_max=0.26, vx_min=-0.26, wz_max=1.82, acc_v=2.5, acc_w=3.2,
                        name="waffle"),
    # a fast mid-size delivery robot (another vendor in mixed fleets); barely reverses
    "delivery": RobotSpec(radius=0.18, vx_max=0.5, vx_min=-0.1, wz_max=1.5, acc_v=1.5, acc_w=2.5,
                          name="delivery"),
}


@dataclass
class ControllerParams:
    # --- knobs exposed to the coordination policy (same names as Nav2 MPPI) ---
    speed_scale: float = 1.0           # via speed_limit topic (fraction of vx_max)
    PathFollow: float = 5.0
    PathAlign: float = 2.0
    Goal: float = 5.0
    Obstacles: float = 1.5             # static + dynamic repulsion (Obstacles/Cost critic)
    PreferForward: float = 5.0
    collision_margin: float = 0.05     # extra inflation of the robot footprint (m)
    # --- fixed ---
    horizon: float = 1.5
    dt: float = 0.1
    n_v: int = 7
    n_w: int = 11
    lookahead: float = 0.8
    goal_activate: float = 1.0
    repulsion_scale: float = 0.2

    def with_(self, **kw) -> "ControllerParams":
        return replace(self, **kw)


def _rollouts(v: np.ndarray, w: np.ndarray, H: int, dt: float) -> np.ndarray:
    """Constant-command unicycle rollouts in the robot frame. Returns (S, H, 3)."""
    t = np.arange(1, H + 1) * dt
    th = w[:, None] * t[None]
    small = np.abs(w) < 1e-4
    ws = np.where(small, 1.0, w)
    x = np.where(small[:, None], v[:, None] * t, v[:, None] / ws[:, None] * np.sin(th))
    y = np.where(small[:, None], 0.0, v[:, None] / ws[:, None] * (1 - np.cos(th)))
    return np.stack([x, y, th], -1)


class SamplingController:
    def __init__(self, scn: Scenario, spec: RobotSpec):
        self.scn = scn
        self.spec = spec
        self._cache = {}

    def _samples(self, p: ControllerParams):
        key = (round(p.speed_scale, 3), p.n_v, p.n_w, p.horizon, p.dt)
        if key not in self._cache:
            vmax = self.spec.vx_max * float(np.clip(p.speed_scale, 0.05, 1.0))
            vs = np.linspace(self.spec.vx_min, vmax, p.n_v)
            ws = np.linspace(-self.spec.wz_max, self.spec.wz_max, p.n_w)
            V, W = np.meshgrid(vs, ws, indexing="ij")
            V, W = V.ravel(), W.ravel()
            H = int(round(p.horizon / p.dt))
            self._cache[key] = (V, W, _rollouts(V, W, H, p.dt))
        return self._cache[key]

    def compute(self, pose: np.ndarray, path: np.ndarray, goal: np.ndarray,
                others: np.ndarray, p: ControllerParams) -> tuple[float, float]:
        """pose (3,), path (M, 2) remaining path, others (K, 2) other robot centres."""
        V, W, R = self._samples(p)
        c, s = np.cos(pose[2]), np.sin(pose[2])
        pts = np.empty(R.shape[:2] + (2,))
        pts[..., 0] = pose[0] + c * R[..., 0] - s * R[..., 1]
        pts[..., 1] = pose[1] + s * R[..., 0] + c * R[..., 1]
        r = self.spec.radius + p.collision_margin

        # static obstacles
        clr = self.scn.clearance_at(pts) - r
        infeasible = (clr < 0).any(1)
        rep = np.exp(-np.clip(clr, 0, None) / p.repulsion_scale).mean(1)

        # other robots (static at current pose, like a costmap obstacle layer)
        if len(others):
            near = others[np.linalg.norm(others - pose[:2], axis=1) < 2.5]
            if len(near):
                d = np.linalg.norm(pts[:, :, None, :] - near[None, None], axis=-1).min(-1)
                dclr = d - (self.spec.radius + r)
                infeasible |= (dclr < 0).any(1)
                rep = rep + np.exp(-np.clip(dclr, 0, None) / p.repulsion_scale).mean(1)

        end = pts[:, -1]
        dgoal = np.linalg.norm(goal - pose[:2])
        J = p.Obstacles * rep + p.PreferForward * np.clip(-V, 0, None)
        if dgoal < p.goal_activate or len(path) < 2:
            J = J + p.Goal * np.linalg.norm(end - goal, axis=1)
        else:
            win = path[: max(2, int(2.5 / 0.1))]
            k = min(len(win) - 1, int(p.lookahead / 0.1))
            J = J + p.PathFollow * np.linalg.norm(end - win[k], axis=1)
            dpath = np.linalg.norm(pts[:, ::3, None, :] - win[None, None], axis=-1).min(-1)
            J = J + p.PathAlign * dpath.mean(1)
        J = np.where(infeasible, np.inf, J)
        if not np.isfinite(J).any():
            return 0.0, 0.0
        k = int(np.argmin(J))
        return float(V[k]), float(W[k])


def collision_monitor(pose: np.ndarray, v: float, others: np.ndarray, spec: RobotSpec,
                      stop_x: float = 0.12, slow_x: float = 0.45, slow_ratio: float = 0.4) -> float:
    """Nav2 collision_monitor analogue (polygon stop / slowdown zones vs. other robots).
    Returns the filtered linear velocity."""
    if not len(others) or v <= 0:
        return v
    c, s = np.cos(pose[2]), np.sin(pose[2])
    rel = others - pose[:2]
    x = c * rel[:, 0] + s * rel[:, 1]
    y = -s * rel[:, 0] + c * rel[:, 1]
    lat = np.abs(y) < 2 * spec.radius + 0.03
    ahead = x - 2 * spec.radius
    if np.any(lat & (x > 0) & (ahead < stop_x)):
        return 0.0
    if np.any(lat & (x > 0) & (ahead < slow_x)):
        return v * slow_ratio
    return v
