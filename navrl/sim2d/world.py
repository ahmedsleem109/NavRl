"""2D multi-robot world with a per-robot Nav2-like stack.

Each robot runs: global planner (1 Hz replanning) -> sampling local controller ->
collision monitor, plus the default Nav2 BT recovery (progress checker -> back up ->
wait -> replan).

A *coordinator* (rule-based B2, or the MARL policy later) acts at ``decision_hz`` and,
per robot, chooses a discrete coordination action and may override controller params.
This is exactly the interface the ROS 2 ``marl_coordinator`` node will have.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional, Protocol

import numpy as np

from .controller import ControllerParams, RobotSpec, SamplingController, collision_monitor
from .maps import Scenario
from .planner import GridPlanner, resample


class Action(IntEnum):
    PROCEED = 0
    YIELD_WAIT = 1
    BACK_OFF = 2
    REQUEST_REPLAN = 3


class Mode(IntEnum):
    NAV = 0
    RECOVERY_BACKUP = 1
    RECOVERY_WAIT = 2
    DONE = 3


@dataclass
class Robot:
    rid: int
    pose: np.ndarray
    goal: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    path: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    mode: Mode = Mode.NAV
    action: Action = Action.PROCEED
    params: ControllerParams = field(default_factory=ControllerParams)
    trail: list = field(default_factory=list)
    backoff_path: Optional[np.ndarray] = None
    last_plan_t: float = -1e9
    last_replan_req_t: float = -1e9
    prog_anchor: np.ndarray = None
    prog_t: float = 0.0
    rec_t: float = 0.0
    rec_start: np.ndarray = None
    goal_idx: int = 0
    goals_reached: int = 0
    contact: set = field(default_factory=set)


class Coordinator(Protocol):
    def reset(self, sim: "Sim") -> None: ...
    def act(self, sim: "Sim") -> tuple[np.ndarray, Optional[list[ControllerParams]]]: ...


@dataclass
class SimConfig:
    dt: float = 0.05
    decision_hz: float = 5.0
    replan_hz: float = 1.0
    timeout: float = 0.0             # single-shot episodes; 0 -> 90 + 30 * n_robots
    duration: float = 300.0          # lifelong episodes
    goal_tol: float = 0.2
    progress_dist: float = 0.5       # Nav2 SimpleProgressChecker
    progress_time: float = 10.0
    backup_dist: float = 0.3
    backup_speed: float = 0.05
    backup_timeout: float = 8.0
    recovery_wait: float = 5.0
    trail_spacing: float = 0.1
    trail_len: int = 60


class Sim:
    def __init__(self, scn: Scenario, n_robots: int, seed: int = 0,
                 coordinator: Optional[Coordinator] = None,
                 base_params: Optional[ControllerParams] = None,
                 spec: Optional[RobotSpec] = None, cfg: Optional[SimConfig] = None,
                 planner: Optional[GridPlanner] = None):
        self.scn = scn
        self.spec = spec or RobotSpec()
        self.cfg = cfg or SimConfig()
        self.rng = np.random.default_rng(seed)
        self.planner = planner or GridPlanner(scn, self.spec.radius)
        self.ctrl = SamplingController(scn, self.spec)
        self.base_params = base_params or ControllerParams()
        self.coord = coordinator
        starts, goals = scn.sample_task(n_robots, self.rng, self.spec.radius)
        self.robots = [Robot(i, starts[i].copy(), goals[i].copy(), params=self.base_params)
                       for i in range(n_robots)]
        self.t = 0.0
        self.k = 0
        self._dec_every = max(1, int(round(1.0 / (self.cfg.decision_hz * self.cfg.dt))))
        for r in self.robots:
            r.prog_anchor = r.pose[:2].copy()
            r.trail = [r.pose[:2].copy()]
            self._replan(r)
        self.log = {k: [] for k in ("t", "pos", "yaw", "v", "w", "d2g", "goal_idx", "active",
                                    "action", "mode")}
        self.events = {"goal": [], "collision": []}
        if self.coord is not None:
            self.coord.reset(self)

    # ------------------------------------------------------------------ helpers
    @property
    def n(self) -> int:
        return len(self.robots)

    def positions(self) -> np.ndarray:
        return np.array([r.pose[:2] for r in self.robots])

    def others(self, r: Robot) -> np.ndarray:
        # finished robots stay where they are and remain physical obstacles
        return np.array([o.pose[:2] for o in self.robots if o.rid != r.rid]).reshape(-1, 2)

    def _replan(self, r: Robot, avoid_others: bool = False):
        if avoid_others:
            path = self.planner.plan_avoiding(r.pose, r.goal, [o.pose[:2] for o in self.robots
                                                               if o.rid != r.rid],
                                              2 * self.spec.radius + 0.1)
        else:
            path = self.planner.plan(r.pose, r.goal)
        if path is not None:
            r.path = path
        r.last_plan_t = self.t

    def _trim_path(self, r: Robot):
        if len(r.path) == 0:
            return
        m = min(len(r.path), 40)
        k = int(np.argmin(np.linalg.norm(r.path[:m] - r.pose[:2], axis=1)))
        if k:
            r.path = r.path[k:]

    def done(self) -> bool:
        if self.scn.lifelong:
            return self.t >= self.cfg.duration
        timeout = self.cfg.timeout if self.cfg.timeout > 0 else 90.0 + 30.0 * self.n
        return self.t >= timeout or all(r.mode == Mode.DONE for r in self.robots)

    # ------------------------------------------------------------------ stepping
    def step(self):
        cfg = self.cfg
        if self.coord is not None and self.k % self._dec_every == 0:
            actions, params = self.coord.act(self)
            for i, r in enumerate(self.robots):
                self._set_action(r, Action(int(actions[i])))
                r.params = params[i] if params is not None else self.base_params

        cmds = np.zeros((self.n, 2))
        for i, r in enumerate(self.robots):
            cmds[i] = self._command(r)

        # dynamics, sequential collision resolution
        for i, r in enumerate(self.robots):
            if r.mode == Mode.DONE:
                r.vel[:] = 0
                continue
            v = np.clip(cmds[i, 0], r.vel[0] - self.spec.acc_v * cfg.dt, r.vel[0] + self.spec.acc_v * cfg.dt)
            w = np.clip(cmds[i, 1], r.vel[1] - self.spec.acc_w * cfg.dt, r.vel[1] + self.spec.acc_w * cfg.dt)
            new = _integrate(r.pose, v, w, cfg.dt)
            hit = self._collides(r, new[:2])
            if hit is None:
                r.pose = new
                r.vel[:] = (v, w)
                r.contact.clear()
            else:
                if hit not in r.contact:
                    self.events["collision"].append((self.t, r.rid, hit))
                    r.contact.add(hit)
                r.pose[2] = new[2]  # allow rotation in place
                r.vel[:] = (0.0, w)
            self._post_move(r)

        self._log()
        self.t += cfg.dt
        self.k += 1

    def _set_action(self, r: Robot, a: Action):
        if r.mode == Mode.DONE:
            return
        prev = r.action
        r.action = a
        if a == Action.BACK_OFF and prev != Action.BACK_OFF:
            r.backoff_path = None
        if a in (Action.PROCEED, Action.REQUEST_REPLAN) and prev in (Action.BACK_OFF, Action.YIELD_WAIT):
            self._replan(r)
            r.mode = Mode.NAV
            self._reset_progress(r)
        if a == Action.REQUEST_REPLAN and self.t - r.last_replan_req_t > 2.0:
            r.last_replan_req_t = self.t
            self._replan(r, avoid_others=True)
            r.last_plan_t = self.t + 4.0  # hold the detour for a few seconds before regular replans

    def _reset_progress(self, r: Robot):
        r.prog_anchor = r.pose[:2].copy()
        r.prog_t = self.t

    def _command(self, r: Robot) -> tuple[float, float]:
        cfg = self.cfg
        if r.mode == Mode.DONE:
            return 0.0, 0.0
        others = self.others(r)
        if r.action == Action.YIELD_WAIT:
            self._reset_progress(r)
            return 0.0, 0.0
        if r.action == Action.BACK_OFF:
            self._reset_progress(r)
            if r.backoff_path is None or len(r.backoff_path) < 2:
                tr = np.array(r.trail[::-1])
                if len(tr) < 2:
                    return 0.0, 0.0
                r.backoff_path = resample(tr, 0.1)
            # drop the part of the back-off path we have already covered
            d = np.linalg.norm(r.backoff_path[:20] - r.pose[:2], axis=1)
            k = int(np.argmin(d))
            r.backoff_path = r.backoff_path[k:]
            if len(r.backoff_path) < 3:
                return 0.0, 0.0
            v, w = self.ctrl.compute(r.pose, r.backoff_path, r.backoff_path[-1], others, r.params)
            return collision_monitor(r.pose, v, others, self.spec), w

        # Nav2 BT recovery branch
        if r.mode == Mode.RECOVERY_BACKUP:
            moved = np.linalg.norm(r.pose[:2] - r.rec_start)
            heading = np.array([np.cos(r.pose[2]), np.sin(r.pose[2])])
            # Nav2 BackUp simulates the motion ahead and checks the footprint against the costmap
            behind_clear = bool(min(self.scn.clearance_at(r.pose[:2] - d * heading)
                                    for d in (0.02, 0.05, 0.1)) > self.spec.radius + 0.01)
            if len(others):  # Nav2 BackUp checks the footprint against the costmap (incl. robots)
                back = r.pose[:2] - 0.1 * np.array([np.cos(r.pose[2]), np.sin(r.pose[2])])
                behind_clear &= bool(np.min(np.linalg.norm(others - back, axis=1)) > 2 * self.spec.radius + 0.02)
            if moved >= cfg.backup_dist or self.t - r.rec_t > cfg.backup_timeout or not behind_clear:
                r.mode, r.rec_t = Mode.RECOVERY_WAIT, self.t
                return 0.0, 0.0
            return -cfg.backup_speed, 0.0
        if r.mode == Mode.RECOVERY_WAIT:
            if self.t - r.rec_t >= cfg.recovery_wait:
                r.mode = Mode.NAV
                self._replan(r)
                self._reset_progress(r)
            return 0.0, 0.0

        # NAV
        if self.t - r.last_plan_t >= 1.0 / cfg.replan_hz:
            self._replan(r)
        self._trim_path(r)
        if np.linalg.norm(r.pose[:2] - r.prog_anchor) >= cfg.progress_dist:
            self._reset_progress(r)
        elif self.t - r.prog_t > cfg.progress_time:
            r.mode, r.rec_t, r.rec_start = Mode.RECOVERY_BACKUP, self.t, r.pose[:2].copy()
            return 0.0, 0.0
        v, w = self.ctrl.compute(r.pose, r.path, r.goal, others, r.params)
        return collision_monitor(r.pose, v, others, self.spec), w

    def _collides(self, r: Robot, p: np.ndarray):
        if self.scn.clearance_at(p) < self.spec.radius * 0.999:
            # only count if we are moving deeper into the wall
            if self.scn.clearance_at(p) < self.scn.clearance_at(r.pose[:2]) - 1e-9:
                return -1
        for o in self.robots:
            if o.rid == r.rid:
                continue
            d_new = np.linalg.norm(p - o.pose[:2])
            if d_new < 2 * self.spec.radius and d_new < np.linalg.norm(r.pose[:2] - o.pose[:2]):
                return o.rid
        return None

    def _post_move(self, r: Robot):
        cfg = self.cfg
        p = r.pose[:2]
        if r.action == Action.BACK_OFF:
            while len(r.trail) > 1 and np.linalg.norm(r.trail[-1] - p) < 0.15:
                r.trail.pop()
        elif np.linalg.norm(p - r.trail[-1]) >= cfg.trail_spacing:
            r.trail.append(p.copy())
            if len(r.trail) > cfg.trail_len:
                r.trail.pop(0)
        if r.mode != Mode.DONE and r.action != Action.BACK_OFF and \
                np.linalg.norm(p - r.goal) < cfg.goal_tol:
            r.goals_reached += 1
            self.events["goal"].append((self.t, r.rid))
            if self.scn.lifelong:
                avoid = [o.goal for o in self.robots if o.rid != r.rid]
                r.goal = self.scn.sample_goal(self.rng, self.spec.radius, avoid)
                r.goal_idx += 1
                self._replan(r)
                self._reset_progress(r)
            else:
                r.mode = Mode.DONE
                r.vel[:] = 0

    def _log(self):
        L = self.log
        L["t"].append(self.t)
        L["pos"].append(self.positions())
        L["yaw"].append([r.pose[2] for r in self.robots])
        L["v"].append([r.vel[0] for r in self.robots])
        L["w"].append([r.vel[1] for r in self.robots])
        L["d2g"].append([float(self.planner.geodesic(r.goal, r.pose[None, :2])[0]) for r in self.robots])
        L["goal_idx"].append([r.goal_idx for r in self.robots])
        L["active"].append([r.mode != Mode.DONE for r in self.robots])
        L["action"].append([int(r.action) for r in self.robots])
        L["mode"].append([int(r.mode) for r in self.robots])

    def run(self) -> dict:
        while not self.done():
            self.step()
        return {k: np.asarray(v) for k, v in self.log.items()} | {"events": self.events}


def _integrate(pose, v, w, dt):
    x, y, th = pose
    if abs(w) < 1e-6:
        return np.array([x + v * dt * np.cos(th), y + v * dt * np.sin(th), th])
    th2 = th + w * dt
    return np.array([x + v / w * (np.sin(th2) - np.sin(th)),
                     y - v / w * (np.cos(th2) - np.cos(th)),
                     (th2 + np.pi) % (2 * np.pi) - np.pi])
