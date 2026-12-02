"""Parking guard: robots that have reached their goal stay on it.

The policy was trained with arrival latched ("reached once" = done), so nothing in training taught
a parked robot to stay: it made way freely and, with actions sampled every 0.2 s, drifted off its
goal. Deployed, a robot has to be on its goal when the fleet is done. Per robot that has reached
its goal once:

  HOME   on its goal (within tol). Holds (YIELD), except when a travelling robot within `near`
         m has its route through this spot and the policy chooses MAKE_WAY, or a travelling
         robot within `near` is stuck (no progress for stuck_s, e.g. two other vendors' robots
         facing each other, which never yield): then ASIDE, to give them room.
  ASIDE  drives to one fixed make-way spot (chosen once, not every decision) and waits there
         until no travelling robot's route passes the goal spot and none nearby is stuck (or
         it times out, unless a stuck robot is still nearby), then RETURN.
  RETURN not on its goal: drives back (PROCEED = Nav2 to the goal) until it is on its goal:
         HOME. Only while its spot is on a travelling robot's route does the policy decide
         (it may then yield or make way, as any travelling robot).
"""
import numpy as np
import torch

PROCEED, YIELD, BACK_OFF, MAKE_WAY = 0, 1, 2, 3
HOME, ASIDE, RETURN = 0, 1, 2


class ParkGuard:
    def __init__(self, env, tol=0.3, near=1.6, clear_s=1.5, aside_max_s=25.0, reach=0.15,
                 stuck_s=8.0, stuck_d=0.2, margin=0.25):
        self.env, self.tol, self.near = env, tol, near
        self.clear_s, self.aside_max_s, self.reach = clear_s, aside_max_s, reach
        N = env.N
        self.reached = np.zeros(N, bool)
        self.state = np.full(N, HOME)
        self.target = np.zeros((N, 2))
        self.t_aside = np.zeros(N)
        self.t_clear = np.full(N, np.nan)
        self.stuck_s, self.stuck_d, self.margin = stuck_s, stuck_d, margin
        self.hist = []                  # (t, pos) of the last stuck_s seconds
        self.forced = np.zeros(N, bool)  # aside because a robot nearby is stuck

    def _stuck(self, t, pos, travelling):
        """(N,) bool: travelling robots that moved < stuck_d in the last stuck_s seconds."""
        self.hist.append((t, pos.copy()))
        while self.hist and t - self.hist[0][0] > self.stuck_s:
            self.hist.pop(0)
        if t - self.hist[0][0] < self.stuck_s - 0.5:
            return np.zeros(len(pos), bool)
        moved = np.max([np.linalg.norm(P - pos, axis=1) for _, P in self.hist], axis=0)
        return travelling & (moved < self.stuck_d)

    def _blocking(self, pos, at_goal, routes, t=None):
        """(N,) bool: robot i's goal spot lies on the route of a travelling robot within `near`;
        sets self.forced[i] when a travelling robot within `near` of it is stuck (two robots
        that never yield, e.g. two other vendors' robots, need the room around them)."""
        e = self.env
        rad = e.rad[0].numpy()
        goals = e.goal[0].numpy()
        N = len(pos)
        out = np.zeros(N, bool)
        travelling = ~at_goal & ~(self.reached & (self.state != RETURN))
        stuck = self._stuck(t, pos, travelling) if t is not None else np.zeros(N, bool)
        self.forced[:] = False
        for i in range(N):
            if not self.reached[i]:
                continue
            for j in range(N):
                if j == i or not travelling[j]:
                    continue
                if np.linalg.norm(pos[j] - goals[i]) > self.near and np.linalg.norm(pos[j] - pos[i]) > self.near:
                    continue
                r = routes[j]
                # only the part of j's route before it reaches its own goal
                dg = np.linalg.norm(r - goals[j], axis=1)
                stop = np.argmax(dg < self.tol) if (dg < self.tol).any() else len(r)
                r = np.vstack([pos[j][None], r[:stop + 1]])
                if stuck[j]:
                    out[i] = self.forced[i] = True
                    break
                need = rad[i] + rad[j] + self.margin
                if (np.linalg.norm(r - goals[i], axis=1) < need).any() or \
                        (np.linalg.norm(r - pos[i], axis=1) < need).any():
                    out[i] = True
                    break
        return out

    def arrived_flags(self, pos):
        """What the policy sees as 'arrived' (parked): on its goal, or aside waiting to return."""
        at_goal = np.linalg.norm(pos - self.env.goal[0].numpy(), axis=1) < self.tol
        self.reached |= at_goal
        return at_goal | (self.reached & (self.state == ASIDE))

    def step(self, t, act, pos):
        """act: (1, N) tensor of policy actions. Returns (act, override targets or None per robot)."""
        e = self.env
        goals = e.goal[0].numpy()
        at_goal = np.linalg.norm(pos - goals, axis=1) < self.tol
        routes = e._routes()[0].numpy()
        block = self._blocking(pos, at_goal, routes, t)
        coop = e.coop[0].numpy()
        a = act[0].clone()
        over = [None] * len(pos)
        for i in range(len(pos)):
            if not (coop[i] and self.reached[i]):
                continue
            s = self.state[i]
            if s == RETURN and at_goal[i]:
                s = HOME
            if s == HOME and not at_goal[i]:
                s = RETURN                      # pushed / drifted off: go back
            if s == HOME or (s == RETURN and self.forced[i]):
                if block[i] and (int(a[i]) == MAKE_WAY or self.forced[i]):
                    e._make_way_targets(torch.tensor([[k == i for k in range(len(pos))]]))
                    self.target[i] = e.mw_target[0, i].numpy()
                    self.t_aside[i], self.t_clear[i] = t, np.nan
                    s = ASIDE
                else:
                    a[i] = YIELD                # parked: hold the goal spot
            if s == ASIDE:
                there = np.linalg.norm(pos[i] - self.target[i]) < self.reach
                if block[i]:
                    self.t_clear[i] = np.nan
                elif np.isnan(self.t_clear[i]):
                    self.t_clear[i] = t
                done_wait = not np.isnan(self.t_clear[i]) and t - self.t_clear[i] >= self.clear_s
                if done_wait or (t - self.t_aside[i] > self.aside_max_s and not self.forced[i]):
                    s = RETURN
                elif there:
                    a[i] = YIELD
                else:
                    a[i] = MAKE_WAY
                    over[i] = self.target[i].tolist()
            if s == RETURN and not block[i]:
                a[i] = PROCEED                  # nothing to make way for: go home
            self.state[i] = s
        return a[None], over
