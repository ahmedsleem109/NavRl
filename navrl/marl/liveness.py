"""Liveness layer: two fallbacks that take over from the learned policy where it gets stuck.

Gazebo comparison with Open-RMF (docs/openrmf_comparison.md, corridor 4 robots, 50 episodes)
showed two failure modes the policy alone does not resolve:

1. Head-on with a robot that never yields (another vendor's plain Nav2) inside a passage: the
   navRl robot in front can only back off as far as the navRl robot behind it, the other robot
   keeps pushing, everyone dithers (4 episodes, 0/4 robots arrived).
   -> CONVOY RETREAT (cf. the "garage" yielding of Gerdts et al., arXiv 2303.09139, and the
   symmetry breaking of social mini-games, arXiv 2308.10966/2508.13459): the navRl robot meeting
   a non-cooperative robot head-on in a passage, and every navRl robot behind it on its way out,
   retreat out of the passage into side pockets off the passage axis and hold there until the
   other robot has left the passage. The policy then resumes.

2. Jams that last (no progress towards the goal for `stuck_s` with a robot close by).
   -> DEADLOCK PLANNER (as in the hybrid RL-MAPF framework, arXiv 2511.22685): the stuck
   cluster (robots within `cluster_r` of each other, transitively) gets a short coordinated
   plan: prioritised space-time A* on a 0.25 m grid of the cluster's surroundings, with robot
   bodies as discs (no two planned robots closer than `d_agent`), non-cooperative robots and
   navRl robots outside the cluster as static obstacles. Robots follow it in lock step and
   go back to the policy when they reach the edge of the area towards their goal (or their goal).

Both are local and on demand: only the robots involved take part, using what they sense and
(for the convoy / the joint plan) what their neighbours tell them; there is no coordinator.
In this code the layer runs inside the policy server (one process for every robot, as the
policy does; see policy_server.py). Limitation: in condition E (no messages at all) the robots
of a convoy / plan would have to compute the same plan from their own sensing; here they share it.

Modes (reported per robot): 0 policy, 1 retreat, 2 planning (hold), 3 following a plan.
"""
from __future__ import annotations

import heapq
import itertools
import threading
import time
from collections import deque

import numpy as np
import torch

from navrl.marl.env import MAKE_WAY, YIELD

POLICY, RETREAT, PLANNING, PLAN = 0, 1, 2, 3
NB8 = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


class Liveness:
    def __init__(self, env, narrow=1.5, sense=4.0, stuck_s=12.0, progress=0.15, cluster_r=1.6,
                 res=0.25, d_agent=0.7, d_obst=0.5, free_clear=0.24, plan_budget_s=4.0,
                 step_timeout=8.0, retreat_timeout=60.0, log=None):
        self.env = env
        self.N = env.N
        self.narrow, self.sense = narrow, sense
        self.stuck_s, self.progress, self.cluster_r = stuck_s, progress, cluster_r
        self.res, self.d_agent, self.d_obst, self.free_clear = res, d_agent, d_obst, free_clear
        self.plan_budget_s, self.step_timeout, self.retreat_timeout = plan_budget_s, step_timeout, retreat_timeout
        self.log = log or (lambda *a: None)
        self.mode = np.zeros(self.N, int)
        self.target = np.zeros((self.N, 2))
        self.cool = np.zeros(self.N)                  # no new takeover before this time
        self.best = np.full(self.N, np.inf)           # best distance-to-goal so far
        self.t_best = np.zeros(self.N)
        self.hist = deque()                           # (t, positions) for "is it parked"
        self.retreats = []                            # dicts: leader, other, members, paths, t0, M
        self.plan = None                              # dict: agents, paths, step, t_step, done
        self.thread = None
        self.events = []                              # (t, text) for the episode log
        # whole-map grid for the way out of a passage (0.1 m)
        g = 0.1
        Wm, Hm = env.width.shape[2] * env.res, env.width.shape[1] * env.res
        self.g = g
        self.gx = np.arange(g / 2, Wm, g)
        self.gy = np.arange(g / 2, Hm, g)
        GC = np.stack(np.meshgrid(self.gx, self.gy, indexing="ij"), -1)
        self.GC = GC
        self.gclear = self.clear(GC.reshape(-1, 2)).reshape(GC.shape[:2])
        self.gwidth = self.width(GC.reshape(-1, 2)).reshape(GC.shape[:2])

    def way_out(self, start, avoid, avoid_r=0.7, min_clear=0.23):
        """Shortest free path (0.1 m grid) from `start` to the nearest point of a wide area
        (passage width >= narrow, clearance >= 0.4), not passing within avoid_r of `avoid`.
        Returns the points, start excluded, or None."""
        nx, ny = self.gclear.shape
        ok = (self.gclear >= min_clear) & (np.linalg.norm(self.GC - avoid, axis=-1) >= avoid_r)
        s = (int(np.clip(start[0] / self.g, 0, nx - 1)), int(np.clip(start[1] / self.g, 0, ny - 1)))
        ok[s] = True
        prev = {s: None}
        dq = deque([s])
        while dq:
            c = dq.popleft()
            if self.gwidth[c] >= self.narrow and self.gclear[c] >= 0.4:
                out = []
                while c is not None:
                    out.append(self.GC[c])
                    c = prev[c]
                return np.array(out[::-1][1:]).reshape(-1, 2)
            for dx, dy in NB8:
                q = (c[0] + dx, c[1] + dy)
                if 0 <= q[0] < nx and 0 <= q[1] < ny and ok[q] and q not in prev:
                    prev[q] = c
                    dq.append(q)
        return None

    def passage(self, p, cap=4000):
        """Points of the narrow passage (width < narrow) that p is in (empty if p is not in one)."""
        nx, ny = self.gclear.shape
        s = (int(np.clip(p[0] / self.g, 0, nx - 1)), int(np.clip(p[1] / self.g, 0, ny - 1)))
        if self.gwidth[s] >= self.narrow:
            return np.empty((0, 2))
        seen, dq = {s}, deque([s])
        while dq and len(seen) < cap:
            c = dq.popleft()
            for dx, dy in NB8:
                q = (c[0] + dx, c[1] + dy)
                if 0 <= q[0] < nx and 0 <= q[1] < ny and q not in seen and \
                        self.gwidth[q] < self.narrow and self.gclear[q] >= 0.2:
                    seen.add(q)
                    dq.append(q)
        return np.array([self.GC[c] for c in seen])

    # ------------------------------------------------------------------ map / field helpers
    def _pts(self, p):
        return torch.as_tensor(np.asarray(p, np.float32))

    def field(self, i, pts):
        e = self.env
        pts = self._pts(pts).view(1, -1, 2)
        return e._field_at(e.fidx[0, i].view(1), pts)[0].numpy()

    def clear(self, pts):
        e = self.env
        return e._clear_at(e.map[:1], self._pts(pts).view(1, -1, 2))[0].numpy()

    def width(self, pts):
        e = self.env
        return e._width_at(e.map[:1], self._pts(pts).view(1, -1, 2))[0].numpy()

    def path(self, i, start, sign, n, step=0.2):
        """Points along robot i's route: sign +1 towards its goal, -1 back up its field."""
        p = np.asarray(start, float).copy()
        out = []
        ex, ey = np.array([0.05, 0.0]), np.array([0.0, 0.05])
        for _ in range(n):
            f = self.field(i, np.stack([p + ex, p - ex, p + ey, p - ey]))
            g = np.array([f[0] - f[1], f[2] - f[3]])
            nrm = np.linalg.norm(g)
            if nrm < 1e-6:
                break
            p = p - sign * step * g / nrm
            out.append(p.copy())
        return np.array(out).reshape(-1, 2)

    # ------------------------------------------------------------------ state
    def _parked(self, j, t, still_s=8.0, eps=0.1):
        """Robot j has not moved more than eps in the last still_s."""
        if not self.hist or t - self.hist[0][0] < still_s:
            return False
        for (tt, P) in self.hist:
            if t - tt <= still_s:
                return np.linalg.norm(P[j] - self.hist[-1][1][j]) < eps
        return False

    def step(self, t, act):
        """Called at every policy decision (5 Hz) with the policy's actions (after the parked /
        non-cooperative handling). Returns actions, and per robot a target (or None)."""
        e = self.env
        pos = e.pose[0, :, :2].numpy().astype(float)
        coop = e.coop[0].numpy()
        arrived = e.arrived[0].numpy()
        d2g = e.d2g[0].numpy()
        self.hist.append((t, pos.copy()))
        while self.hist and t - self.hist[0][0] > 15.0:
            self.hist.popleft()
        # progress bookkeeping (stuck detection)
        better = d2g < self.best - self.progress
        self.best = np.where(better, d2g, self.best)
        self.t_best = np.where(better, t, self.t_best)
        self._update_retreats(t, pos, coop, arrived)
        self._update_plan(t, pos)
        if self.plan is None and self.thread is None:
            self._detect_retreat(t, pos, coop, arrived)
            self._detect_deadlock(t, pos, coop, arrived, d2g)
        act = act.clone()
        targets = [None] * self.N
        for i in range(self.N):
            if self.mode[i] == PLANNING or (self.mode[i] in (RETREAT, PLAN) and
                                            np.linalg.norm(self.target[i] - pos[i]) < 0.12):
                act[0, i] = YIELD
            elif self.mode[i] in (RETREAT, PLAN):
                act[0, i] = MAKE_WAY
                targets[i] = self.target[i]
        return act, targets

    def _release(self, ids, t, cool=5.0):
        for i in ids:
            self.mode[i] = POLICY
            self.cool[i] = t + cool
            self.best[i] = np.inf          # restart the stuck clock
            self.t_best[i] = t

    # ------------------------------------------------------------------ 1. convoy retreat
    def _detect_retreat(self, t, pos, coop, arrived):
        vel = self.env.vel[0].numpy()
        yaw = self.env.pose[0, :, 2].numpy()
        for i in range(self.N):
            if not coop[i] or arrived[i] or self.mode[i] != POLICY or t < self.cool[i]:
                continue
            if self.width(pos[i:i + 1])[0] >= self.narrow:
                continue                                   # not inside a passage
            R = self.path(i, pos[i], +1, 15)               # 3 m of its route ahead
            if len(R) < 3:
                continue
            for j in range(self.N):
                if coop[j] or np.linalg.norm(pos[j] - pos[i]) > self.sense or self._parked(j, t):
                    continue
                dj = np.linalg.norm(R - pos[j], axis=1)
                k = int(dj.argmin())
                if dj[k] > 0.5:
                    continue                               # not on our way
                a, b = R[max(k - 1, 0)], R[min(k + 1, len(R) - 1)]
                dirk = (b - a) / max(np.linalg.norm(b - a), 1e-6)
                hj = np.array([np.cos(yaw[j]), np.sin(yaw[j])])
                if vel[j, 0] * hj @ dirk > 0.05 or hj @ dirk > -0.5:
                    continue                               # not coming our way (head-on)
                if self.width(np.vstack([pos[i:i + 1], R[:k + 1]])).max() >= self.narrow:
                    continue                               # room to pass before we meet
                if self._start_retreat(t, i, j, pos, coop):
                    return

    def _start_retreat(self, t, i, j, pos, coop):
        W = self.way_out(pos[i], pos[j])                   # out of the passage, away from j
        if W is None or len(W) < 2:
            return False
        B = np.vstack([pos[i:i + 1], W])
        m = len(B) - 1
        M = B[m]
        back = B[max(m - 6, 0)]
        dvec = (M - back) / max(np.linalg.norm(M - back), 1e-6)   # into the wide area
        perp = np.array([-dvec[1], dvec[0]])
        # the convoy: navRl robots on the way out (behind i, inside or at the passage)
        members = [i]
        for k in range(self.N):
            if k != i and coop[k] and self.mode[k] == POLICY:
                if np.linalg.norm(B - pos[k], axis=1).min() < 0.55:
                    members.append(k)
        # closest to the exit first: it gets the pocket deepest in the room
        prog = {k: int(np.linalg.norm(B - pos[k], axis=1).argmin()) for k in members}
        members.sort(key=lambda k: -prog[k])
        others = [pos[k] for k in range(self.N) if k not in members]
        taken, paths = [], {}
        for k in members:
            best, bs = None, np.inf
            for a in (0.5, 0.9, 1.3, 1.7):
                for b in (0.0, 0.5, -0.5, 0.8, -0.8, 1.1, -1.1):
                    P = M + a * dvec + b * perp
                    if self.clear(P[None])[0] < 0.32:
                        continue
                    seg = M + np.linspace(0, 1, 8)[:, None] * (P - M)
                    if self.clear(seg).min() < 0.25:
                        continue
                    if any(np.linalg.norm(P - q) < 0.75 for q in others + taken):
                        continue
                    s = -abs(b) + 0.3 * a
                    if s < bs:
                        best, bs = P, s
            if best is None:
                best = M + 0.6 * dvec
            taken.append(best)
            paths[k] = np.vstack([B[prog[k]:m + 1], best[None]])
        for k in members:
            self.mode[k] = RETREAT
        P = self.passage(pos[i])
        self.retreats.append(dict(leader=i, other=j, members=members, paths=paths, t0=t, P=P,
                                  entered=False))
        self.events.append((t, f"retreat: robots {members} make room for robot {j}"))
        self.log(f"[liveness] t={t:.1f} retreat {members} for non-cooperative robot {j}")
        return True

    def _update_retreats(self, t, pos, coop, arrived):
        keep = []
        for r in self.retreats:
            j = r["other"]
            # over when the other robot has come through the passage (entered it, now out of
            # it), never came (20 s), parked, or after retreat_timeout
            in_passage = len(r["P"]) and np.linalg.norm(r["P"] - pos[j], axis=1).min() < 0.3
            r["entered"] |= bool(in_passage)
            through = r["entered"] and not in_passage and \
                min(np.linalg.norm(pos[k] - pos[j]) for k in r["members"]) > 0.6
            if through or (not r["entered"] and t - r["t0"] > 20.0) or self._parked(j, t) \
                    or t - r["t0"] > self.retreat_timeout:
                self._release(r["members"], t)
                self.events.append((t, f"retreat over: robots {r['members']}"))
                continue
            for k in r["members"]:
                P = r["paths"][k]
                idx = int(np.linalg.norm(P - pos[k], axis=1).argmin())
                self.target[k] = P[min(idx + 6, len(P) - 1)]
            keep.append(r)
        self.retreats = keep

    # ------------------------------------------------------------------ 2. deadlock planner
    def _detect_deadlock(self, t, pos, coop, arrived, d2g):
        if self.retreats:
            return
        for i in range(self.N):
            if not coop[i] or arrived[i] or self.mode[i] != POLICY or t < self.cool[i]:
                continue
            if t - self.t_best[i] < self.stuck_s or not np.isfinite(self.best[i]):
                continue
            near = np.linalg.norm(pos - pos[i], axis=1)
            near[i] = np.inf
            if near.min() > self.cluster_r:
                continue
            cl, todo = {i}, [i]                            # the stuck cluster
            while todo:
                a = todo.pop()
                for b in range(self.N):
                    if b not in cl and np.linalg.norm(pos[b] - pos[a]) < self.cluster_r:
                        cl.add(b)
                        if coop[b]:
                            todo.append(b)
            agents = sorted(k for k in cl if coop[k] and self.mode[k] == POLICY)
            for k in agents:
                self.mode[k] = PLANNING
            self.events.append((t, f"deadlock: robots {agents} (stuck {t - self.t_best[i]:.0f} s), planning"))
            self.log(f"[liveness] t={t:.1f} deadlock cluster {sorted(cl)}, planning for {agents}")
            snap = dict(pos=pos.copy(), coop=coop.copy(), arrived=arrived.copy(), agents=agents, t=t)
            self.result = None
            self.thread = threading.Thread(target=self._plan_thread, args=(snap,), daemon=True)
            self.thread.start()
            return

    def _plan_thread(self, snap):
        try:
            self.result = self._plan(snap)
        except Exception as ex:                            # never take the server down
            self.result = ("error", repr(ex))

    def _update_plan(self, t, pos):
        if self.thread is not None and not self.thread.is_alive():
            self.thread = None
            res = self.result
            agents = [k for k in range(self.N) if self.mode[k] == PLANNING]
            if not isinstance(res, dict):
                self.events.append((t, f"plan failed: {res}"))
                self.log(f"[liveness] t={t:.1f} plan failed: {res}")
                self._release(agents, t, cool=10.0)
            else:
                res.update(step=0, t_step=t)
                self.plan = res
                for k in res["paths"]:
                    self.mode[k] = PLAN
                self._release([k for k in agents if k not in res["paths"]], t, cool=10.0)
                self.events.append((t, f"plan: robots {sorted(res['paths'])}, {res['T']} steps"))
                self.log(f"[liveness] t={t:.1f} plan for {sorted(res['paths'])}: {res['T']} steps")
        p = self.plan
        if p is None:
            return
        live = [k for k in p["paths"] if self.mode[k] == PLAN]
        s = p["step"]
        # lock step: next step once every robot still in the plan is at its current waypoint
        while True:
            at = all(np.linalg.norm(pos[k] - p["paths"][k][min(s, len(p["paths"][k]) - 1)]) < 0.2
                     for k in live)
            if not at or s >= p["T"]:
                break
            s += 1
            p["t_step"] = t
        p["step"] = s
        # robots that have reached the edge towards their goal go back to the policy
        for k in list(live):
            if p["leave"][k] and s >= len(p["paths"][k]) - 1 and \
                    np.linalg.norm(pos[k] - p["paths"][k][-1]) < 0.25:
                self._release([k], t)
                live.remove(k)
        if not live or s >= p["T"] or t - p["t_step"] > self.step_timeout:
            if live and s < p["T"]:
                self.events.append((t, f"plan aborted at step {s}/{p['T']}"))
            self._release(live, t, cool=8.0)
            self.plan = None
            return
        for k in live:
            P = p["paths"][k]
            self.target[k] = P[min(s, len(P) - 1)]

    def _plan(self, snap):
        """Prioritised space-time A* for the cluster's navRl robots."""
        pos, coop, arrived, agents = snap["pos"], snap["coop"], snap["arrived"], snap["agents"]
        if not agents:
            return "no agents"
        res = self.res
        # region: the cluster, 2.5 m of each travelling robot's route, padded
        pts = [pos[k] for k in agents]
        for k in agents:
            if not arrived[k]:
                pts += list(self.path(k, pos[k], +1, 12))
        for k in agents:                       # a robot inside a passage: the whole passage
            pts += list(self.passage(pos[k]))
        pts = np.array(pts)
        lo = pts.min(0) - 1.5
        hi = pts.max(0) + 1.5
        W, H = self.env.width.shape[2] * self.env.res, self.env.width.shape[1] * self.env.res
        lo = np.maximum(lo, 0.0)
        hi = np.minimum(hi, [W, H])
        nx, ny = int((hi[0] - lo[0]) / res), int((hi[1] - lo[1]) / res)
        xs = lo[0] + (np.arange(nx) + 0.5) * res
        ys = lo[1] + (np.arange(ny) + 0.5) * res
        C = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1)            # (nx, ny, 2)
        flat = C.reshape(-1, 2)
        clr = self.clear(flat).reshape(nx, ny)
        wid = self.width(flat).reshape(nx, ny)
        # waiting spots for robots that cannot get where they want: wide, >= 0.8 m from any
        # passage (so they never park in a corridor mouth, in the way of whoever comes through)
        pas = flat[((wid < self.narrow) & (clr >= 0.2)).reshape(-1)]
        if len(pas):
            dpas = np.min(np.linalg.norm(flat[:, None] - pas[None], axis=-1), axis=1).reshape(nx, ny)
        else:
            dpas = np.full((nx, ny), np.inf)
        waitable = (wid >= self.narrow) & (dpas >= 0.8)
        obst = [(pos[k], self.d_obst if not coop[k] else self.d_agent) for k in range(self.N) if k not in agents]

        def cell(p):
            return (int(np.clip((p[0] - lo[0]) / res, 0, nx - 1)), int(np.clip((p[1] - lo[1]) / res, 0, ny - 1)))

        def bfs(src, ok):
            dist = np.full((nx, ny), np.inf)
            dq = deque()
            for c in src:
                dist[c] = 0.0
                dq.append(c)
            while dq:
                c = dq.popleft()
                for dx, dy in NB8:
                    q = (c[0] + dx, c[1] + dy)
                    if 0 <= q[0] < nx and 0 <= q[1] < ny and ok[q] and dist[q] == np.inf:
                        dist[q] = dist[c] + res * (1.414 if dx and dy else 1.0)
                        dq.append(q)
            return dist

        spec = {}
        for k in agents:
            s = cell(pos[k])
            # a robot that already stands closer to a wall / obstacle than the margins may stay
            # that close, not get closer (else a jammed robot has no legal move at all)
            ok = clr >= min(self.free_clear, clr[s] - 0.01)
            for q, r in obst:
                ok &= np.linalg.norm(C - q, axis=-1) >= min(r, np.linalg.norm(C[s] - q) - 0.01)
            ok[s] = True
            reach = bfs([s], ok) < np.inf
            f = self.field(k, flat).reshape(nx, ny)
            if arrived[k] or f[reach].min() < 0.3:        # goal inside the area: go there, stay
                goal = self.env.goal[0, k].numpy()
                ex = reach & (np.linalg.norm(C - goal, axis=-1) < 0.2)
                if not ex.any():                           # goal taken / cut off: wait aside
                    w = reach & waitable
                    ex = w & (f <= f[w].min() + 1.2) if w.any() else reach & (f <= f[reach].min() + 0.05)
                leave = False
            else:                                          # leave the area towards the goal
                border = np.zeros((nx, ny), bool)
                border[[0, -1], :] = True
                border[:, [0, -1]] = True
                ex = reach & border & (f <= f[reach & border].min() + 0.25) if (reach & border).any() else None
                leave = ex is not None and f[ex].min() <= f[reach].min() + 0.25
                if not leave:      # way out blocked: wait in a wide spot, out of everyone's way
                    w = reach & waitable
                    ex = w & (f <= f[w].min() + 1.2) if w.any() else reach & (f <= f[reach].min() + 0.05)
            exits = list(zip(*np.nonzero(ex)))
            h = bfs(exits, ok)
            spec[k] = dict(start=s, ok=ok, exits=set(exits), h=h, leave=leave)
            if getattr(self, "debug", False):
                print("agent", k, "reach", int(reach.sum()), "wide&reach", int((reach & (wid >= self.narrow)).sum()),
                      "exits", [C[e].round(1).tolist() for e in exits[:4]])
                print("agent", k, "start", C[s].round(2), "leave", leave, "n_exits", len(exits),
                      "h0", round(float(h[s]), 2), "region", lo.round(2), hi.round(2))

        start_c = {k: C[spec[k]["start"]] for k in agents}

        def thr(k, o):   # robots that start closer than d_agent may not get closer still
            return min(self.d_agent, np.linalg.norm(start_c[k] - start_c[o]) - 0.01)

        def astar(k, plans):
            """plans: {robot: (path, stays_at_end)} already planned (higher priority)."""
            sp = spec[k]
            start, h, ok = sp["start"], sp["h"], sp["ok"]
            if not np.isfinite(h[start]):
                if getattr(self, "debug", False): print("  astar", k, "unreachable")
                return None
            T = 160
            # occupancy of the robots planned before, per time step (their discs, pairwise
            # threshold); a step t is blocked if a disc covers the cell at t-1 or t
            occ = np.zeros((T + 3, nx, ny), bool)
            for o, (P, stays) in plans.items():
                th_o = thr(k, o)
                for t in range(T + 3):
                    if t < len(P):
                        q = P[t]
                    elif stays:
                        q = P[-1]
                    else:
                        break
                    occ[t] |= np.linalg.norm(C - q, axis=-1) < th_o
            # (t and t-1 only: with t+1 too, a robot could never retreat in front of one that
            # drives towards it; lock-step execution keeps both at their step anyway)
            blocked = occ.copy()
            blocked[1:] |= occ[:-1]
            # fut[t] = blocked at some step >= t (can a robot stop here for good from t on?)
            fut = np.flip(np.logical_or.accumulate(np.flip(blocked, 0), 0), 0)

            def clash(c, t):
                return blocked[min(t, T + 2)][c]

            def can_stay(c, t):
                return not fut[min(t + 1, T + 2)][c]

            openl = [(h[start], 0.0, 0, start)]
            came = {(start, 0): None}
            g_of = {(start, 0): 0.0}
            n_exp = 0
            while openl:
                _, g, t, c = heapq.heappop(openl)
                n_exp += 1
                if n_exp > int(getattr(self, "max_exp", 150000)):
                    if getattr(self, "debug", False): print("  astar", k, "cap")
                    return None
                if c in sp["exits"] and t >= 1 and (sp["leave"] or can_stay(c, t)):
                    path, key = [], (c, t)
                    while key is not None:
                        path.append(C[key[0]])
                        key = came[key]
                    return np.array(path[::-1])
                if t >= T:
                    continue
                for dx, dy in NB8 + [(0, 0)]:
                    q = (c[0] + dx, c[1] + dy)
                    if not (0 <= q[0] < nx and 0 <= q[1] < ny) or not ok[q]:
                        continue
                    if clash(q, t + 1):
                        continue
                    g2 = g + (0.1 if (dx, dy) == (0, 0) else res * (1.414 if dx and dy else 1.0))
                    key = (q, t + 1)
                    if g2 < g_of.get(key, np.inf):
                        g_of[key] = g2
                        came[key] = (c, t)
                        heapq.heappush(openl, (g2 + h[q], g2, t + 1, q))
            if getattr(self, "debug", False): print("  astar", k, "exhausted after", n_exp, "blocked at start t1:", bool(blocked[1][start]))
            return None

        fail = None
        travel = [k for k in agents if spec[k]["leave"]]
        stay = [k for k in agents if not spec[k]["leave"]]
        if len(agents) <= 4:                  # every priority order, staying robots included
            orders = list(itertools.permutations(agents))
            stay = []
        else:
            orders = [tuple(np.random.permutation(travel)) for _ in range(16)]
        t_start = time.time()
        best = None
        dropped = []
        while best is None:
            for order in orders:
                if time.time() - t_start > self.plan_budget_s:
                    break
                plans = {k: (start_c[k][None], True) for k in dropped}   # could not plan: hold still
                paths = {}
                ok_all = True
                for k in [x for x in order if x not in dropped] + [x for x in stay if x not in dropped]:
                    P = astar(k, plans)
                    if P is None:
                        ok_all = False
                        fail = k
                        if getattr(self, "debug", False):
                            print("order", order, "dropped", dropped, "fail", k, "planned", list(paths))
                        break
                    paths[k] = P
                    plans[k] = (P, not spec[k]["leave"])
                if ok_all and paths:
                    T = max(len(P) for P in paths.values())
                    if best is None or T < best["T"]:
                        best = dict(paths=paths, T=T, leave={k: spec[k]["leave"] for k in paths})
                    if time.time() - t_start > self.plan_budget_s / 2:
                        break
            if best is None:
                cand = [k for k in agents if k not in dropped]
                if len(cand) <= 1 or time.time() - t_start > 2 * self.plan_budget_s:
                    return "no plan"
                dropped.append(fail if fail in cand else cand[-1])
                rest = [k for k in agents if k not in dropped]
                orders = list(itertools.permutations(rest))[:24] if rest else [()]
                stay = []
        # drop the waits at the end of each path (lock step holds them anyway)
        return best
