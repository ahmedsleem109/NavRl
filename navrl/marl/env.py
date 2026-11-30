"""GPU-batched multi-robot env for MARL (PyTorch). E envs x N robots, all on one device.

Each robot runs a Nav2-like local stack every physics step (dt = 0.05 s):
  sampling controller (7 x 11 constant-command rollouts over 1.5 s, the same critics as
  navrl/sim2d/controller.py) -> collision monitor -> acceleration limits -> unicycle
  integration with blocking contacts.
Global path guidance: a geodesic distance field per goal, from the same Dijkstra planner as
sim2d (navrl/sim2d/planner.py; robots don't see each other there, as in Nav2's global
planner). The path-follow critic is "field value at the rollout end" (progress along the
planned route) instead of sim2d's "distance to a look-ahead point": same intent, no explicit
path needed on the GPU. Differences to sim2d are measured in R2 (sim2d stays the reference
simulator for evaluation).

The policy acts at 5 Hz per robot with a discrete coordination action:
  0 PROCEED  - the local stack drives towards the goal
  1 YIELD    - stop
  2 BACK_OFF - the local stack drives *away* from the goal along free space (retreat)

Multi-vendor site options (all off by default = the homogeneous R4/R5 setup):
  fleet     robot types drawn per robot per episode (sizes, speeds, accelerations differ).
            Tasks are sampled for the largest type (waffle), so every type fits.
  p_uncoop  probability that a robot is non-cooperative: plain Nav2 (always PROCEED), sends no
            messages. Other robots still *sense* it (pose, heading, speed, size).
  msg_loss  per-episode message-loss rate drawn in [0, msg_loss]; each neighbour message is
            dropped independently every decision. A non-cooperative robot = all messages lost.
  ext_obs   observation with size/speed and a "message received" flag (required by the above).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from navrl.sim2d import maps
from navrl.sim2d.controller import ROBOTS, ControllerParams
from navrl.sim2d.planner import GridPlanner

PROCEED, YIELD, BACK_OFF = 0, 1, 2
N_ACTIONS = 3
K_NEIGH = 3          # neighbours in the observation
SENSE = 4.0          # m, neighbour sensing range


def _fill_field(d: np.ndarray, res: float, iters: int = 80) -> np.ndarray:
    """Extend a geodesic field into cells off the planning graph (inflation zone), so that
    bilinear lookups near walls stay finite. Grows outwards with the max edge cost."""
    f = d.copy()
    big = np.nanmax(np.where(np.isfinite(f), f, np.nan)) + 10.0
    for _ in range(iters):
        if np.isfinite(f).all():
            break
        g = np.pad(f, 1, constant_values=np.inf)
        nb = np.min(np.stack([g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx]
                              for dy in (-1, 0, 1) for dx in (-1, 0, 1)]), 0)
        f = np.minimum(f, nb + 4.0 * res)
    return np.where(np.isfinite(f), f, big)


@dataclass
class TaskSet:
    """Tasks of one map (CPU precompute)."""
    scn: maps.Scenario
    starts: np.ndarray   # (K, N, 3)
    goals: np.ndarray    # (K, N, 2)
    field_idx: np.ndarray  # (K, N) index into the field stack
    fields: list         # list of (h, w) arrays
    planner_res: float


def make_taskset(scenario: str, width: float, n: int, n_tasks: int, robot: str = "waffle",
                 seed0: int = 1000) -> TaskSet:
    """Training tasks use seeds >= 1000 (evaluation in sim2d uses seeds 0..99)."""
    spec = ROBOTS[robot]
    scn = maps.make(scenario, width, robot)
    planner = GridPlanner(scn, spec.radius)
    starts, goals, fidx, fields, cell_of = [], [], [], [], {}
    s = seed0
    while len(starts) < n_tasks:
        rng = np.random.default_rng(s)
        s += 1
        try:
            st, gl = scn.sample_task(n, rng, spec.radius)
        except RuntimeError:
            continue
        row = []
        for g in gl:
            c = planner.cell(g)
            if c not in cell_of:
                d, _ = planner.field(g)
                cell_of[c] = len(fields)
                fields.append(_fill_field(d.reshape(planner.shape), planner.res))
            row.append(cell_of[c])
        starts.append(st); goals.append(gl); fidx.append(row)
    return TaskSet(scn, np.array(starts), np.array(goals), np.array(fidx), fields, planner.res)


def env_kwargs(args: dict) -> dict:
    """BatchedEnv multi-vendor options from a run's args (old runs: homogeneous defaults)."""
    fleet = args.get("fleet") or None
    pu, ml = args.get("p_uncoop", 0.0), args.get("msg_loss", 0.0)
    ext = bool((fleet and len(fleet) > 1) or pu > 0 or ml > 0 or args.get("ext_obs", False))
    return dict(fleet=fleet, p_uncoop=pu, msg_loss=ml, ext_obs=ext)


class BatchedEnv:
    def __init__(self, tasksets: list[TaskSet], n_envs: int, robot: str = "waffle",
                 device: str = "cuda", params: ControllerParams | None = None, seed: int = 0,
                 decision_hz: float = 5.0, dt: float = 0.05, goal_tol: float = 0.2,
                 timeout: float | None = None, fleet: list[str] | None = None,
                 p_uncoop: float = 0.0, msg_loss: float = 0.0, ext_obs: bool = False):
        self.dev = torch.device(device)
        self.spec = ROBOTS[robot]
        self.fleet = list(fleet) if fleet else [robot]
        assert max(ROBOTS[r].radius for r in self.fleet) <= self.spec.radius + 1e-9, \
            "tasks are sampled for `robot`: it must be the largest fleet type"
        self.p_uncoop, self.msg_loss, self.ext_obs = p_uncoop, msg_loss, ext_obs
        assert ext_obs or (len(self.fleet) == 1 and p_uncoop == 0 and msg_loss == 0), \
            "fleet / p_uncoop / msg_loss need ext_obs=True"
        # per-type spec table: radius, vx_max, vx_min, wz_max, acc_v, acc_w
        self.spec_tab = torch.tensor([[ROBOTS[r].radius, ROBOTS[r].vx_max, ROBOTS[r].vx_min,
                                       ROBOTS[r].wz_max, ROBOTS[r].acc_v, ROBOTS[r].acc_w]
                                      for r in self.fleet], device=self.dev, dtype=torch.float32)
        self.p = params or ControllerParams()
        self.E = n_envs
        self.N = tasksets[0].starts.shape[1]
        assert all(t.starts.shape[1] == self.N for t in tasksets), "one robot count per env"
        self.dt, self.goal_tol = dt, goal_tol
        self.substeps = int(round(1.0 / (decision_hz * dt)))
        self.timeout = timeout if timeout is not None else 90.0 + 30.0 * self.N
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        f32 = dict(device=self.dev, dtype=torch.float32)

        # ---- maps (padded stack) and fields (padded stack)
        self.res = tasksets[0].scn.res
        H = max(t.scn.grid.shape[0] for t in tasksets); W = max(t.scn.grid.shape[1] for t in tasksets)
        clr = np.zeros((len(tasksets), H, W), np.float32)
        wid = np.zeros_like(clr)
        for m, t in enumerate(tasksets):
            h, w = t.scn.grid.shape
            clr[m, :h, :w] = t.scn.clearance
            wid[m, :h, :w] = t.scn.passage_width()
        self.clear = torch.tensor(clr, **f32)
        self.width = torch.tensor(wid, **f32)
        self.fres = tasksets[0].planner_res
        fh = max(f.shape[0] for t in tasksets for f in t.fields)
        fw = max(f.shape[1] for t in tasksets for f in t.fields)
        flist, starts, goals, fidx, map_of_task = [], [], [], [], []
        for m, t in enumerate(tasksets):
            off = len(flist)
            for f in t.fields:
                pad = np.full((fh, fw), f.max(), np.float32)
                pad[:f.shape[0], :f.shape[1]] = f
                flist.append(pad)
            starts.append(t.starts); goals.append(t.goals); fidx.append(t.field_idx + off)
            map_of_task += [m] * len(t.starts)
        self.fields = torch.tensor(np.stack(flist), **f32)
        self.task_starts = torch.tensor(np.concatenate(starts), **f32)
        self.task_goals = torch.tensor(np.concatenate(goals), **f32)
        self.task_fidx = torch.tensor(np.concatenate(fidx), device=self.dev, dtype=torch.long)
        self.task_map = torch.tensor(map_of_task, device=self.dev, dtype=torch.long)
        self.n_tasks = len(self.task_starts)

        # ---- controller samples (fixed grid in [-1, 1], scaled per robot)
        p, s = self.p, self.spec
        self.Hs = int(round(p.horizon / p.dt))
        vv = torch.linspace(0, 1, p.n_v, **f32)
        ww = torch.linspace(-1, 1, p.n_w, **f32)
        V, Wg = torch.meshgrid(vv, ww, indexing="ij")
        self.v_frac, self.w_frac = V.reshape(-1), Wg.reshape(-1)   # (S,)
        self.tt = torch.arange(1, self.Hs + 1, **f32) * p.dt          # (Hs,)

        # ---- state
        E, N = self.E, self.N
        self.pose = torch.zeros(E, N, 3, **f32)
        self.vel = torch.zeros(E, N, 2, **f32)
        self.goal = torch.zeros(E, N, 2, **f32)
        self.fidx = torch.zeros(E, N, dtype=torch.long, device=self.dev)
        self.map = torch.zeros(E, dtype=torch.long, device=self.dev)
        self.arrived = torch.zeros(E, N, dtype=torch.bool, device=self.dev)
        self.t = torch.zeros(E, **f32)
        self.t_goal = torch.zeros(E, N, **f32)
        self.action = torch.zeros(E, N, dtype=torch.long, device=self.dev)
        self.d2g = torch.zeros(E, N, **f32)
        self.d2g0 = torch.zeros(E, N, **f32)
        self.contacts = torch.zeros(E, **f32)
        self.task = torch.zeros(E, dtype=torch.long, device=self.dev)
        self.rtype = torch.zeros(E, N, dtype=torch.long, device=self.dev)
        self.coop = torch.ones(E, N, dtype=torch.bool, device=self.dev)
        self.loss_rate = torch.zeros(E, **f32)
        self.rad = torch.zeros(E, N, **f32); self.vmax = torch.zeros_like(self.rad)
        self.vmin = torch.zeros_like(self.rad); self.wmax = torch.zeros_like(self.rad)
        self.accv = torch.zeros_like(self.rad); self.accw = torch.zeros_like(self.rad)
        self.reset_envs(torch.ones(E, dtype=torch.bool, device=self.dev))

    # ------------------------------------------------------------------ lookups
    def _clear_at(self, m, pts):
        """Nearest-cell clearance (as sim2d). m (B,), pts (B, ..., 2)."""
        Hh, Ww = self.clear.shape[1:]
        ix = (pts[..., 0] / self.res).long().clamp(0, Ww - 1)
        iy = (pts[..., 1] / self.res).long().clamp(0, Hh - 1)
        mm = m.view(-1, *([1] * (pts.dim() - 2))).expand_as(ix)
        return self.clear[mm, iy, ix]

    def _width_at(self, m, pts):
        Hh, Ww = self.width.shape[1:]
        ix = (pts[..., 0] / self.res).long().clamp(0, Ww - 1)
        iy = (pts[..., 1] / self.res).long().clamp(0, Hh - 1)
        mm = m.view(-1, *([1] * (pts.dim() - 2))).expand_as(ix)
        return self.width[mm, iy, ix]

    def _field_at(self, fi, pts):
        """Bilinear geodesic-field lookup. fi (B,), pts (B, ..., 2)."""
        fh, fw = self.fields.shape[1:]
        u = pts[..., 0] / self.fres - 0.5
        v = pts[..., 1] / self.fres - 0.5
        x0 = u.floor().clamp(0, fw - 2); y0 = v.floor().clamp(0, fh - 2)
        ax = (u - x0).clamp(0, 1); ay = (v - y0).clamp(0, 1)
        x0 = x0.long(); y0 = y0.long()
        ff = fi.view(-1, *([1] * (pts.dim() - 2))).expand_as(x0)
        F = self.fields
        f00 = F[ff, y0, x0]; f01 = F[ff, y0, x0 + 1]; f10 = F[ff, y0 + 1, x0]; f11 = F[ff, y0 + 1, x0 + 1]
        return (f00 * (1 - ax) + f01 * ax) * (1 - ay) + (f10 * (1 - ax) + f11 * ax) * ay

    # ------------------------------------------------------------------ reset
    def reset_envs(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        task = torch.randint(0, self.n_tasks, (k,), generator=self.gen, device=self.dev)
        self.task[mask] = task
        self.pose[mask] = self.task_starts[task]
        self.vel[mask] = 0
        self.goal[mask] = self.task_goals[task]
        self.fidx[mask] = self.task_fidx[task]
        self.map[mask] = self.task_map[task]
        self.arrived[mask] = False
        self.t[mask] = 0
        self.t_goal[mask] = 0
        self.action[mask] = PROCEED
        self.contacts[mask] = 0
        N = self.N
        self.rtype[mask] = torch.randint(0, len(self.fleet), (k, N), generator=self.gen, device=self.dev)
        self.coop[mask] = torch.rand(k, N, generator=self.gen, device=self.dev) >= self.p_uncoop
        self.loss_rate[mask] = torch.rand(k, generator=self.gen, device=self.dev) * self.msg_loss
        sp = self.spec_tab[self.rtype]                               # (E, N, 6)
        self.rad, self.vmax, self.vmin, self.wmax, self.accv, self.accw = sp.unbind(-1)
        d = self._d2g()
        self.d2g[mask] = d[mask]
        self.d2g0[mask] = d[mask]

    def _d2g(self):
        E, N = self.E, self.N
        return self._field_at(self.fidx.view(-1), self.pose[..., :2].reshape(-1, 1, 2)).view(E, N)

    # ------------------------------------------------------------------ local stack
    def _controller(self, speed_scale):
        """Velocity command per robot from the sampling controller. Returns (E, N, 2)."""
        E, N, p, s = self.E, self.N, self.p, self.spec
        B = E * N
        pose = self.pose.view(B, 3)
        vmax = self.vmax.view(B, 1) * speed_scale.view(B, 1)
        vmin = self.vmin.view(B, 1)
        V = vmin + (vmax - vmin) * self.v_frac                     # (B, S)
        Wc = self.wmax.view(B, 1) * self.w_frac                    # (B, S)
        # constant-command rollouts in the robot frame: (B, S, Hs)
        th = Wc[..., None] * self.tt
        small = Wc.abs() < 1e-4
        ws = torch.where(small, torch.ones_like(Wc), Wc)[..., None]
        xr = torch.where(small[..., None], V[..., None] * self.tt, V[..., None] / ws * torch.sin(th))
        yr = torch.where(small[..., None], torch.zeros_like(th), V[..., None] / ws * (1 - torch.cos(th)))
        c, sn = torch.cos(pose[:, 2])[:, None, None], torch.sin(pose[:, 2])[:, None, None]
        pts = torch.stack([pose[:, 0, None, None] + c * xr - sn * yr,
                           pose[:, 1, None, None] + sn * xr + c * yr], -1)   # (B, S, Hs, 2)
        r = (self.rad.view(B) + p.collision_margin)[:, None, None]  # (B, 1, 1)
        m = self.map.repeat_interleave(N)
        clr = self._clear_at(m, pts) - r
        infeasible = (clr < 0).any(-1)
        rep = torch.exp(-clr.clamp(min=0) / p.repulsion_scale).mean(-1)
        # other robots, static at their current pose (like a costmap obstacle layer)
        others = self.pose[..., :2]                                   # (E, N, 2)
        oth = others[:, None].expand(E, N, N, 2).reshape(B, N, 2)
        self_mask = torch.eye(N, dtype=torch.bool, device=self.dev).repeat(E, 1)  # (B, N)
        dist_o = (oth - pose[:, None, :2]).norm(dim=-1)
        valid = ~self_mask & (dist_o < 2.5)
        rad_o = self.rad[:, None].expand(E, N, N).reshape(B, N)       # other robots' radii
        d = (pts[:, :, :, None, :] - oth[:, None, None]).norm(dim=-1) - rad_o[:, None, None]
        d = torch.where(valid[:, None, None], d, torch.full_like(d, 1e3)).amin(-1)  # (B, S, Hs)
        dclr = d - r
        infeasible |= (dclr < 0).any(-1)
        rep = rep + torch.exp(-dclr.clamp(min=0) / p.repulsion_scale).mean(-1)
        # progress along the planned route; BACK_OFF retreats (sign flipped)
        fi = self.fidx.view(B)
        f_end = self._field_at(fi, pts[:, :, -1])
        f_mid = self._field_at(fi, pts[:, :, ::3]).mean(-1)
        sign = torch.where(self.action.view(B) == BACK_OFF, -1.0, 1.0)[:, None]
        J = p.Obstacles * rep + p.PreferForward * (-V).clamp(min=0) \
            + sign * (p.PathFollow * f_end + p.PathAlign * f_mid)
        # final approach: distance to the goal itself (as sim2d's Goal critic)
        near = (self.d2g.view(B) < p.goal_activate)[:, None] & (sign > 0)
        J = torch.where(near, p.Obstacles * rep + p.Goal * (pts[:, :, -1] - self.goal.view(B, 1, 2)).norm(dim=-1), J)
        J = torch.where(infeasible, torch.full_like(J, float("inf")), J)
        k = J.argmin(-1)
        ok = torch.isfinite(J.gather(1, k[:, None]))[:, 0]
        cmd = torch.stack([V.gather(1, k[:, None])[:, 0], Wc.gather(1, k[:, None])[:, 0]], -1)
        cmd = torch.where(ok[:, None], cmd, torch.zeros_like(cmd))
        return cmd.view(E, N, 2)

    def _collision_monitor(self, cmd, stop_x=0.12, slow_x=0.45, slow_ratio=0.4):
        E, N, s = self.E, self.N, self.spec
        pos, yaw = self.pose[..., :2], self.pose[..., 2]
        rel = pos[:, None] - pos[:, :, None]                      # (E, i, j, 2): j relative to i
        c, sn = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
        x = c * rel[..., 0] + sn * rel[..., 1]
        y = -sn * rel[..., 0] + c * rel[..., 1]
        eye = torch.eye(N, dtype=torch.bool, device=self.dev)
        rsum = self.rad[:, :, None] + self.rad[:, None, :]          # (E, i, j)
        lat = (y.abs() < rsum + 0.03) & ~eye & (x > 0)
        ahead = x - rsum
        stop = (lat & (ahead < stop_x)).any(-1)
        slow = (lat & (ahead < slow_x)).any(-1)
        v = cmd[..., 0]
        fwd = v > 0
        v = torch.where(fwd & stop, torch.zeros_like(v), torch.where(fwd & slow, v * slow_ratio, v))
        return torch.stack([v, cmd[..., 1]], -1)

    def _physics(self, speed_scale):
        s, dt = self.spec, self.dt
        cmd = self._controller(speed_scale)
        cmd = self._collision_monitor(cmd)
        yield_ = self.action == YIELD
        cmd = torch.where(yield_[..., None], torch.zeros_like(cmd), cmd)
        cmd = torch.where(self.arrived[..., None], torch.zeros_like(cmd), cmd)
        v = torch.clamp(cmd[..., 0], self.vel[..., 0] - self.accv * dt, self.vel[..., 0] + self.accv * dt)
        w = torch.clamp(cmd[..., 1], self.vel[..., 1] - self.accw * dt, self.vel[..., 1] + self.accw * dt)
        x, y, th = self.pose.unbind(-1)
        small = w.abs() < 1e-6
        th2 = th + w * dt
        ws = torch.where(small, torch.ones_like(w), w)
        nx = torch.where(small, x + v * dt * torch.cos(th), x + v / ws * (torch.sin(th2) - torch.sin(th)))
        ny = torch.where(small, y + v * dt * torch.sin(th), y - v / ws * (torch.cos(th2) - torch.cos(th)))
        th2 = (th2 + math.pi) % (2 * math.pi) - math.pi
        # sequential contact resolution in robot order (as sim2d)
        for i in range(self.N):
            p_new = torch.stack([nx[:, i], ny[:, i]], -1)
            p_old = self.pose[:, i, :2]
            c_new = self._clear_at(self.map, p_new[:, None])[:, 0]
            c_old = self._clear_at(self.map, p_old[:, None])[:, 0]
            hit = (c_new < self.rad[:, i] * 0.999) & (c_new < c_old - 1e-9)
            others = self.pose[..., :2].clone()
            d_new = (others - p_new[:, None]).norm(dim=-1)
            d_old = (others - p_old[:, None]).norm(dim=-1)
            touch = (d_new < self.rad[:, i:i + 1] + self.rad) & (d_new < d_old)
            touch[:, i] = False
            hit_r = touch.any(-1)
            self.contacts += (hit_r & (v[:, i].abs() > 1e-3)).float()
            hit = hit | hit_r
            moved = ~hit & ~self.arrived[:, i]
            self.pose[:, i, 0] = torch.where(moved, nx[:, i], self.pose[:, i, 0])
            self.pose[:, i, 1] = torch.where(moved, ny[:, i], self.pose[:, i, 1])
            self.pose[:, i, 2] = torch.where(self.arrived[:, i], self.pose[:, i, 2], th2[:, i])
            self.vel[:, i, 0] = torch.where(moved, v[:, i], torch.zeros_like(v[:, i]))
            self.vel[:, i, 1] = torch.where(self.arrived[:, i], torch.zeros_like(w[:, i]), w[:, i])
        # goals (not while backing off, as sim2d)
        reach = ((self.pose[..., :2] - self.goal).norm(dim=-1) < self.goal_tol) & ~self.arrived \
            & (self.action != BACK_OFF)
        self.t_goal = torch.where(reach, self.t[:, None] + dt, self.t_goal)
        self.arrived |= reach
        self.vel[self.arrived] = 0
        self.t += dt

    # ------------------------------------------------------------------ RL interface
    def step(self, action, speed_scale=None):
        """action (E, N) long. Returns obs, reward (E, N), done (E,), info."""
        action = torch.where(self.coop, action, torch.full_like(action, PROCEED))  # plain Nav2
        self.action = torch.where(self.arrived, torch.zeros_like(action), action)
        if speed_scale is None:
            speed_scale = torch.ones(self.E, self.N, device=self.dev)
        d_prev = self.d2g.clone()
        arrived_prev = self.arrived.clone()
        for _ in range(self.substeps):
            self._physics(speed_scale)
        self.d2g = self._d2g()
        # team reward: mean progress + arrivals - time, shared by all robots of an env
        prog = (d_prev - self.d2g).clamp(-0.5, 0.5)
        prog = torch.where(arrived_prev, torch.zeros_like(prog), prog)
        new = (self.arrived & ~arrived_prev).float()
        r_ind = 2.0 * prog + 3.0 * new - 0.01 * (~self.arrived).float()
        reward = r_ind.mean(1, keepdim=True).expand(-1, self.N).clone()
        all_done = self.arrived.all(1)
        timeout = self.t >= self.timeout
        done = all_done | timeout
        info = {}
        if done.any():
            info = {"success": all_done[done].float(), "frac": self.arrived[done].float().mean(1),
                    "makespan": torch.where(all_done[done], self.t_goal[done].amax(1),
                                            torch.full_like(self.t[done], float("nan"))),
                    "contacts": self.contacts[done].clone()}
            self.reset_envs(done)
        return self.obs(), reward, done, info

    def obs(self):
        """Egocentric local observation per robot: (E, N, OBS_DIM)."""
        E, N, s = self.E, self.N, self.spec
        B = E * N
        pos, yaw = self.pose[..., :2], self.pose[..., 2]
        fi = self.fidx.view(B)
        p = pos.reshape(B, 2)
        # route direction: negative field gradient
        e = 0.1
        gx = self._field_at(fi, (p + torch.tensor([e, 0.], device=self.dev))[:, None])[:, 0] - \
            self._field_at(fi, (p - torch.tensor([e, 0.], device=self.dev))[:, None])[:, 0]
        gy = self._field_at(fi, (p + torch.tensor([0., e], device=self.dev))[:, None])[:, 0] - \
            self._field_at(fi, (p - torch.tensor([0., e], device=self.dev))[:, None])[:, 0]
        g = -torch.stack([gx, gy], -1)
        g = g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        c, sn = torch.cos(yaw).view(B), torch.sin(yaw).view(B)
        g_loc = torch.stack([c * g[:, 0] + sn * g[:, 1], -sn * g[:, 0] + c * g[:, 1]], -1)
        # passage width along the route direction
        m = self.map.repeat_interleave(N)
        look = torch.tensor([0.0, 0.5, 1.0, 2.0], device=self.dev)
        wpts = p[:, None] + look[None, :, None] * g[:, None]
        width = self._width_at(m, wpts) / 2.0
        own = torch.cat([self.vel.view(B, 2) / torch.stack([self.vmax, self.wmax], -1).view(B, 2),
                         (self.d2g.view(B, 1) / 10.0).clamp(max=2.0), g_loc, width,
                         self.arrived.view(B, 1).float()], -1)
        if self.ext_obs:
            own = torch.cat([own, self.rad.view(B, 1) / 0.3, self.vmax.view(B, 1) / 0.5], -1)
        # neighbours (K nearest), in the robot frame
        rel = (pos[:, None] - pos[:, :, None])                     # (E, i, j, 2)
        dist = rel.norm(dim=-1)
        eye = torch.eye(N, dtype=torch.bool, device=self.dev)
        dist = torch.where(eye, torch.full_like(dist, 1e3), dist)
        K = K_NEIGH
        kk = min(K, N - 1)
        dk, jk = dist.topk(kk, dim=-1, largest=False)              # (E, N, kk)
        relk = rel.gather(2, jk[..., None].expand(-1, -1, -1, 2))
        cc, ss = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
        rx = cc * relk[..., 0] + ss * relk[..., 1]
        ry = -ss * relk[..., 0] + cc * relk[..., 1]
        yj = yaw[:, None].expand(E, N, N).gather(2, jk)
        dyaw = yj - yaw[..., None]
        vj = self.vel[..., 0][:, None].expand(E, N, N).gather(2, jk) / s.vx_max
        dj = (self.d2g[:, None].expand(E, N, N).gather(2, jk) / 10.0).clamp(max=2.0)
        aj = self.arrived[:, None].expand(E, N, N).gather(2, jk).float()
        actj = torch.nn.functional.one_hot(self.action[:, None].expand(E, N, N).gather(2, jk), N_ACTIONS).float()
        seen = (dk < SENSE).float()
        if self.ext_obs:
            g2 = lambda x: x[:, None].expand(E, N, N).gather(2, jk)
            vj = g2(self.vel[..., 0]) / 0.5                          # sensed speed, m/s scale
            msg = g2(self.coop) & (torch.rand(E, N, kk, generator=self.gen, device=self.dev)
                                   >= self.loss_rate[:, None, None])
            msg = msg.float() * seen
            sensed = torch.stack([rx / SENSE, ry / SENSE, torch.cos(dyaw), torch.sin(dyaw), vj,
                                  dk / SENSE, g2(self.rad) / 0.3], -1) * seen[..., None]
            comm = torch.cat([torch.stack([dj, aj, g2(self.vmax) / 0.5], -1), actj], -1) * msg[..., None]
            nb = torch.cat([sensed, comm, msg[..., None], seen[..., None]], -1)
            if kk < K:
                nb = torch.cat([nb, torch.zeros(E, N, K - kk, nb.shape[-1], device=self.dev)], 2)
            return torch.cat([own.view(E, N, -1), nb.view(E, N, -1)], -1)
        nb = torch.cat([torch.stack([rx / SENSE, ry / SENSE, torch.cos(dyaw), torch.sin(dyaw), vj, dj, aj,
                                     dk / SENSE], -1), actj], -1) * seen[..., None]
        nb = torch.cat([nb, seen[..., None]], -1)                  # (E, N, kk, F)
        if kk < K:
            nb = torch.cat([nb, torch.zeros(E, N, K - kk, nb.shape[-1], device=self.dev)], 2)
        return torch.cat([own.view(E, N, -1), nb.view(E, N, -1)], -1)

    @property
    def obs_dim(self):
        if self.ext_obs:
            return 2 + 1 + 2 + 4 + 1 + 2 + K_NEIGH * (7 + 3 + N_ACTIONS + 2)
        return 2 + 1 + 2 + 4 + 1 + K_NEIGH * (8 + N_ACTIONS + 1)

    @property
    def learners(self):
        """Robots whose actions are trained: cooperative and not yet arrived."""
        return self.coop & ~self.arrived
