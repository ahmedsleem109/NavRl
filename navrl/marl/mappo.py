"""MAPPO with parameter sharing (decentralized actor, centralized critic) for BatchedEnv.

Actor: local observation -> coordination action (shared by all robots, so it scales to any N).
Critic: all robots' observations of the env (training only) -> team value. The reward is a
shared team reward, so one advantage per env is used for every robot's action.
"""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from .env import N_ACTIONS, BatchedEnv


class RunningNorm(nn.Module):
    def __init__(self, dim, eps=1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1])
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-6)).clamp(-10, 10)


def gpu_temp() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.split()[0])
    except Exception:
        return float("nan")


def cool_down(max_temp: float, resume_temp: float, log=print) -> float:
    """Block while the GPU is at or above max_temp, until it is below resume_temp.
    Returns seconds waited."""
    t = gpu_temp()
    if not t >= max_temp:
        return 0.0
    t0 = time.time()
    log({"cooling": t})
    while gpu_temp() >= resume_temp:
        time.sleep(2.0)
    return time.time() - t0


def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


class Agent(nn.Module):
    def __init__(self, obs_dim, n_robots, n_actions=N_ACTIONS):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, n_actions)
        self.critic = mlp(obs_dim * n_robots, 1)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.actor(self.norm(obs)))

    def value(self, obs):  # obs (E, N, D) -> (E,)
        return self.critic(self.norm(obs).flatten(1))[:, 0]


@dataclass
class PPOConfig:
    steps: int = 64            # decisions per rollout
    epochs: int = 4
    minibatches: int = 8
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    ent: float = 0.01
    vf: float = 0.5
    max_grad: float = 0.5
    anneal: bool = True        # linear lr decay to 0 (stops the late-training slip seen in R5 v2)


def train(env: BatchedEnv, agent: Agent, cfg: PPOConfig, total_steps: int, log=print,
          eval_fn=None, eval_every: int = 20, ckpt: str | None = None,
          max_temp: float = 78.0, resume_temp: float = 75.0):
    """total_steps = agent decisions (E * N * steps per update)."""
    dev, E, N, T = env.dev, env.E, env.N, cfg.steps
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    obs = env.obs()
    buf_obs = torch.zeros(T, E, N, env.obs_dim, device=dev)
    buf_act = torch.zeros(T, E, N, dtype=torch.long, device=dev)
    buf_logp = torch.zeros(T, E, N, device=dev)
    buf_mask = torch.zeros(T, E, N, device=dev)
    buf_rew = torch.zeros(T, E, device=dev)
    buf_done = torch.zeros(T, E, device=dev)
    buf_val = torch.zeros(T + 1, E, device=dev)
    n_updates = max(1, total_steps // (E * N * T))
    stats = {"success": [], "makespan": [], "contacts": [], "frac": []}
    t_start = time.time()
    cooled = 0.0
    best = -1.0
    for upd in range(1, n_updates + 1):
        cooled += cool_down(max_temp, resume_temp, log=lambda r: print(f"GPU {r['cooling']:.0f} C: pausing", flush=True))
        if cfg.anneal:
            for g in opt.param_groups:
                g["lr"] = cfg.lr * (1.0 - (upd - 1) / n_updates)
        t0 = time.time()
        with torch.no_grad():
            for t in range(T):
                agent.norm.update(obs[env.learners])
                d = agent.dist(obs)
                a = d.sample()
                buf_obs[t], buf_act[t], buf_logp[t] = obs, a, d.log_prob(a)
                buf_mask[t] = env.learners.float()
                buf_val[t] = agent.value(obs)
                obs, r, done, info = env.step(a)
                buf_rew[t] = r[:, 0]
                buf_done[t] = done.float()
                for k in stats:
                    if k in info:
                        stats[k] += info[k].tolist()
            buf_val[T] = agent.value(obs)
            adv = torch.zeros(T, E, device=dev)
            last = torch.zeros(E, device=dev)
            for t in reversed(range(T)):
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + cfg.gamma * buf_val[t + 1] * nonterm - buf_val[t]
                last = delta + cfg.gamma * cfg.lam * nonterm * last
                adv[t] = last
            ret = adv + buf_val[:T]
        # PPO update: samples are (t, e); each carries N robot actions
        idx = torch.randperm(T * E, device=dev)
        mb = (T * E) // cfg.minibatches
        f_obs = buf_obs.view(T * E, N, -1); f_act = buf_act.view(T * E, N)
        f_logp = buf_logp.view(T * E, N); f_mask = buf_mask.view(T * E, N)
        f_adv = adv.view(-1); f_ret = ret.view(-1)
        for _ in range(cfg.epochs):
            idx = torch.randperm(T * E, device=dev)
            for k in range(cfg.minibatches):
                j = idx[k * mb:(k + 1) * mb]
                o, a, lp0, m = f_obs[j], f_act[j], f_logp[j], f_mask[j]
                A = f_adv[j]
                A = (A - A.mean()) / (A.std() + 1e-8)
                d = agent.dist(o)
                lp = d.log_prob(a)
                ratio = (lp - lp0).exp()
                s1 = ratio * A[:, None]
                s2 = ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A[:, None]
                msum = m.sum().clamp(min=1)
                pg = -(torch.min(s1, s2) * m).sum() / msum
                ent = (d.entropy() * m).sum() / msum
                v = agent.value(o)
                vl = 0.5 * (v - f_ret[j]).pow(2).mean()
                loss = pg + cfg.vf * vl - cfg.ent * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad)
                opt.step()
        # log
        acts = buf_act[buf_mask.bool()]
        frac = torch.bincount(acts, minlength=env.n_actions).float() / max(1, acts.numel())
        ms = [x for x in stats["makespan"] if x == x]
        row = dict(update=upd, agent_steps=upd * E * N * T, eps=len(stats["success"]),
                   success=sum(stats["success"]) / max(1, len(stats["success"])),
                   frac_reached=sum(stats["frac"]) / max(1, len(stats["frac"])),
                   makespan=sum(ms) / len(ms) if ms else float("nan"),
                   contacts=sum(stats["contacts"]) / max(1, len(stats["contacts"])),
                   p_proceed=frac[0].item(), p_yield=frac[1].item(), p_backoff=frac[2].item(),
                   p_makeway=frac[3].item() if len(frac) > 3 else 0.0,
                   entropy=ent.item(), vloss=vl.item(),
                   sps=E * N * T / (time.time() - t0), minutes=(time.time() - t_start) / 60,
                   gpu_temp=gpu_temp(), cooled_min=cooled / 60)
        if eval_fn is not None and (upd % eval_every == 0 or upd == n_updates):
            row.update(eval_fn(agent))
            if ckpt:
                torch.save(agent.state_dict(), ckpt)
                if row.get("eval_success", -1) > best:
                    best = row["eval_success"]
                    torch.save(agent.state_dict(), ckpt.replace(".pt", "_best.pt"))
        log(row)
        stats = {k: [] for k in stats}
    return agent


@torch.no_grad()
def evaluate(env: BatchedEnv, agent: Agent, greedy: bool = True):
    """One episode per env (E episodes). Counting the first episodes to finish instead would
    over-sample successes, which end sooner than timeouts."""
    E = env.E
    env.reset_envs(torch.ones(E, dtype=torch.bool, device=env.dev))
    obs = env.obs()
    first = torch.zeros(E, dtype=torch.bool, device=env.dev)
    out = {k: torch.full((E,), float("nan"), device=env.dev) for k in ("success", "makespan", "contacts")}
    while not first.all():
        d = agent.dist(obs)
        a = d.probs.argmax(-1) if greedy else d.sample()
        obs, _, done, info = env.step(a)
        if done.any():
            ids = done.nonzero()[:, 0]
            new = ~first[ids]
            for k in out:
                out[k][ids[new]] = info[k][new]
            first[ids] = True
    ms = out["makespan"][~out["makespan"].isnan()]
    return {"eval_success": out["success"].mean().item(),
            "eval_makespan": ms.mean().item() if len(ms) else float("nan"),
            "eval_contacts": out["contacts"].mean().item()}
