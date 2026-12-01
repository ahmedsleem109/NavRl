"""Evaluate a trained policy on a layout (e.g. one it never trained on) next to rule baselines,
under the run's multi-vendor conditions, on held-out tasks (seeds 5000+), one episode per env.

python scripts/eval_unseen.py runs/r6_mix --scenario warehouse --widths 1.2 --robots 4 8

Rules (same env, same conditions; plain-Nav2 robots stay plain Nav2 under every method):
  always    every cooperative robot always proceeds (no coordination)
  seq_mw    strict ID order + make way + parked robots make way when a travelling robot is within
            1.5 m. Uses *global* knowledge (who has arrived anywhere): an upper-bound style rule,
            not deployable decentralized.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from navrl.marl.env import (MAKE_WAY, PROCEED, YIELD, BatchedEnv, env_kwargs,  # noqa: E402
                            make_taskset)
from navrl.marl.mappo import Agent  # noqa: E402


def run(env, pol):
    E = env.E
    env.reset_envs(torch.ones(E, dtype=torch.bool, device=env.dev))
    obs = env.obs()
    first = torch.zeros(E, dtype=torch.bool, device=env.dev)
    out = {k: torch.full((E,), float("nan"), device=env.dev) for k in ("success", "frac", "makespan", "contacts")}
    while not first.all():
        obs, _, d, info = env.step(pol(env, obs))
        if d.any():
            ids = d.nonzero()[:, 0]
            new = ~first[ids]
            for k in out:
                out[k][ids[new]] = info[k][new]
            first[ids] = True
    mk = out["makespan"][~out["makespan"].isnan()]
    return {"success": out["success"].mean().item(), "frac": out["frac"].mean().item(),
            "makespan": mk.mean().item() if len(mk) else float("nan"), "contacts": out["contacts"].mean().item()}


def seq_mw(env, obs):
    ok = env.arrived | ~env.real
    pd = torch.cumprod(torch.cat([torch.ones(env.E, 1, device=env.dev), ok[:, :-1].float()], 1), 1).bool()
    a = torch.where(pd, PROCEED, MAKE_WAY).long()
    pos = env.pose[..., :2]
    d = (pos[:, :, None] - pos[:, None]).norm(dim=-1)
    near = ((d < 1.5) & (~env.arrived)[:, None, :]).any(-1)
    return torch.where(env.arrived, torch.where(near, MAKE_WAY, PROCEED).long(), a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="agent_best.pt")
    ap.add_argument("--scenario", default="warehouse")
    ap.add_argument("--widths", type=float, nargs="+", default=[1.2])
    ap.add_argument("--robots", type=int, nargs="+", default=[8])
    ap.add_argument("--tasks", type=int, default=128)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--device", default="auto", help="cuda | cpu | auto")
    ap.add_argument("--seed0", type=int, default=5000, help="first task seed (training eval/selection uses 5000+)")
    ap.add_argument("--p-uncoop", type=float)
    ap.add_argument("--msg-loss", type=float)
    ap.add_argument("--fleet", nargs="+")
    ap.add_argument("--methods", nargs="+", default=["learned", "always", "seq_mw"])
    ap.add_argument("--out", help="append results as JSON lines")
    a = ap.parse_args()
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    args = json.load(open(f"{a.run}/args.json"))
    ekw = env_kwargs(args)
    for k, v in (("p_uncoop", a.p_uncoop), ("msg_loss", a.msg_loss), ("fleet", a.fleet)):
        if v is not None:
            ekw[k] = v
    if not ekw.get("make_way"):
        a.methods = [m for m in a.methods if m != "seq_mw"]
    print("conditions:", ekw, flush=True)
    for w in a.widths:
        for n in a.robots:
            ts = make_taskset(a.scenario, w, n, a.tasks, seed0=a.seed0)
            for m in a.methods:
                env = BatchedEnv([ts], a.envs, device=a.device, seed=11, **ekw)
                if m == "learned":
                    ag = Agent(env.obs_dim, env.N, env.n_actions).to(env.dev)
                    sd = torch.load(f"{a.run}/{a.ckpt}", map_location=a.device)
                    # the critic depends on the robot count; only the actor is needed here
                    ag.load_state_dict({k: v for k, v in sd.items() if not k.startswith("critic.")}, strict=False)
                    ag.eval()
                    pol = lambda e, o, ag=ag: ag.dist(o).sample()
                elif m == "always":
                    pol = lambda e, o: torch.zeros(e.E, e.N, dtype=torch.long, device=e.dev)
                else:
                    pol = seq_mw
                with torch.no_grad():
                    r = run(env, pol)
                row = dict(run=a.run, seed0=a.seed0, scenario=a.scenario, width=w, robots=n, method=m, **r)
                print(f"{a.scenario} w={w} n={n} {m:8s} success {r['success']:.3f}  robots reached "
                      f"{r['frac']:.3f}  makespan {r['makespan']:.0f} s  contacts {r['contacts']:.2f}", flush=True)
                if a.out:
                    with open(a.out, "a") as f:
                        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
