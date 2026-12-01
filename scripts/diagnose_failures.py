"""Why do the remaining episodes fail? Per-episode conditions and failure type for a policy.

python scripts/diagnose_failures.py policies/mixed_v1 --scenario warehouse --width 1.2 --robots 8 \
    --tasks 128 --envs 1024 --seed0 6000

One episode per env (same tasks as eval_unseen with the same --seed0). For every episode:
  - conditions: number of plain-Nav2 robots, message-loss rate, robot types
  - outcome: success / failure; for failures, which robots did not arrive (type, plain-Nav2 or ours)
  - failure type: "deadlock" if no unarrived robot got 5 cm closer to its goal in the last 20 s,
    else "slow" (still progressing at the time limit)
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from navrl.marl.env import BatchedEnv, env_kwargs, make_taskset  # noqa: E402
from navrl.marl.mappo import Agent  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="agent_best.pt")
    ap.add_argument("--scenario", default="warehouse")
    ap.add_argument("--width", type=float, default=1.2)
    ap.add_argument("--robots", type=int, default=8)
    ap.add_argument("--tasks", type=int, default=128)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--seed0", type=int, default=6000)
    ap.add_argument("--stuck", type=float, default=20.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args = json.load(open(f"{a.run}/args.json"))
    ekw = env_kwargs(args)
    ts = make_taskset(a.scenario, a.width, a.robots, a.tasks, seed0=a.seed0)
    env = BatchedEnv([ts], a.envs, device=dev, seed=11, **ekw)
    ag = Agent(env.obs_dim, env.N, env.n_actions).to(dev)
    sd = torch.load(f"{a.run}/{a.ckpt}", map_location=dev)
    ag.load_state_dict({k: v for k, v in sd.items() if not k.startswith("critic.")}, strict=False)
    ag.eval()
    E = env.E
    env.reset_envs(torch.ones(E, dtype=torch.bool, device=dev))
    obs = env.obs()
    first = torch.zeros(E, dtype=torch.bool, device=dev)
    best = env.d2g.clone()
    last_prog = torch.zeros_like(best)
    rows = [None] * E
    with torch.no_grad():
        while not first.all():
            snap = {k: getattr(env, k).clone() for k in ("coop", "rtype", "loss_rate", "arrived", "real", "t")}
            obs, _, d, info = env.step(ag.dist(obs).sample())
            if d.any():
                ids = d.nonzero()[:, 0]
                for j, e in enumerate(ids.tolist()):
                    if first[e]:
                        continue
                    real = snap["real"][e]
                    failed = (real & ~snap["arrived"][e]).nonzero()[:, 0].tolist()
                    succ = bool(info["success"][j])
                    t = float(snap["t"][e])
                    stuck = max((t - float(last_prog[e, i]) for i in failed), default=0.0)
                    rows[e] = {
                        "success": succ,
                        "n_plain": int((real & ~snap["coop"][e]).sum()),
                        "loss": float(snap["loss_rate"][e].max()),
                        "types": [env.fleet[k] for k in snap["rtype"][e][real].tolist()],
                        "failed": [{"type": env.fleet[int(snap["rtype"][e, i])], "plain": not bool(snap["coop"][e, i])}
                                   for i in ([] if succ else failed)],
                        "kind": None if succ else ("deadlock" if stuck >= a.stuck else "slow"),
                    }
                first[ids] = True
                best[ids] = env.d2g[ids]
                last_prog[ids] = 0.0
            better = env.d2g < best - 0.05
            best = torch.where(better, env.d2g, best)
            last_prog = torch.where(better, env.t[:, None].expand_as(best), last_prog)
    R = [r for r in rows if r is not None]
    n = len(R)
    print(f"{a.scenario} w={a.width} n={a.robots}: {n} episodes, success {np.mean([r['success'] for r in R]):.1%}")
    print("\nsuccess by number of plain-Nav2 robots:")
    by = defaultdict(list)
    for r in R:
        by[min(r["n_plain"], 3)].append(r["success"])
    for k in sorted(by):
        print(f"  {k}{'+' if k == 3 else ' '} plain: {np.mean(by[k]):6.1%}  ({len(by[k])} episodes)")
    print("\nsuccess by message-loss rate:")
    by = defaultdict(list)
    for r in R:
        by[min(int(r["loss"] / 0.1), 2)].append(r["success"])
    for k in sorted(by):
        print(f"  loss {['0-10', '10-20', '20-30'][k]} %: {np.mean(by[k]):6.1%}  ({len(by[k])} episodes)")
    print("\nsuccess by number of delivery robots (fast, large):")
    by = defaultdict(list)
    for r in R:
        by[min(r["types"].count("delivery"), 4)].append(r["success"])
    for k in sorted(by):
        print(f"  {k}{'+' if k == 4 else ' '} delivery: {np.mean(by[k]):6.1%}  ({len(by[k])} episodes)")
    F = [r for r in R if not r["success"]]
    print(f"\nfailures: {len(F)}")
    print("  type:", dict(Counter(r["kind"] for r in F)))
    fr = [f for r in F for f in r["failed"]]
    print("  robots that did not arrive:", len(fr), "| plain-Nav2:", sum(f["plain"] for f in fr),
          "| by type:", dict(Counter(f["type"] for f in fr)))
    print("  failures with >= 1 plain-Nav2 robot not arrived:", sum(any(f["plain"] for f in r["failed"]) for r in F))
    if a.out:
        json.dump(R, open(a.out, "w"))


if __name__ == "__main__":
    main()
