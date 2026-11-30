"""Rule baselines in the GPU env, one episode per env, on held-out tasks."""
import argparse, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from navrl.marl.env import BatchedEnv, env_kwargs, make_taskset, PROCEED, YIELD

def always(env):
    return torch.zeros(env.E, env.N, dtype=torch.long, device=env.dev)

def sequential(env):  # strict ID priority: robot i moves only after robots 0..i-1 arrived
    prev_done = torch.cumprod(torch.cat([torch.ones(env.E, 1, device=env.dev), env.arrived[:, :-1].float()], 1), 1).bool()
    return torch.where(prev_done, PROCEED, YIELD).long()

def run(env, pol):
    E = env.E; env.reset_envs(torch.ones(E, dtype=torch.bool, device=env.dev))
    first = torch.zeros(E, dtype=torch.bool, device=env.dev)
    succ = torch.zeros(E, device=env.dev); mk = torch.full((E,), float("nan"), device=env.dev)
    while not first.all():
        _, _, done, info = env.step(pol(env))
        if done.any():
            ids = done.nonzero()[:, 0]; new = ~first[ids]
            succ[ids[new]] = info["success"][new]; mk[ids[new]] = info["makespan"][new]; first[ids] = True
    return succ.mean().item(), mk[~mk.isnan()].mean().item() if (~mk.isnan()).any() else float("nan")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scenario", default="corridor_swap")
    ap.add_argument("--width", type=float, default=1.1); ap.add_argument("--robots", type=int, default=4)
    ap.add_argument("--fleet", nargs="+"); ap.add_argument("--p-uncoop", type=float, default=0.0)
    ap.add_argument("--msg-loss", type=float, default=0.0)
    a = ap.parse_args()
    env = BatchedEnv([make_taskset(a.scenario, a.width, a.robots, 256, seed0=5000)], 256, seed=7, **env_kwargs(vars(a)))
    for name, pol in [("always proceed", always), ("sequential priority", sequential)]:
        s, m = run(env, pol)
        print(f"{a.scenario} {a.width} n={a.robots} {name:20s}: success {s:.3f}  makespan {m:.1f}s", flush=True)
