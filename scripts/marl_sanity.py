"""Sanity checks of the GPU env with scripted policies (R2/R3 smoke test)."""
import sys, time
import torch
sys.path.insert(0, ".")
from navrl.marl.env import BatchedEnv, make_taskset, PROCEED, YIELD

def run(env, policy, max_eps):
    res = {"success": [], "makespan": [], "contacts": [], "frac": []}
    obs = env.obs(); steps = 0; t0 = time.time()
    while len(res["success"]) < max_eps:
        obs, r, done, info = env.step(policy(env)); steps += 1
        for k in res:
            if k in info: res[k] += info[k].tolist()
    torch.cuda.synchronize(); dt = time.time() - t0
    s = torch.tensor(res["success"]); m = torch.tensor(res["makespan"])
    return dict(eps=len(s), success=s.mean().item(), makespan=m[~m.isnan()].mean().item() if (~m.isnan()).any() else float("nan"),
                frac=torch.tensor(res["frac"]).mean().item(), contacts=sum(res["contacts"]),
                agent_steps_per_s=steps * env.E * env.N / dt)

always = lambda env: torch.zeros(env.E, env.N, dtype=torch.long, device=env.dev)
def r1_yields(env):  # robot 0 has priority: the others wait until it arrives
    a = torch.full((env.E, env.N), YIELD, dtype=torch.long, device=env.dev)
    a[:, 0] = PROCEED
    a[env.arrived[:, 0]] = PROCEED
    return a

if __name__ == "__main__":
    w = float(sys.argv[1]) if len(sys.argv) > 1 else 1.1
    E = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    t0 = time.time(); ts1 = make_taskset("corridor_swap", w, 1, 32); ts2 = make_taskset("corridor_swap", w, 2, 64)
    print(f"tasksets built in {time.time() - t0:.1f}s; fields: {len(ts2.fields)}")
    solo = BatchedEnv([ts1], E)
    print("solo, proceed:", run(solo, always, E))
    env = BatchedEnv([ts2], E)
    print("2 robots, always proceed (B0):", run(env, always, E))
    env = BatchedEnv([ts2], E)
    print("2 robots, robot 1 yields:", run(env, r1_yields, E))
