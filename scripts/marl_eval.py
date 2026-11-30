"""Evaluate a trained policy in the GPU env: greedy vs sampled, training vs held-out tasks."""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from navrl.marl.env import BatchedEnv, make_taskset
from navrl.marl.mappo import Agent, evaluate

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--envs", type=int, default=512)
    a = ap.parse_args()
    args = json.load(open(f"{a.run}/args.json"))
    for name, seed0, n in [("train tasks", 1000, args["tasks"]), ("held-out tasks", 5000, 256)]:
        ts = [make_taskset(args["scenario"], w, args["robots"], n, seed0=seed0) for w in args["width"]]
        env = BatchedEnv(ts, a.envs, seed=7)
        agent = Agent(env.obs_dim, env.N).to(env.dev)
        agent.load_state_dict(torch.load(f"{a.run}/agent.pt")); agent.eval()
        for greedy in (True, False):
            r = evaluate(env, agent, greedy=greedy)
            print(f"{name:15s} {'greedy ' if greedy else 'sampled'}: success {r['eval_success']:.3f}  "
                  f"makespan {r['eval_makespan']:.1f}s  contacts {r['eval_contacts']:.2f}", flush=True)
