"""Evaluate a trained policy in the GPU env: greedy vs sampled, training vs held-out tasks."""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from navrl.marl.env import BatchedEnv, env_kwargs, make_taskset
from navrl.marl.mappo import Agent, evaluate

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--fleet", nargs="+"); ap.add_argument("--p-uncoop", type=float)
    ap.add_argument("--msg-loss", type=float)
    ap.add_argument("--ckpt", default="agent.pt")
    a = ap.parse_args()
    args = json.load(open(f"{a.run}/args.json"))
    ekw = env_kwargs(args)  # evaluation conditions: as trained unless overridden
    if a.fleet: ekw["fleet"] = a.fleet
    if a.p_uncoop is not None: ekw["p_uncoop"] = a.p_uncoop
    if a.msg_loss is not None: ekw["msg_loss"] = a.msg_loss
    print("eval conditions:", ekw)
    for name, seed0, n in [("train tasks", 1000, args["tasks"]), ("held-out tasks", 5000, 256)]:
        ts = [make_taskset(args["scenario"], w, args["robots"], n, seed0=seed0) for w in args["width"]]
        env = BatchedEnv(ts, a.envs, seed=7, **ekw)
        agent = Agent(env.obs_dim, env.N, env.n_actions).to(env.dev)
        agent.load_state_dict(torch.load(f"{a.run}/{a.ckpt}")); agent.eval()
        for greedy in (True, False):
            r = evaluate(env, agent, greedy=greedy)
            print(f"{name:15s} {'greedy ' if greedy else 'sampled'}: success {r['eval_success']:.3f}  "
                  f"makespan {r['eval_makespan']:.1f}s  contacts {r['eval_contacts']:.2f}", flush=True)
