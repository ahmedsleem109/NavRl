"""Train MAPPO in the GPU env.

python scripts/train_mappo.py --scenario corridor_swap --width 1.1 --robots 2 --steps 20e6 --out runs/r4_corridor
"""
import argparse, csv, json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from navrl.marl.env import BatchedEnv, env_kwargs, tasksets_from_args
from navrl.marl.mappo import Agent, PPOConfig, evaluate, train

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", nargs="+", default=["corridor_swap"])
    ap.add_argument("--width", type=float, nargs="+", default=[1.1])
    ap.add_argument("--robots", type=int, nargs="+", default=[2],
                    help="robot counts; smaller tasks are padded to the largest (pad_taskset)")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--steps", type=float, default=20e6)
    ap.add_argument("--tasks", type=int, default=256, help="training tasks per scenario x width x robots")
    ap.add_argument("--eval-tasks", type=int, default=64, help="held-out tasks per combination")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-temp", type=float, default=78.0, help="pause training at this GPU temp (C)")
    ap.add_argument("--init", help="agent.pt to warm-start the actor (and obs norm) from; critic is fresh")
    ap.add_argument("--eval-greedy", action="store_true", help="greedy eval (default: sampled, as deployed)")
    ap.add_argument("--fleet", nargs="+", help="mixed fleet robot types, e.g. burger waffle delivery")
    ap.add_argument("--p-uncoop", type=float, default=0.0, help="P(robot is plain Nav2, no messages)")
    ap.add_argument("--msg-loss", type=float, default=0.0, help="max per-episode message-loss rate")
    ap.add_argument("--make-way", action="store_true", help="4th action MAKE_WAY (pull over)")
    ap.add_argument("--body", action="store_true", help="real body contacts (sim-to-Gazebo)")
    ap.add_argument("--act-delay", type=float, default=0.0, help="P(keep previous action one more decision)")
    ap.add_argument("--obs-noise", type=float, default=0.0, help="pose noise std (m) in observations")
    ap.add_argument("--ext-obs", action="store_true", help="extended observation even if homogeneous")
    ap.add_argument("--out", default="runs/r4_corridor")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)
    torch.manual_seed(a.seed)
    train_ts = tasksets_from_args(vars(a), a.tasks, seed0=1000)
    eval_ts = tasksets_from_args(vars(a), a.eval_tasks, seed0=5000)  # held out
    print(f"{len(train_ts)} task sets, {sum(len(t.starts) for t in train_ts)} training tasks, "
          f"{sum(len(t.fields) for t in train_ts)} fields", flush=True)
    ekw = env_kwargs(vars(a))
    env = BatchedEnv(train_ts, a.envs, seed=a.seed, **ekw)
    eval_env = BatchedEnv(eval_ts, 512, seed=a.seed + 1, **ekw)
    agent = Agent(env.obs_dim, env.N, env.n_actions).to(env.dev)
    if a.init:
        sd = {k: v for k, v in torch.load(a.init).items() if not k.startswith("critic.")}
        agent.load_state_dict(sd, strict=False)
    f = open(f"{a.out}/log.csv", "w", newline=""); w = None
    def log(row):
        global w
        if w is None:
            w = csv.DictWriter(f, fieldnames=list(row) + ["eval_success", "eval_makespan", "eval_contacts"],
                               extrasaction="ignore"); w.writeheader()
        w.writerow(row); f.flush()
        keys = ["update", "agent_steps", "success", "makespan", "p_proceed", "p_yield", "p_backoff",
                "p_makeway", "entropy", "sps", "minutes", "gpu_temp", "eval_success", "eval_makespan"]
        print(" ".join(f"{k}={row[k]:.3g}" if isinstance(row[k], float) else f"{k}={row[k]}"
                       for k in keys if k in row), flush=True)
    train(env, agent, PPOConfig(), int(a.steps), log=log,
          eval_fn=lambda ag: evaluate(eval_env, ag, greedy=a.eval_greedy), eval_every=10, ckpt=f"{a.out}/agent.pt",
          max_temp=a.max_temp, resume_temp=a.max_temp - 3)
