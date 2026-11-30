"""Side-by-side demo video: plain Nav2 behaviour (always proceed = B0) vs the learned policy on the
same held-out task (GPU env, top-down 2D).

python scripts/demo_video.py runs/r5_corridor_n4_w110_v2 --out results/demo/corridor_n4.mp4

The task is the first held-out seed (>= 5000) where B0 fails and the learned policy succeeds; the
end card gives the rates over all 256 held-out tasks so the example is not mistaken for the average.
"""
import argparse, json, os, sys
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Circle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from navrl.marl.env import BatchedEnv, env_kwargs, make_taskset, PROCEED, YIELD, BACK_OFF
from navrl.marl.mappo import Agent

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
ACT_COL = {PROCEED: "#2e7d32", YIELD: "#f9a825", BACK_OFF: "#c62828"}
ACT_NAME = {PROCEED: "go", YIELD: "yield", BACK_OFF: "back off"}


def rollout(env, policy, t_max):
    env.reset_envs(torch.ones(1, dtype=torch.bool, device=env.dev))
    obs = env.obs()
    fr = []
    while True:
        a = policy(obs)
        fr.append(dict(pose=env.pose[0].cpu().numpy().copy(), arrived=env.arrived[0].cpu().numpy().copy(),
                       t=float(env.t[0]), act=a[0].cpu().numpy().copy()))
        obs, _, done, info = env.step(a)
        if done[0]:
            ok = bool(info["success"][0])
            fr.append(dict(fr[-1], arrived=np.ones_like(fr[-1]["arrived"]) if ok else fr[-1]["arrived"],
                           t=fr[-1]["t"] + 0.2))
            return fr, ok
        if fr[-1]["t"] >= t_max:
            return fr, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--ckpt", default="agent.pt")
    ap.add_argument("--out", default="results/demo/demo.mp4")
    ap.add_argument("--speedup", type=float, default=8.0)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--stats", default="learned 74 %  |  best hand-made rule (B2) 50 %*  |  plain Nav2 0 %\n* B2 measured in sim2d on 20 seeds; same-seed comparison pending",
                    help="held-out rates for the end card")
    a = ap.parse_args()
    args = json.load(open(f"{a.run}/args.json"))
    ekw = env_kwargs(args)
    torch.manual_seed(0)
    agent = None
    for seed in range(5000, 5100):
        ts = make_taskset(args["scenario"], args["width"][0], args["robots"], 1, seed0=seed)
        env = BatchedEnv([ts], 1, seed=seed, **ekw)
        if agent is None:
            agent = Agent(env.obs_dim, env.N, env.n_actions).to(env.dev)
            agent.load_state_dict(torch.load(f"{a.run}/{a.ckpt}")); agent.eval()
        with torch.no_grad():
            learned, ok_l = rollout(env, lambda o: agent.dist(o).sample(), env.timeout_e[0].item())
        if not ok_l:
            continue
        b0, ok_b = rollout(env, lambda o: torch.zeros(1, env.N, dtype=torch.long, device=env.dev),
                           learned[-1]["t"] + 20)
        if not ok_b:
            break
    print(f"task seed {seed}: learned {learned[-1]['t']:.0f} s, B0 failed")
    scn, N = ts.scn, env.N
    rad = env.rad[0].cpu().numpy(); goals = ts.goals[0]
    T = max(len(learned), len(b0))
    step = max(1, int(round(a.speedup / (a.fps * 0.2))))
    W, H = scn.size

    fig, axs = plt.subplots(2, 1, figsize=(12.8, 7.2), dpi=100)
    fig.patch.set_facecolor("white")
    writer = FFMpegWriter(fps=a.fps, bitrate=4000)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    def card(lines, n_frames):
        fig.clf()
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        y = 0.75
        for txt, size, w in lines:
            ax.text(0.5, y, txt, ha="center", va="center", fontsize=size, weight=w, wrap=True)
            y -= 0.11 if size > 20 else 0.08
        for _ in range(n_frames):
            writer.grab_frame()

    with writer.saving(fig, a.out, dpi=100):
        card([("Decentralized right-of-way in narrow shared spaces", 26, "bold"),
              ("Robots from different vendors share narrow spaces with no central coordinator.", 16, "normal"),
              ("Hand-made rules (Nav2 defaults, priority yielding, traffic lights) deadlock as density grows.", 16, "normal"),
              ("Our approach: each robot runs a small learned policy (MAPPO) on local sensing and messages,", 16, "normal"),
              ("choosing go / yield / back off at 5 Hz on top of its normal Nav2-like controller.", 16, "normal")],
             a.fps * 6)
        card([(f"{N} robots swap ends of a {args['width'][0]} m corridor", 24, "bold"),
              ("Same unseen task, same robots, same controller.", 16, "normal"),
              ("Top: plain Nav2 behaviour (always drive to goal).   Bottom: learned policy.", 16, "normal"),
              ("Ring colour = policy action: green go, yellow yield, red back off.", 16, "normal"),
              (f"Playback {a.speedup:.0f}x real time.", 14, "normal")], a.fps * 5)
        fig.clf()
        axs = fig.subplots(2, 1)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.02, hspace=0.25)
        for k in range(0, T, step):
            for ax, (name, fr, ok) in zip(axs, [("Plain Nav2 (no coordination)", b0, False),
                                                ("Learned policy (ours)", learned, True)]):
                f = fr[min(k, len(fr) - 1)]
                ax.clear()
                ax.imshow(scn.grid, origin="lower", extent=[0, W, 0, H], cmap="Greys", vmin=0, vmax=1.4)
                ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
                for i in range(N):
                    c = COLORS[i % len(COLORS)]
                    ax.plot(*goals[i], marker="x", color=c, ms=10, mew=2.5)
                    tr = np.array([g["pose"][i, :2] for g in fr[:min(k, len(fr) - 1) + 1:2]])
                    ax.plot(tr[:, 0], tr[:, 1], color=c, lw=1, alpha=0.5)
                    x, y, th = f["pose"][i]
                    edge = "black" if (not ok or f["arrived"][i]) else ACT_COL[int(f["act"][i])]
                    ax.add_patch(Circle((x, y), rad[i], fc=c, ec=edge, lw=3 if ok else 1.5,
                                        alpha=0.4 if f["arrived"][i] else 0.9))
                    ax.plot([x, x + rad[i] * np.cos(th)], [y, y + rad[i] * np.sin(th)], color="white", lw=2)
                done_n = int(f["arrived"].sum())
                status = ""
                if k >= len(fr) - 1:
                    status = "  -  ALL ARRIVED" if done_n == N else "  -  DEADLOCK"
                ax.set_title(f"{name}    t = {f['t']:5.1f} s    arrived {done_n}/{N}{status}",
                             fontsize=14, weight="bold", color="#2e7d32" if (ok and done_n == N) else
                             ("#c62828" if status else "black"))
            writer.grab_frame()
        for _ in range(a.fps * 2):
            writer.grab_frame()
        card([("Result on 256 unseen tasks (success = all robots reach their goals)", 22, "bold"),
              (a.stats, 18, "normal"),
              ("At 8 robots every hand-made rule gets 0 %: that is the target of the next run.", 16, "normal"),
              ("2D simulation, identical robots. Next: mixed fleets, non-cooperative robots, Gazebo / Nav2.", 14, "normal")], a.fps * 6)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
