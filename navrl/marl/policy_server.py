"""Policy server for the Gazebo/Nav2 bridge: reads robot states as JSON lines on stdin, writes
actions and target points as JSON lines on stdout.

Runs in the torch venv (ROS 2 Humble's rclpy is Python 3.10, the torch venv is 3.11), started
by fleet_scenarios/run_policy.py. Observations, make-way spots and back-off points come from the
very same BatchedEnv code as training (one env, on the CPU), so the policy sees in Gazebo what
it saw in training, only the state comes from Gazebo.

in : {"t": s, "pose": [[x, y, yaw]] * N, "vel": [[v, w]] * N, "arrived": [0/1] * N,
      "decide": true|false}
out: {"action": [a] * N, "target": [[x, y]] * N, "cmd": [[v, w]] * N}
     decide=true: new actions (5 Hz); decide=false: keep the actions, only new commands.
     target = make-way spot / back-off point (the goal for PROCEED); cmd = the training env's own
     local controller + collision monitor for the current action. The bridge uses cmd for the
     short manoeuvres (BACK_OFF, MAKE_WAY), as a Nav2 behaviour would (cf. BackUp), and Nav2
     itself for PROCEED.
Each robot's action uses only its own observation (local sensing + neighbour messages): the
server is one process for convenience, not a central coordinator.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch
import yaml

from navrl.marl.env import (BACK_OFF, MAKE_WAY, PROCEED, YIELD, BatchedEnv, TaskSet, _fill_field,
                            env_kwargs)
from navrl.marl.mappo import Agent
from navrl.sim2d import maps
from navrl.sim2d.controller import ROBOTS
from navrl.sim2d.planner import GridPlanner


def taskset_from_gazebo(task_file: str, task: str, robot: str = "waffle") -> TaskSet:
    meta = yaml.safe_load(open(task_file))
    t = meta["tasks"][task]
    scn = maps.make(meta["scenario"], meta["width"], meta.get("layout", "burger"))
    planner = GridPlanner(scn, ROBOTS[robot].radius)
    starts = np.array(t["starts"], float)[None]
    goals = np.array(t["goals"], float)[None, :, :2]
    fields, fidx = [], []
    for g in goals[0]:
        d, _ = planner.field(g)
        fidx.append(len(fields))
        fields.append(_fill_field(d.reshape(planner.shape), planner.res))
    return TaskSet(scn, starts, goals, np.array([fidx]), fields, planner.res)


def back_off_points(env: BatchedEnv, dist: float = 0.6) -> torch.Tensor:
    """A point `dist` m back along each robot's route (up its goal field), (E, N, 2)."""
    E, N = env.E, env.N
    fi = env.fidx.view(-1)
    p = env.pose[..., :2].reshape(-1, 2).clone()
    ex = torch.tensor([0.05, 0.0]); ey = torch.tensor([0.0, 0.05])
    for _ in range(int(round(dist / 0.2))):
        gx = env._field_at(fi, (p + ex)[:, None])[:, 0] - env._field_at(fi, (p - ex)[:, None])[:, 0]
        gy = env._field_at(fi, (p + ey)[:, None])[:, 0] - env._field_at(fi, (p - ey)[:, None])[:, 0]
        g = torch.stack([gx, gy], -1)
        p = p + 0.2 * g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return p.view(E, N, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="agent_best.pt")
    ap.add_argument("--task-file", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--robot", default="waffle", help="robot type of every Gazebo robot")
    ap.add_argument("--greedy", action="store_true", help="argmax actions (default: sampled, as trained)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--uncoop", type=int, nargs="*", default=[],
                    help="robots that don't run navRl (e.g. another vendor's plain Nav2): sensed, "
                         "no messages, always proceed, as non-cooperative robots in training")
    ap.add_argument("--msg-loss", type=float, default=0.0,
                    help="probability that each neighbour message is lost (comparison condition C/D)")
    ap.add_argument("--liveness", action="store_true",
                    help="liveness layer: convoy retreat + deadlock planner (navrl/marl/liveness.py)")
    ap.add_argument("--no-park", action="store_true",
                    help="no parking guard (navrl/marl/park.py): arrived robots then may leave their goals")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    args = json.load(open(f"{a.run}/args.json"))
    ekw = env_kwargs(args)
    ts = taskset_from_gazebo(a.task_file, a.task, a.robot)
    env = BatchedEnv([ts], 1, device="cpu", seed=a.seed, **{**ekw, "p_uncoop": 0.0, "msg_loss": 0.0,
                                                                  "act_delay": 0.0, "obs_noise": 0.0})
    # every Gazebo robot is of type `robot`, cooperative, no message loss
    k = env.fleet.index(a.robot)
    env.rtype[:] = k
    env.coop[:] = True
    for i in a.uncoop:
        env.coop[:, i] = False
    env.loss_rate[:] = a.msg_loss
    sp = env.spec_tab[env.rtype]
    env.rad, env.vmax, env.vmin, env.wmax, env.accv, env.accw = sp.unbind(-1)
    env.boff, env.brad = env.body_tab[env.rtype].unbind(-1)
    agent = Agent(env.obs_dim, env.N, env.n_actions)
    sd = torch.load(f"{a.run}/{a.ckpt}", map_location="cpu")
    # the centralized critic is sized for the training robot count and only used in training;
    # each robot's decisions need the actor (and obs normalization) only
    agent.load_state_dict({k: v for k, v in sd.items() if not k.startswith("critic.")}, strict=False)
    agent.eval()
    live = None
    if a.liveness:
        from navrl.marl.liveness import Liveness
        live = Liveness(env, log=lambda m: print(m, file=sys.stderr, flush=True))
    from navrl.marl.park import ParkGuard
    park = None if a.no_park else ParkGuard(env)
    goals = env.goal[0].clone()
    last_target = goals.tolist()
    print(json.dumps({"ready": True, "n": env.N, "n_actions": env.n_actions}), flush=True)
    for line in sys.stdin:
        msg = json.loads(line)
        with torch.no_grad():
            env.pose[0] = torch.tensor(msg["pose"], dtype=torch.float32)
            env.vel[0] = torch.tensor(msg["vel"], dtype=torch.float32)
            if park is not None:
                env.arrived[0] = torch.tensor(park.arrived_flags(np.asarray(msg["pose"])[:, :2]))
            else:
                env.arrived[0] = torch.tensor(msg["arrived"], dtype=torch.bool)
            env.t[0] = msg["t"]
            env.d2g = env._d2g()
            if not msg.get("decide", True):
                cmd = env._collision_monitor(env._controller(torch.ones(1, env.N)))
                out = {"action": env.action[0].tolist(), "target": last_target,
                       "cmd": [[round(float(v), 4), round(float(w), 4)] for v, w in cmd[0]]}
                if live is not None:
                    out["mode"] = live.mode.tolist()
                print(json.dumps(out), flush=True)
                continue
            obs = env.obs()                        # uses last decision's actions, as in training
            d = agent.dist(obs)
            act = d.probs.argmax(-1) if a.greedy else d.sample()
            # same action handling as BatchedEnv.step
            act = torch.where(env.coop, act, torch.full_like(act, PROCEED))   # plain Nav2
            if env.n_actions > 3:
                parked = torch.where(env.coop & (act != BACK_OFF), act, torch.full_like(act, YIELD))
                act = torch.where(env.arrived, parked, act)
            else:
                act = torch.where(env.arrived, torch.zeros_like(act), act)
            over = [None] * env.N
            if park is not None:
                act, over = park.step(float(msg["t"]), act, np.asarray(msg["pose"])[:, :2])
            if live is not None:
                act, over_l = live.step(float(msg["t"]), act)
                over = [ol if ol is not None else op for ol, op in zip(over_l, over)]
            ours = torch.tensor([[o is not None for o in over]])
            env.action = act
            target = goals[None].clone()
            if env.n_actions > 3 and ((act == MAKE_WAY) & ~ours).any():
                env._make_way_targets((act == MAKE_WAY) & ~ours)
            for i, o in enumerate(over):
                if o is not None:
                    env.mw_target[0, i] = torch.tensor(o, dtype=torch.float32)
            if env.n_actions > 3 and (act == MAKE_WAY).any():
                target = torch.where((act == MAKE_WAY)[..., None], env.mw_target, target)
            if (act == BACK_OFF).any():
                target = torch.where((act == BACK_OFF)[..., None], back_off_points(env), target)
            cmd = env._collision_monitor(env._controller(torch.ones(1, env.N)))
        last_target = [[round(float(x), 3), round(float(y), 3)] for x, y in target[0]]
        out = {"action": act[0].tolist(), "target": last_target,
               "cmd": [[round(float(v), 4), round(float(w), 4)] for v, w in cmd[0]]}
        if live is not None:
            out["mode"] = live.mode.tolist()
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
