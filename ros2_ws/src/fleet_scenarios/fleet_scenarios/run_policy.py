"""Run the learned right-of-way policy on top of each robot's Nav2 stack in Gazebo.

ros2 launch fleet_scenarios multi_robot_launch.py world:=corridor_swap_w110_wf task:=n4_s5000 \
    model:=waffle_gt_gated.model params_file:=<share>/params/nav2_mppi_policy.yaml
ros2 run fleet_scenarios run_policy --world corridor_swap_w110_wf --task n4_s5000 \
    --run /path/to/runs/r5b_corridor_n8_mv --out ep.npz

Every 0.2 s of sim time each robot's policy picks an action, which drives its own Nav2:
  PROCEED  -> NavigateToPose(own goal)                        velocity gate open
  YIELD    -> hold: the gate sends zero velocity (Nav2 keeps its goal)
  MAKE_WAY -> NavigateToPose(nearby free spot off the others' routes)
  BACK_OFF -> NavigateToPose(point 0.6 m back along own route)
Parked robots (goal reached, latched) hold, make way, or drive back to their spot.
The gate: Nav2's /robotN/cmd_vel -> this node -> /robotN/cmd_vel_gated -> Gazebo base
(waffle_gt_gated.model). The policy itself runs in the torch venv (navrl.marl.policy_server)
behind a pipe. Saves the same episode file as run_scenario (+ actions), so gz_analyze /
a2_report work unchanged.
"""
import argparse
import json
import math
import os
import subprocess
import time

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose

from fleet_scenarios.run_scenario import Runner

PROCEED, YIELD, BACK_OFF, MAKE_WAY = 0, 1, 2, 3
REPO = os.environ.get("NAVRL_REPO", os.path.expanduser("~/navRl"))


class PolicyRunner(Runner):
    def __init__(self, starts, goals, timeout, server_cmd, decision_dt=0.2):
        super().__init__(starts, goals, timeout)
        self.srv = subprocess.Popen(server_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    text=True, cwd=REPO)
        hello = json.loads(self.srv.stdout.readline())
        assert hello.get("ready") and hello["n"] == self.n, hello
        self.decision_dt = decision_dt
        self.next_decision = None
        self.action = np.zeros(self.n, int)
        self.hold = np.zeros(self.n, bool)
        self.nav_target = [None] * self.n      # (x, y) of the active Nav2 goal
        self.seq = np.zeros(self.n, int)        # ignore results of preempted goals
        self.log["action"] = []
        self.pub = [self.create_publisher(Twist, f"/robot{i}/cmd_vel_gated", 10) for i in range(self.n)]
        for i in range(self.n):
            self.create_subscription(Twist, f"/robot{i}/cmd_vel", lambda m, i=i: self._cmd(i, m), 10)

    # ---------------------------------------------------------------- velocity gate
    def _cmd(self, i, m):
        self.pub[i].publish(Twist() if self.hold[i] else m)

    # ---------------------------------------------------------------- Nav2 goals
    def send_to(self, i, xy, yaw=None):
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = float(xy[0]), float(xy[1])
        if yaw is None:
            yaw = math.atan2(xy[1] - self.pose[i][1], xy[0] - self.pose[i][0])
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.seq[i] += 1
        s = int(self.seq[i])
        self.nav_target[i] = (float(xy[0]), float(xy[1]))
        fut = self.nav_clients[i].send_goal_async(g)
        fut.add_done_callback(lambda f, i=i, s=s: self._accepted2(i, s, f))

    def _accepted2(self, i, s, fut):
        h = fut.result()
        if s != self.seq[i]:
            return
        if not h.accepted:
            self.nav_target[i] = None
            return
        self.handles[i] = h
        h.get_result_async().add_done_callback(lambda f, i=i, s=s: self._result2(i, s, f))

    def _result2(self, i, s, fut):
        if s != self.seq[i]:
            return
        if fut.result().status != GoalStatus.STATUS_SUCCEEDED:
            self.retries[i] += 1
        self.nav_target[i] = None   # finished or failed: the next decision re-sends if needed

    def _latch(self):
        for i in range(self.n):
            if not self.done[i] and np.linalg.norm(self.pose[i][:2] - self.goals[i]) < self.goal_tol:
                self.done[i] = True
                self.goal_events.append((self.now() - self.t0, i))

    # ---------------------------------------------------------------- decisions
    def _decide(self):
        msg = {"t": self.now() - self.t0, "pose": self.pose.tolist(), "vel": self.vel.tolist(),
               "arrived": self.done.astype(int).tolist()}
        self.srv.stdin.write(json.dumps(msg) + "\n")
        self.srv.stdin.flush()
        out = json.loads(self.srv.stdout.readline())
        self.action = np.array(out["action"], int)
        tgt = np.array(out["target"], float)
        for i in range(self.n):
            a = self.action[i]
            at_goal = np.linalg.norm(self.pose[i][:2] - self.goals[i]) < self.goal_tol
            if a == YIELD or (a == PROCEED and self.done[i] and at_goal):
                self.hold[i] = True
                continue
            self.hold[i] = False
            if a == PROCEED:
                want, yaw = self.goals[i], (self.goal_yaw[i] if self.goal_yaw is not None else None)
            else:   # MAKE_WAY / BACK_OFF
                want, yaw = tgt[i], None
                if np.linalg.norm(want - self.pose[i][:2]) < 0.15:
                    self.hold[i] = True
                    continue
            cur = self.nav_target[i]
            if cur is None or np.linalg.norm(np.asarray(cur) - want) > 0.3:
                self.send_to(i, want, yaw)

    def _tick(self):
        if self.t0 is None:
            if all(c.server_is_ready() for c in self.nav_clients) and self.now() > 0:
                self.t0 = self.now()
                self.wall0 = time.time()
                self.next_decision = self.t0
            return
        self._latch()
        if self.now() >= self.next_decision:
            self.next_decision += self.decision_dt
            self._decide()
        for i in range(self.n):  # keep held robots still even if Nav2 publishes nothing
            if self.hold[i]:
                self.pub[i].publish(Twist())
        L = self.log
        L["t"].append(self.now() - self.t0)
        L["pos"].append(self.pose[:, :2].copy())
        L["yaw"].append(self.pose[:, 2].copy())
        L["v"].append(self.vel[:, 0].copy())
        L["w"].append(self.vel[:, 1].copy())
        L["active"].append(~self.done)
        L["action"].append(np.where(self.hold, YIELD, self.action))

    def close(self):
        try:
            self.srv.stdin.close()
            self.srv.wait(timeout=5)
        except Exception:
            self.srv.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", required=True, help="training run dir (args.json + checkpoint)")
    ap.add_argument("--ckpt", default="agent_best.pt")
    ap.add_argument("--python", default=os.path.join(REPO, ".venv-gpu/bin/python"))
    ap.add_argument("--timeout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a, ros_args = ap.parse_known_args()
    share = get_package_share_directory("fleet_scenarios")
    task_file = os.path.join(share, "tasks", a.world + ".yaml")
    meta = yaml.safe_load(open(task_file))
    task = meta["tasks"][a.task]
    n = len(task["starts"])
    timeout = a.timeout or 90.0 + 30.0 * n
    cmd = [a.python, "-m", "navrl.marl.policy_server", "--run", os.path.abspath(a.run), "--ckpt", a.ckpt,
           "--task-file", task_file, "--task", a.task, "--seed", str(a.seed)]
    rclpy.init(args=ros_args)
    node = PolicyRunner(task["starts"], task["goals"], timeout, cmd)
    try:
        while rclpy.ok() and not node.finished():
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.close()
    for h in node.handles:
        if h is not None and not isinstance(h, (str, tuple)):
            h.cancel_goal_async()
    for p in node.pub:
        p.publish(Twist())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **{k: np.asarray(v) for k, v in node.log.items()},
                        goals=node.goals, retries=node.retries,
                        goal_events=np.asarray(node.goal_events).reshape(-1, 2),
                        stalls=node.stalls, missed=node.missed,
                        rtf=(node.now() - node.t0) / max(time.time() - node.wall0, 1e-9)
                        if node.t0 is not None else np.nan,
                        meta=json.dumps({"world": a.world, "task": a.task, "n": n, "method": "learned",
                                         "run": a.run, "ckpt": a.ckpt,
                                         "scenario": meta["scenario"], "width": meta["width"],
                                         "layout": meta.get("layout", "burger"), "timeout": timeout}))
    node.get_logger().info(f"done: reached {int(node.done.sum())}/{n}, nav retries {node.retries.tolist()}, "
                           f"stalls {node.stalls.tolist()}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
