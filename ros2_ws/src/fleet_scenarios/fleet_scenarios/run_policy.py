"""Run the learned right-of-way policy on top of each robot's Nav2 stack in Gazebo.

scripts/gz_policy_episode.sh corridor_swap_w110_wf n4_s5000 out.npz runs/r5b_corridor_n4_mv [gui]

Nav2 always navigates each robot to its own goal; the policy decides, every 0.2 s of sim time,
what reaches the wheels through a velocity gate (Nav2 /robotN/cmd_vel -> this node ->
/robotN/cmd_vel_gated -> Gazebo base, waffle_gt_gated.model):
  PROCEED  -> Nav2's command
  YIELD    -> zero velocity (Nav2 keeps its goal)
  BACK_OFF -> short manoeuvre: retreat along the own route      } the training env's local
  MAKE_WAY -> short manoeuvre: to a free spot off others' routes } controller + collision monitor,
                                                                   at 20 Hz (like Nav2's BackUp)
Parked robots (goal reached, latched) hold, make way, or drive back to their spot (Nav2 goal
re-sent). Why manoeuvres are not Nav2 goals: in the first smoke tests, turning BACK_OFF /
MAKE_WAY into NavigateToPose goals made Nav2 replan, turn round and preempt constantly; the
policy's quick reversals never happened and the corridor jammed (0/4 reached; the same task
in the training env: 99 %).
The policy runs in the torch venv (navrl.marl.policy_server) behind a pipe. Saves the same
episode file as run_scenario (+ actions), so gz_analyze / a2_report work unchanged.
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
from fleet_scenarios.safety_filter import SafetyFilter

PROCEED, YIELD, BACK_OFF, MAKE_WAY = 0, 1, 2, 3
REPO = os.environ.get("NAVRL_REPO", os.path.expanduser("~/navRl"))


class PolicyRunner(Runner):
    def __init__(self, starts, goals, timeout, server_cmd, decision_dt=0.2, ctrl_dt=0.05,
                 driver="nav2", smooth=0.2, shield=True):
        super().__init__(starts, goals, timeout)
        # CBF safety filter on every command that reaches a navRl robot (None: off)
        self.shield = SafetyFilter(self.n, np.ones(self.n, bool)) if shield else None
        self.mode = np.zeros(self.n, int)   # liveness layer mode from the policy server
        self.not_ours = set()               # other vendors' robots: never driven by navRl
        self.srv = subprocess.Popen(server_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    text=True, cwd=REPO)
        hello = json.loads(self.srv.stdout.readline())
        assert hello.get("ready") and hello["n"] == self.n, hello
        self.decision_dt = decision_dt
        self.driver = driver   # nav2: Nav2 drives PROCEED; trained: the training env's controller does
        self.next_decision = None
        self.action = np.zeros(self.n, int)
        self.gate = np.array(["nav2"] * self.n, dtype=object)   # nav2 | zero | cmd
        self.cmd = np.zeros((self.n, 2))
        # low-pass on the trained controller's commands (like Nav2's velocity smoother): its
        # argmin over 77 samples flips between near-equal options every tick under Gazebo's
        # odometry jitter; unsmoothed, the robots shuddered in place (smoke test trained2)
        self.smooth = smooth
        self.cmd_f = np.zeros((self.n, 2))
        self.nav_active = np.zeros(self.n, bool)
        self.resend_at = np.zeros(self.n)
        self.seq = np.zeros(self.n, int)
        self.log["action"] = []
        self.pub = [self.create_publisher(Twist, f"/robot{i}/cmd_vel_gated", 10) for i in range(self.n)]
        for i in range(self.n):
            self.create_subscription(Twist, f"/robot{i}/cmd_vel", lambda m, i=i: self._nav_cmd(i, m), 10)
        self.create_timer(ctrl_dt, self._ctrl)

    # ---------------------------------------------------------------- velocity gate
    def _nav_cmd(self, i, m):
        if self.gate[i] == "nav2":
            if self.shield is not None and self.t0 is not None:
                m.linear.x, m.angular.z = self.shield.filter(i, m.linear.x, m.angular.z, self.pose, self.vel)
            self.pub[i].publish(m)

    def _publish(self, i, v, w):
        if self.shield is not None and (v != 0.0 or w != 0.0):
            v, w = self.shield.filter(i, v, w, self.pose, self.vel)
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.pub[i].publish(m)

    # ---------------------------------------------------------------- Nav2 goal (own goal only)
    def send_goal(self, i):
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = map(float, self.goals[i])
        yaw = self.goal_yaw[i] if self.goal_yaw is not None else \
            math.atan2(self.goals[i][1] - self.pose[i][1], self.goals[i][0] - self.pose[i][0])
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.seq[i] += 1
        s = int(self.seq[i])
        self.nav_active[i] = True
        fut = self.nav_clients[i].send_goal_async(g)
        fut.add_done_callback(lambda f, i=i, s=s: self._accepted2(i, s, f))

    def _accepted2(self, i, s, fut):
        h = fut.result()
        if s != self.seq[i]:
            return
        if not h.accepted:
            self.nav_active[i] = False
            self.resend_at[i] = self.now() + 1.0
            return
        self.handles[i] = h
        h.get_result_async().add_done_callback(lambda f, i=i, s=s: self._result2(i, s, f))

    def _result2(self, i, s, fut):
        if s != self.seq[i]:
            return
        if fut.result().status != GoalStatus.STATUS_SUCCEEDED:
            self.retries[i] += 1
        self.nav_active[i] = False
        self.resend_at[i] = self.now() + 1.0

    def _latch(self):
        for i in range(self.n):
            if not self.done[i] and np.linalg.norm(self.pose[i][:2] - self.goals[i]) < self.goal_tol:
                self.done[i] = True
                self.goal_events.append((self.now() - self.t0, i))

    # ---------------------------------------------------------------- control loop (20 Hz)
    def _ctrl(self):
        if self.t0 is None:
            return
        self._latch()
        decide = self.now() >= self.next_decision
        if decide:
            self.next_decision += self.decision_dt
        msg = {"t": self.now() - self.t0, "pose": self.pose.tolist(), "vel": self.vel.tolist(),
               "arrived": self.at_goal().astype(int).tolist(), "decide": bool(decide)}
        self.srv.stdin.write(json.dumps(msg) + "\n")
        self.srv.stdin.flush()
        out = json.loads(self.srv.stdout.readline())
        self.action = np.array(out["action"], int)
        self.cmd = np.array(out["cmd"], float)
        if "mode" in out:
            self.mode = np.array(out["mode"], int)
        self.cmd_f = self.smooth * self.cmd_f + (1 - self.smooth) * self.cmd if self.smooth > 0 else self.cmd
        for i in range(self.n):
            a = self.action[i]
            at_goal = np.linalg.norm(self.pose[i][:2] - self.goals[i]) < self.goal_tol
            if a == YIELD or (a == PROCEED and self.done[i] and at_goal):
                self.gate[i] = "zero"
                self._publish(i, 0.0, 0.0)
            elif a == PROCEED and (self.driver == "trained" or (
                    self.done[i] and i not in self.not_ours
                    and np.linalg.norm(self.pose[i][:2] - self.goals[i]) < 0.8)):
                # back to its goal after making way: the last < 0.8 m with the local controller
                # (Nav2's MPPI stalled 0.4 m short of the goal, s5003_E park test)
                if self.gate[i] == "nav2" and self.handles[i] is not None and self.nav_active[i]:
                    self.handles[i].cancel_goal_async()
                    self.nav_active[i] = False
                    self.seq[i] += 1
                self.gate[i] = "cmd"
                self._publish(i, *self.cmd_f[i])
            elif a == PROCEED:
                self.gate[i] = "nav2"
                if not self.nav_active[i] and self.now() >= self.resend_at[i] and not at_goal:
                    self.send_goal(i)
            else:   # BACK_OFF / MAKE_WAY: the trained local controller drives
                self.gate[i] = "cmd"
                self._publish(i, *self.cmd_f[i])

    def _tick(self):   # 10 Hz: start, logging
        if self.t0 is None:
            if all(c.server_is_ready() for c in self.nav_clients) and self.now() > 0:
                self.t0 = self.now()
                self.wall0 = time.time()
                self.next_decision = self.t0
                for i in range(self.n):
                    self.send_goal(i)
            return
        L = self.log
        L["t"].append(self.now() - self.t0)
        L["pos"].append(self.pose[:, :2].copy())
        L["yaw"].append(self.pose[:, 2].copy())
        L["v"].append(self.vel[:, 0].copy())
        L["w"].append(self.vel[:, 1].copy())
        L["active"].append(~self.done)
        L["action"].append(self.action.copy())
        L.setdefault("cmd", []).append(self.cmd.copy())
        L.setdefault("mode", []).append(self.mode.copy())
        if self.shield is not None:
            L.setdefault("shield", []).append(self.shield.active.copy())
        L.setdefault("gate", []).append(np.array([{"nav2": 0, "zero": 1, "cmd": 2}[g] for g in self.gate]))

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
    ap.add_argument("--smooth", type=float, default=0.8,
                    help="low-pass factor per 50 ms tick on manoeuvre commands (0 = off; 0.8 ~ 0.22 s)")
    ap.add_argument("--driver", default="nav2", choices=["nav2", "trained"],
                    help="who drives PROCEED: Nav2 (MPPI) or the training env's local controller")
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
    node = PolicyRunner(task["starts"], task["goals"], timeout, cmd, driver=a.driver, smooth=a.smooth)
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
                        t_success=np.nan if node.t_success is None else node.t_success,
                        goal_events=np.asarray(node.goal_events).reshape(-1, 2),
                        stalls=node.stalls, missed=node.missed,
                        t0_abs=node.t0 if node.t0 is not None else np.nan,
                        rtf=(node.now() - node.t0) / max(time.time() - node.wall0, 1e-9)
                        if node.t0 is not None else np.nan,
                        meta=json.dumps({"world": a.world, "task": a.task, "n": n, "method": "learned",
                                         "run": a.run, "ckpt": a.ckpt, "driver": a.driver,
                                         "scenario": meta["scenario"], "width": meta["width"],
                                         "layout": meta.get("layout", "burger"), "timeout": timeout}))
    node.get_logger().info(f"done: reached {int(node.done.sum())}/{n}, nav retries {node.retries.tolist()}, "
                           f"stalls {node.stalls.tolist()}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
