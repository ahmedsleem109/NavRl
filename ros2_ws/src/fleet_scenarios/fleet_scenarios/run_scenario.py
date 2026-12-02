"""Send each robot its goal, log trajectories, save an episode file for navrl.metrics.

ros2 run fleet_scenarios run_scenario --world corridor_swap_w110 --task n2_s0 --out /path/ep.npz

Aborted goals are re-sent (an operator would retry; the 2D env retries forever too) until
the episode timeout (90 + 30 * N s of sim time, as in sim2d).

Health/audit data saved with the episode: per-robot controller stalls ("Failed to make
progress", recovered by the BT without an abort) and missed control cycles from /rosout, and
the real-time factor (sim time / wall time).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Log
from rclpy.action import ActionClient
from rclpy.node import Node


class Runner(Node):
    def __init__(self, starts, goals, timeout, goal_tol=0.25):
        super().__init__("scenario_runner", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.n = len(starts)
        goals = np.asarray(goals, float)
        self.goals = goals[:, :2]
        # goal yaw = approach direction from the task file; old 2-value goals fall back to start->goal
        self.goal_yaw = goals[:, 2] if goals.shape[1] > 2 else None
        self.timeout = timeout
        self.goal_tol = goal_tol
        # success = every robot parked on its goal at the same time, held for `hold` s (a robot
        # that reached its goal and then moved aside for another does not count until it is back)
        self.park_tol, self.hold, self.parked_t, self.t_success = goal_tol + 0.05, 2.0, None, None
        self.pose = np.array(starts, float)
        self.vel = np.zeros((self.n, 2))
        self.done = np.zeros(self.n, bool)
        self.retries = np.zeros(self.n, int)
        self.goal_events = []
        self.log = {k: [] for k in ("t", "pos", "yaw", "v", "w", "active")}
        self.nav_clients = [ActionClient(self, NavigateToPose, f"/robot{i}/navigate_to_pose") for i in range(self.n)]
        for i in range(self.n):
            self.create_subscription(Odometry, f"/robot{i}/odom", lambda m, i=i: self._odom(i, m), 10)
        self.stalls = np.zeros(self.n, int)
        self.missed = np.zeros(self.n, int)
        self.create_subscription(Log, "/rosout", self._log, 100)
        self.t0 = None
        self.wall0 = None
        self.handles = [None] * self.n
        self.create_timer(0.1, self._tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom(self, i, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.pose[i] = (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2)))
        self.vel[i] = (m.twist.twist.linear.x, m.twist.twist.angular.z)

    def _log(self, m):
        # names look like "robot3.controller_server"
        if self.t0 is None or not m.name.endswith("controller_server") or not m.name.startswith("robot"):
            return
        try:
            i = int(m.name.split(".")[0][5:])
        except ValueError:
            return
        if i >= self.n:
            return
        if "Failed to make progress" in m.msg:
            self.stalls[i] += 1
        elif "Control loop missed" in m.msg:
            self.missed[i] += 1

    def send(self, i):
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = map(float, self.goals[i])
        yaw = self.goal_yaw[i] if self.goal_yaw is not None else \
            math.atan2(self.goals[i][1] - self.pose[i][1], self.goals[i][0] - self.pose[i][0])
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        fut = self.nav_clients[i].send_goal_async(g)
        fut.add_done_callback(lambda f, i=i: self._accepted(i, f))

    def _accepted(self, i, fut):
        h = fut.result()
        if not h.accepted:
            self.handles[i] = "rejected"
            return
        self.handles[i] = h
        h.get_result_async().add_done_callback(lambda f, i=i: self._result(i, f))

    def _result(self, i, fut):
        status = fut.result().status
        if status == GoalStatus.STATUS_SUCCEEDED or \
                np.linalg.norm(self.pose[i][:2] - self.goals[i]) < self.goal_tol:
            if not self.done[i]:
                self.done[i] = True
                self.goal_events.append((self.now() - self.t0, i))
        elif not self.finished():
            self.retries[i] += 1
            self.handles[i] = ("retry_at", self.now() + 2.0)  # re-send after 2 s

    def at_goal(self):
        return np.linalg.norm(self.pose[:, :2] - self.goals, axis=1) < self.park_tol

    def finished(self):
        if self.t0 is None:
            return False
        if self.t_success is not None:
            return True
        if self.at_goal().all():
            if self.parked_t is None:
                self.parked_t = self.now()
            if self.now() - self.parked_t >= self.hold:
                self.t_success = self.parked_t - self.t0
                return True
        else:
            self.parked_t = None
        return self.now() - self.t0 > self.timeout

    def _tick(self):
        if self.t0 is None:
            if all(c.server_is_ready() for c in self.nav_clients) and self.now() > 0:
                self.t0 = self.now()
                self.wall0 = time.time()
                for i in range(self.n):
                    self.send(i)
            return
        for i in range(self.n):
            h = self.handles[i]
            if not self.at_goal()[i] and isinstance(h, tuple) and self.now() >= h[1]:
                self.handles[i] = "pending"
                self.send(i)
        L = self.log
        L["t"].append(self.now() - self.t0)
        L["pos"].append(self.pose[:, :2].copy())
        L["yaw"].append(self.pose[:, 2].copy())
        L["v"].append(self.vel[:, 0].copy())
        L["w"].append(self.vel[:, 1].copy())
        L["active"].append(~self.done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=0.0)
    a, ros_args = ap.parse_known_args()
    share = get_package_share_directory("fleet_scenarios")
    meta = yaml.safe_load(open(os.path.join(share, "tasks", a.world + ".yaml")))
    task = meta["tasks"][a.task]
    n = len(task["starts"])
    timeout = a.timeout or 90.0 + 30.0 * n
    rclpy.init(args=ros_args)
    node = Runner(task["starts"], task["goals"], timeout)
    while rclpy.ok() and not node.finished():
        rclpy.spin_once(node, timeout_sec=0.1)
    for h in node.handles:
        if h is not None and not isinstance(h, (str, tuple)):
            h.cancel_goal_async()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **{k: np.asarray(v) for k, v in node.log.items()},
                        goals=node.goals, retries=node.retries,
                        t_success=np.nan if node.t_success is None else node.t_success,
                        goal_events=np.asarray(node.goal_events).reshape(-1, 2),
                        stalls=node.stalls, missed=node.missed,
                        t0_abs=node.t0 if node.t0 is not None else np.nan,
                        rtf=(node.now() - node.t0) / max(time.time() - node.wall0, 1e-9)
                        if node.t0 is not None else np.nan,
                        meta=json.dumps({"world": a.world, "task": a.task, "n": n,
                                         "scenario": meta["scenario"], "width": meta["width"],
                                         "layout": meta.get("layout", "burger"),
                                         "timeout": timeout}))
    node.get_logger().info(f"done: reached {int(node.done.sum())}/{n}, retries {node.retries.tolist()}, "
                           f"stalls {node.stalls.tolist()}, missed {node.missed.tolist()}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
