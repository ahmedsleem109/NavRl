"""Solo feasibility check: can each robot of each task reach its goal alone with stock Nav2?

Launch the world with a single robot (multi_robot_launch.py spawn:=1), then:
ros2 run fleet_scenarios solo_check --world intersection_w110 --tasks n3 n4 --out solo.yaml

For every task and every robot i, robot0 is teleported to start i, its costmaps are cleared and
it navigates to goal i. Aborted goals are re-sent until the timeout (as in run_scenario).
Controller stalls ("Failed to make progress", read from /rosout) are counted per run: the Nav2 BT
recovers from them without aborting the goal, so they never show up as retries.
Results (success, time, retries, stalls) are written as YAML; the solo time is also the ideal (interaction-free)
time-to-goal for that robot, useful for normalized metrics.
"""
import argparse
import math
import os
import time

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import SetEntityState
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Log
from rclpy.action import ActionClient
from rclpy.node import Node


class Solo(Node):
    def __init__(self):
        super().__init__("solo_check", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.nav = ActionClient(self, NavigateToPose, "/robot0/navigate_to_pose")
        self.teleport = self.create_client(SetEntityState, "/gazebo/set_entity_state")
        self.clear = [self.create_client(ClearEntireCostmap, f"/robot0/{c}/clear_entirely_{c}")
                      for c in ("local_costmap", "global_costmap")]
        self.pose = None
        self.create_subscription(Odometry, "/robot0/odom", self._odom, 10)
        self.stalls = 0
        self.create_subscription(Log, "/rosout", self._log, 100)

    def _log(self, m):
        if m.name.endswith("controller_server") and "Failed to make progress" in m.msg:
            self.stalls += 1

    def _odom(self, m):
        p = m.pose.pose.position
        self.pose = np.array([p.x, p.y])

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def wait(self, fut, timeout=10.0):
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        return fut.result()

    def sleep(self, sim_seconds):
        t0 = self.now()
        while self.now() - t0 < sim_seconds:
            rclpy.spin_once(self, timeout_sec=0.05)

    def place(self, x, y, yaw):
        req = SetEntityState.Request()
        req.state = EntityState(name="robot0", reference_frame="world")
        req.state.pose.position.x, req.state.pose.position.y, req.state.pose.position.z = x, y, 0.01
        req.state.pose.orientation.z, req.state.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.wait(self.teleport.call_async(req))
        self.sleep(1.0)
        for c in self.clear:
            self.wait(c.call_async(ClearEntireCostmap.Request()))
        self.sleep(1.0)

    def goal_msg(self, start, goal):
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = float(goal[0]), float(goal[1])
        yaw = float(goal[2]) if len(goal) > 2 else math.atan2(goal[1] - start[1], goal[0] - start[0])
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return g

    def run_one(self, start, goal, timeout, tol=0.25):
        self.place(*start)
        self.stalls = 0
        t0 = self.now()
        retries = 0
        while self.now() - t0 < timeout:
            h = self.wait(self.nav.send_goal_async(self.goal_msg(start, goal)))
            if h is None or not h.accepted:
                self.sleep(2.0); retries += 1; continue
            res = h.get_result_async()
            while not res.done() and self.now() - t0 < timeout:
                rclpy.spin_once(self, timeout_sec=0.05)
            if res.done():
                ok = res.result().status == GoalStatus.STATUS_SUCCEEDED
                if ok or (self.pose is not None and np.linalg.norm(self.pose - goal[:2]) < tol):
                    return True, self.now() - t0, retries
                retries += 1
                self.sleep(2.0)
            else:
                self.wait(h.cancel_goal_async(), 5.0)
        return False, timeout, retries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--tasks", nargs="+", default=["n3", "n4"], help="task-name prefixes")
    ap.add_argument("--out", required=True)
    a, ros_args = ap.parse_known_args()
    share = get_package_share_directory("fleet_scenarios")
    meta = yaml.safe_load(open(os.path.join(share, "tasks", a.world + ".yaml")))
    rclpy.init(args=ros_args)
    node = Solo()
    node.nav.wait_for_server()
    node.teleport.wait_for_service()
    for c in node.clear:
        c.wait_for_service()
    results = {}
    if os.path.exists(a.out):  # resume
        results = yaml.safe_load(open(a.out)) or {}
    for name, task in meta["tasks"].items():
        if not any(name == p or name.startswith(p + "_") for p in a.tasks) or name in results:
            continue
        rows = []
        for i, (start, goal) in enumerate(zip(task["starts"], task["goals"])):
            goal = np.asarray(goal, float)
            timeout = 30.0 + 4.0 * float(np.linalg.norm(goal[:2] - start[:2])) / 0.26
            t_wall = time.time()
            ok, t, retries = node.run_one(start, goal, timeout)
            rows.append({"robot": i, "ok": bool(ok), "time": round(float(t), 1), "retries": retries,
                         "stalls": node.stalls})
            node.get_logger().info(f"{a.world} {name} robot{i}: {'OK' if ok else 'FAIL'} "
                                   f"t={t:.1f}s retries={retries} stalls={node.stalls} "
                                   f"(wall {time.time() - t_wall:.0f}s)")
        results[name] = {"ok": all(r["ok"] for r in rows), "robots": rows}
        with open(a.out, "w") as f:  # save after every task, so a crash loses little
            yaml.safe_dump(results, f, sort_keys=False)
    n_ok = sum(r["ok"] for r in results.values())
    node.get_logger().info(f"done: {n_ok}/{len(results)} tasks feasible solo")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
