"""One Gazebo episode with Open-RMF coordinating the integrated robots, optionally with navRl on top.

ros2 run fleet_scenarios rmf_episode --world warehouse_w120_wf --task n8_s6000 --out ep.npz \
    --foreign 3 6 [--navrl policies/mixed_v1]

Robots:
  integrated  in Open-RMF's fleet (rmf_nav2_adapter): each gets an Open-RMF task to go to its goal
              waypoint ("goal_<i>" in the nav graph); Open-RMF plans and negotiates its route.
  foreign     --foreign: another vendor's robots. They are not in Open-RMF and run plain Nav2 straight
              to their goal. Open-RMF cannot see them; navRl robots sense them (as non-cooperative
              robots, the way they were trained).
Modes:
  default     Open-RMF alone.
  --navrl RUN Open-RMF + navRl: Open-RMF still plans and drives through Nav2, and the navRl
              velocity gate (run_policy.PolicyRunner) decides go / yield / back off / make way for
              every integrated robot (requires the gated robot model, see gz_rmf_episode.sh).
Saves the same episode file as run_scenario / run_policy (gz_analyze, a2_report, r9_report work).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rmf_task_msgs.msg import ApiRequest

from fleet_scenarios.run_policy import REPO, PolicyRunner
from fleet_scenarios.run_scenario import Runner

FLEET = "navrl"


class RmfDispatch:
    """Mixin: Open-RMF tasks for integrated robots, Nav2 goals for foreign ones, goal latching."""

    def _rmf_init(self, foreign):
        self.foreign = set(foreign)
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.api_pub = self.create_publisher(ApiRequest, "/task_api_requests", qos)
        self.dispatched = np.zeros(self.n, bool)

    def dispatch(self, i):
        req = {"type": "robot_task_request", "robot": f"robot{i}", "fleet": FLEET,
               "request": {"category": "patrol", "unix_millis_earliest_start_time": 0,
                           "description": {"places": [f"goal_{i}"], "rounds": 1}}}
        m = ApiRequest()
        m.json_msg = json.dumps(req)
        m.request_id = f"navrl_{self.get_name()}_{i}_{int(time.time() * 1000)}"
        self.api_pub.publish(m)
        self.dispatched[i] = True
        self.get_logger().info(f"Open-RMF task: robot{i} -> goal_{i}")

    def latch(self):
        for i in range(self.n):
            if not self.done[i] and np.linalg.norm(self.pose[i][:2] - self.goals[i]) < self.goal_tol:
                self.done[i] = True
                self.goal_events.append((self.now() - self.t0, i))


class RmfRunner(RmfDispatch, Runner):
    """Open-RMF alone."""

    def __init__(self, starts, goals, timeout, foreign):
        Runner.__init__(self, starts, goals, timeout)
        self._rmf_init(foreign)

    def send(self, i):
        if i in self.foreign:
            Runner.send(self, i)            # plain Nav2, re-sent on abort by Runner
        elif not self.dispatched[i]:
            self.dispatch(i)

    def _tick(self):
        if self.t0 is not None:
            self.latch()
        Runner._tick(self)


class RmfPolicyRunner(RmfDispatch, PolicyRunner):
    """Open-RMF + navRl: Open-RMF drives through Nav2; navRl gates the integrated robots."""

    def __init__(self, starts, goals, timeout, server_cmd, foreign, use_rmf=True, **kw):
        PolicyRunner.__init__(self, starts, goals, timeout, server_cmd, **kw)
        self._rmf_init(foreign)
        self.use_rmf = use_rmf
        self.not_ours = set(self.foreign)
        if self.shield is not None:
            self.shield.filtered[list(self.foreign)] = False   # another vendor's robot: never ours to change

    def send_goal(self, i):
        if i in self.foreign or not self.use_rmf:   # navRl alone: each robot's own Nav2 goal
            PolicyRunner.send_goal(self, i)
        elif not self.dispatched[i]:
            self.dispatch(i)
            self.nav_active[i] = True       # Open-RMF owns this robot's Nav2 goals

    def _ctrl(self):
        if self.t0 is None:
            return
        PolicyRunner._ctrl(self)
        for i in self.foreign:              # never gate another vendor's robot
            self.gate[i] = "nav2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--foreign", type=int, nargs="*", default=[])
    ap.add_argument("--navrl", help="training run / policy dir: Open-RMF + navRl")
    ap.add_argument("--ckpt", default="agent_best.pt")
    ap.add_argument("--state-loss", type=float, default=0.0,
                    help="Open-RMF: set on the adapter (recorded here); navRl alone: neighbour message loss")
    ap.add_argument("--no-rmf", action="store_true", help="with --navrl: navRl alone, no Open-RMF")
    ap.add_argument("--no-shield", action="store_true", help="navRl: no CBF safety filter in the velocity gate")
    ap.add_argument("--no-liveness", action="store_true",
                    help="navRl: no liveness layer (convoy retreat + deadlock planner) in the policy server")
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
    rclpy.init(args=ros_args)
    if a.navrl:
        cmd = [a.python, "-m", "navrl.marl.policy_server", "--run", os.path.abspath(a.navrl),
               "--ckpt", a.ckpt, "--task-file", task_file, "--task", a.task, "--seed", str(a.seed)]
        if a.foreign:
            cmd += ["--uncoop"] + [str(i) for i in a.foreign]
        if a.no_rmf:
            cmd += ["--msg-loss", str(a.state_loss)]
        if not a.no_liveness:
            cmd += ["--liveness"]
        node = RmfPolicyRunner(task["starts"], task["goals"], timeout, cmd, a.foreign, use_rmf=not a.no_rmf,
                               shield=not a.no_shield)
        method = "navrl" if a.no_rmf else "rmf_navrl"
    else:
        node = RmfRunner(task["starts"], task["goals"], timeout, a.foreign)
        method = "rmf"
    try:
        while rclpy.ok() and not node.finished():
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        if hasattr(node, "close"):
            node.close()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **{k: np.asarray(v) for k, v in node.log.items()},
                        goals=node.goals, retries=node.retries,
                        t_success=np.nan if node.t_success is None else node.t_success,
                        goal_events=np.asarray(node.goal_events).reshape(-1, 2),
                        stalls=node.stalls, missed=node.missed,
                        t0_abs=node.t0 if node.t0 is not None else np.nan,
                        rtf=(node.now() - node.t0) / max(time.time() - node.wall0, 1e-9)
                        if node.t0 is not None else np.nan,
                        meta=json.dumps({"world": a.world, "task": a.task, "n": n, "method": method,
                                         "foreign": a.foreign, "state_loss": a.state_loss,
                                         "navrl": a.navrl, "shield": bool(a.navrl) and not a.no_shield,
                                         "liveness": bool(a.navrl) and not a.no_liveness, "scenario": meta["scenario"],
                                         "width": meta["width"], "layout": meta.get("layout", "burger"),
                                         "timeout": timeout}))
    node.get_logger().info(f"done: reached {int(node.done.sum())}/{n} ({method}, foreign {a.foreign})")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
