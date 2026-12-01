"""Open-RMF fleet adapter for the Gazebo/Nav2 robots (Open-RMF Humble, "full control" API).

ros2 run fleet_scenarios rmf_nav2_adapter --nav-graph g.yaml --robots 0 1 2 5 \
    [--state-loss 0.3] [--seed 0] --ros-args -p use_sim_time:=true

Built on open-rmf/fleet_adapter_template (humble branch, Apache-2.0). Open-RMF plans each
integrated robot's route on the nav graph (scripts/make_nav_graph.py), negotiates conflicts in
its central traffic schedule, and hands the adapter a path of timed waypoints. The adapter drives
each waypoint through that robot's own Nav2 (NavigateToPose), waits where the schedule says to
wait, and reports the robot's position back to Open-RMF.

Comparison switches:
  --robots       which robots are integrated into Open-RMF. Robots left out are another vendor's:
                 plain Nav2, invisible to Open-RMF's schedule (rmf_episode drives them).
  --state-loss   probability that a robot state update to Open-RMF is lost (each update, i.i.d.).
                 Open-RMF then plans with a stale position, as with a flaky fleet-manager link.

STATUS: written against the Humble template before the packages were installed on this machine;
the API calls follow that template. Check with `python3 -c "import rmf_adapter"` after install.
"""
import argparse
import math
import random
import sys
import threading
import time
from datetime import timedelta

import numpy as np
import rclpy
import rclpy.node
from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter

import rmf_adapter as adpt
import rmf_adapter.battery as battery
import rmf_adapter.geometry as geometry
import rmf_adapter.graph as graph
import rmf_adapter.plan as plan
import rmf_adapter.vehicletraits as traits

FLEET = "navrl"
MAP = "L1"
REACHED = 0.3          # m: a waypoint counts as reached (Nav2 goal tolerance is 0.25)
FINAL = 0.2            # m: ... the last one (the robot's goal; the episode needs 0.25)
SPEED = 0.26           # m/s: the Waffle's top speed, for arrival estimates (was 0.2: every
                       # estimate ran late and Open-RMF kept replanning)


class Nav2Robot:
    """The robot side: pose from odometry, motion through the robot's own Nav2."""

    def __init__(self, node, i):
        self.node, self.i = node, i
        self.pose = None
        self.client = ActionClient(node, NavigateToPose, f"/robot{i}/navigate_to_pose")
        self.goal_handle = None
        self.status = None
        node.create_subscription(Odometry, f"/robot{i}/odom", self._odom, 10)

    def _odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.pose = [p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))]

    def navigate(self, x, y, yaw):
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = float(x), float(y)
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.status = "pending"
        fut = self.client.send_goal_async(g)
        fut.add_done_callback(self._accepted)

    def _accepted(self, fut):
        h = fut.result()
        if not h.accepted:
            self.status = "rejected"
            return
        self.goal_handle = h
        self.status = "active"
        h.get_result_async().add_done_callback(
            lambda f: setattr(self, "status", "succeeded" if f.result().status == GoalStatus.STATUS_SUCCEEDED
                              else "failed"))

    def stop(self):
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
            self.goal_handle = None
        self.status = None


class CommandHandle(adpt.RobotCommandHandle):
    """Follows Open-RMF paths with Nav2 (adapted from the template's RobotCommandHandle)."""

    def __init__(self, name, node, nav_graph, robot, adapter, start, state_loss, rng, direct=False):
        adpt.RobotCommandHandle.__init__(self)
        self.direct = direct
        self.name, self.node, self.graph, self.robot, self.adapter = name, node, nav_graph, robot, adapter
        self.state_loss, self.rng = state_loss, rng
        self.update_handle = None
        self.lock = threading.Lock()
        self.quit = threading.Event()
        self.thread = None
        self.on_waypoint = start.waypoint if start.lane is None else None
        self.on_lane = start.lane
        self.last_waypoint = start.waypoint
        self.target = None
        self.lost_updates = 0
        self.sent_updates = 0
        node.create_timer(0.5, self.update)

    # ------------------------------------------------------------ Open-RMF -> robot
    def stop(self):
        if self.direct:      # traffic stops are navRl's job in this mode
            return
        self.quit.set()
        if self.thread is not None and self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join()
        self.thread = None
        self.robot.stop()

    def follow_new_path(self, waypoints, next_arrival_estimator, path_finished_callback):
        if self.direct:
            return self._follow_direct(waypoints, next_arrival_estimator, path_finished_callback)
        self.stop()
        self.quit.clear()
        path = list(enumerate(waypoints))

        def run():
            for k, wp in path:
                if self.quit.is_set():
                    return
                self.target = wp
                x, y, yaw = wp.position
                with self.lock:
                    # report the lane being travelled (as the template does), not "off grid":
                    # off-grid reports made every update a new start and Open-RMF kept replanning
                    lane = None
                    if wp.graph_index is not None and self.last_waypoint is not None \
                            and wp.graph_index != self.last_waypoint:
                        lane = self.graph.lane_from(self.last_waypoint, wp.graph_index)
                    if lane is not None:
                        self.on_lane, self.on_waypoint = lane.index, None
                self.robot.navigate(x, y, yaw)
                resent = time.time()
                while not self.quit.is_set():
                    time.sleep(0.1)
                    p = self.robot.pose
                    if p is None:
                        continue
                    last = k == len(path) - 1
                    if last:
                        # the final waypoint is the robot's goal: done only within FINAL (the
                        # episode counts a robot as arrived within 0.25 m, like navRl's Nav2
                        # goal); Nav2 "succeeded" at 0.25 m is re-sent until then
                        if math.hypot(x - p[0], y - p[1]) < FINAL:
                            break
                        if self.robot.status == "succeeded" and time.time() - resent > 2.0:
                            self.robot.navigate(x, y, yaw)
                            resent = time.time()
                    elif self._at(x, y) or self.robot.status == "succeeded":
                        break
                    if self.robot.status in ("failed", "rejected"):
                        self.robot.navigate(x, y, yaw)        # retry, as an operator would
                    d = math.hypot(x - p[0], y - p[1])
                    next_arrival_estimator(k, timedelta(seconds=d / SPEED))
                with self.lock:
                    if wp.graph_index is not None:
                        self.on_waypoint = wp.graph_index
                        self.last_waypoint = wp.graph_index
                        self.on_lane = None
                # hold at this waypoint until its scheduled departure time
                while not self.quit.is_set() and wp.time > self.adapter.now():
                    next_arrival_estimator(k, timedelta(seconds=0.0))
                    time.sleep(0.1)
            if not self.quit.is_set():
                path_finished_callback()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    # ------------------------------------------------------------ Open-RMF + navRl
    def _follow_direct(self, waypoints, next_arrival_estimator, path_finished_callback):
        """Open-RMF + navRl: Open-RMF decides where each robot goes (tasks); navRl decides local
        right-of-way. The robot drives through its own Nav2 straight to the path's destination,
        without Open-RMF's schedule holds; navRl's velocity gate does the yielding. (Following
        Open-RMF's timed waypoints *and* navRl's manoeuvres deadlocked: navRl moved robots off
        Open-RMF's lanes while Open-RMF kept holding them for a schedule that no longer applied.)
        A replan to the same destination does not restart Nav2 (goal churn)."""
        k, wp = len(waypoints) - 1, waypoints[-1]
        x, y, yaw = wp.position
        self.cb = (next_arrival_estimator, path_finished_callback, k)
        same = self.target is not None and math.hypot(x - self.target.position[0], y - self.target.position[1]) < 0.05
        self.target = wp
        with self.lock:
            self.on_waypoint, self.on_lane = None, None
        if same and self.thread is not None and self.thread.is_alive():
            return
        self.quit.set()
        if self.thread is not None and self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join()
        self.quit.clear()

        def run():
            self.robot.navigate(x, y, yaw)
            while not self.quit.is_set():
                time.sleep(0.1)
                p = self.robot.pose
                if p is None:
                    continue
                est, done_cb, kk = self.cb
                if self._at(x, y) or self.robot.status == "succeeded":
                    with self.lock:
                        if wp.graph_index is not None:
                            self.on_waypoint = self.last_waypoint = wp.graph_index
                    done_cb()
                    return
                if self.robot.status in ("failed", "rejected"):
                    self.robot.navigate(x, y, yaw)
                est(kk, timedelta(seconds=math.hypot(x - p[0], y - p[1]) / SPEED))

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def dock(self, dock_name, docking_finished_callback):
        docking_finished_callback()

    def _at(self, x, y):
        p = self.robot.pose
        return p is not None and math.hypot(x - p[0], y - p[1]) < REACHED

    # ------------------------------------------------------------ robot -> Open-RMF
    def update(self):
        if self.update_handle is None or self.robot.pose is None:
            return
        self.sent_updates += 1
        if self.rng.random() < self.state_loss:     # this state message is lost
            self.lost_updates += 1
            return
        pos = list(self.robot.pose)
        self.update_handle.update_battery_soc(1.0)
        with self.lock:
            if self.on_waypoint is not None and self._at(*self.graph.get_waypoint(self.on_waypoint).location):
                self.update_handle.update_current_waypoint(self.on_waypoint, pos[2])
            elif self.on_lane is not None:
                lane = self.graph.get_lane(self.on_lane)
                rev = self.graph.lane_from(lane.exit.waypoint_index, lane.entry.waypoint_index)
                lanes = [self.on_lane] + ([rev.index] if rev is not None else [])
                self.update_handle.update_current_lanes(pos, lanes)
            elif self.target is not None and self.target.graph_index is not None:
                self.update_handle.update_off_grid_position(pos, self.target.graph_index)
            else:
                self.update_handle.update_lost_position(MAP, pos)


def make_traits():
    # TurtleBot3 Waffle, as in Gazebo and nav2_mppi*.yaml
    profile = traits.Profile(geometry.make_final_convex_circle(0.22),
                             geometry.make_final_convex_circle(0.25))   # vicinity: just above the footprint
    t = traits.VehicleTraits(linear=traits.Limits(0.26, 1.0), angular=traits.Limits(1.0, 2.0),
                             profile=profile)
    t.differential.reversible = False
    return t, profile


def accept_go_to_place(fleet):
    """Accept the task types rmf_episode sends (patrol = go to place(s)); the API name differs
    between rmf_fleet_adapter versions, so try what exists."""
    def consider(description):
        # rmf_fleet_adapter_python 2.1.8 (Humble): the callback returns a Confirmation
        confirm = adpt.fleet_update_handle.Confirmation()
        confirm.accept()
        return confirm

    for name in ("consider_patrol_requests",):
        fn = getattr(fleet, name, None)
        if fn is not None:
            fn(consider)
            return name
    fn = getattr(fleet, "accept_task_requests", None)
    if fn is not None:                                   # legacy task API
        fn(lambda msg: True)
        return "accept_task_requests"
    raise RuntimeError("this rmf_fleet_adapter has no known way to accept tasks")


def main(argv=sys.argv):
    rclpy.init(args=argv)
    adpt.init_rclcpp()
    ap = argparse.ArgumentParser()
    ap.add_argument("--nav-graph", required=True)
    ap.add_argument("--robots", type=int, nargs="+", required=True, help="integrated robot indices")
    ap.add_argument("--state-loss", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-responsive-wait", action="store_true",
                    help="Open-RMF + navRl: navRl alone moves idle robots out of the way (two "
                         "make-way mechanisms pushed the same robots in different directions)")
    ap.add_argument("--direct", action="store_true",
                    help="Open-RMF + navRl: Open-RMF assigns destinations, navRl owns local traffic "
                         "(no schedule holds; responsive wait off)")
    a = ap.parse_args(rclpy.utilities.remove_ros_args(argv)[1:])
    if a.direct:
        a.no_responsive_wait = True

    node = rclpy.node.Node(f"{FLEET}_command_handle")
    node.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    vt, profile = make_traits()
    nav_graph = graph.parse_graph(a.nav_graph, vt)

    adapter = adpt.Adapter.make(f"{FLEET}_fleet_adapter")
    assert adapter, "Unable to start the fleet adapter: is rmf_traffic_schedule running?"
    adapter.node.use_sim_time()
    adapter.start()
    time.sleep(1.0)
    fleet = adapter.add_fleet(FLEET, vt, nav_graph, None)
    bsys = battery.BatterySystem.make(24.0, 40.0, 8.8)
    mech = battery.MechanicalSystem.make(20.0, 10.0, 0.22)
    motion = battery.SimpleMotionPowerSink(bsys, mech)
    ambient = battery.SimpleDevicePowerSink(bsys, battery.PowerSystem.make(5.0))
    tool = battery.SimpleDevicePowerSink(bsys, battery.PowerSystem.make(0.0))
    assert fleet.set_task_planner_params(bsys, motion, ambient, tool, 0.1, 1.0, False, "nothing")
    how = accept_go_to_place(fleet)
    node.get_logger().info(f"accepting tasks via {how}")

    rng = random.Random(a.seed)
    robots = {i: Nav2Robot(node, i) for i in a.robots}
    handles = {}

    def add_robots():
        pending = set(a.robots)
        while pending and rclpy.ok():
            time.sleep(0.2)
            for i in list(pending):
                pose = robots[i].pose
                if pose is None:
                    continue
                starts = plan.compute_plan_starts(nav_graph, MAP, pose, adapter.now())
                if not starts:
                    node.get_logger().error(f"robot{i}: no plan start near {pose}")
                    continue
                h = CommandHandle(f"robot{i}", node, nav_graph, robots[i], adapter, starts[0],
                                  a.state_loss, random.Random(rng.random()), direct=a.direct)
                handles[i] = h
                def on_handle(uh, h=h):
                    # Open-RMF's own "make way": idle robots (e.g. parked at their goal) get out of
                    # the way of others' plans. Off by default; on, to give Open-RMF its best setup.
                    uh.enable_responsive_wait(not a.no_responsive_wait)
                    h.update_handle = uh
                fleet.add_robot(h, f"robot{i}", profile, [starts[0]], on_handle)
                node.get_logger().info(f"added robot{i} to Open-RMF fleet {FLEET}")
                pending.discard(i)

    threading.Thread(target=add_robots, daemon=True).start()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    finally:
        for i, h in handles.items():
            node.get_logger().info(f"robot{i}: state updates lost {h.lost_updates}/{h.sent_updates}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main(sys.argv)
