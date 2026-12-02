"""N namespaced TurtleBot3 waffles, each with its own Nav2 stack, in a generated world.

ros2 launch fleet_scenarios multi_robot_launch.py world:=corridor_swap_w110 task:=n4_s0

Localization is ground truth: the diff-drive plugin reports world-frame odometry and a static
identity transform links map -> odom per robot (localization noise is not what we study).
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, GroupAction,
                            IncludeLaunchDescription, OpaqueFunction, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace


def robots(context):
    share = get_package_share_directory("fleet_scenarios")
    nav2 = get_package_share_directory("nav2_bringup")
    world = LaunchConfiguration("world").perform(context)
    task = LaunchConfiguration("task").perform(context)
    params = LaunchConfiguration("params_file").perform(context) or os.path.join(share, "params", "nav2_mppi.yaml")
    meta = yaml.safe_load(open(os.path.join(share, "tasks", world + ".yaml")))
    starts = meta["tasks"][task]["starts"]
    n_spawn = int(LaunchConfiguration("spawn").perform(context) or 0)
    if n_spawn:  # e.g. spawn:=1 for solo feasibility checks
        starts = starts[:n_spawn]
    map_yaml = os.path.join(share, "maps", world + ".yaml")
    model = os.path.join(share, "models", LaunchConfiguration("model").perform(context))
    urdf = open(os.path.join(nav2, "urdf", "turtlebot3_waffle.urdf")).read()
    remap = [("/tf", "tf"), ("/tf_static", "tf_static")]
    actions = []
    params_text = open(params).read()
    for i, (x, y, yaw) in enumerate(starts):
        ns = f"robot{i}"
        # Costmap observation sources resolve relative topics inside the costmap's own node
        # namespace (/robotN/local_costmap/scan), so the params use a <robot_namespace>
        # placeholder that is filled in per robot.
        fd, robot_params = tempfile.mkstemp(prefix=f"fleet_{ns}_", suffix=".yaml")
        with os.fdopen(fd, "w") as f:
            f.write(params_text.replace("<robot_namespace>", ns))
        group = GroupAction([
            PushRosNamespace(ns),
            Node(package="robot_state_publisher", executable="robot_state_publisher",
                 parameters=[{"use_sim_time": True, "robot_description": urdf}], remappings=remap),
            Node(package="tf2_ros", executable="static_transform_publisher",
                 arguments=["--frame-id", "map", "--child-frame-id", "odom"],
                 parameters=[{"use_sim_time": True}], remappings=remap),
            Node(package="nav2_map_server", executable="map_server", name="map_server",
                 parameters=[{"use_sim_time": True, "yaml_filename": map_yaml}], remappings=remap),
            Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
                 name="lifecycle_manager_map",
                 parameters=[{"use_sim_time": True, "autostart": True, "node_names": ["map_server"]}]),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(share, "launch", "navigation_nobond_launch.py")),
                launch_arguments={"namespace": ns, "use_sim_time": "True", "autostart": "True",
                                  "params_file": robot_params, "use_composition": "False"}.items()),
        ])
        dress = LaunchConfiguration("dress").perform(context)
        spawn = Node(package="gazebo_ros", executable="spawn_entity.py", output="screen",
                     arguments=["-entity", ns, "-file", os.path.join(dress, ns + ".model") if dress else model, "-robot_namespace", ns,
                                "-x", str(x), "-y", str(y), "-z", "0.01", "-Y", str(yaw),
                                "-timeout", "120"])
        # stagger start-up to keep the laptop responsive
        actions.append(TimerAction(period=2.0 + 4.0 * i, actions=[spawn, group]))
    return actions


def gzserver(context):
    share = get_package_share_directory("fleet_scenarios")
    dress = LaunchConfiguration("dress").perform(context)
    world = os.path.join(dress, "world.world") if dress else \
        os.path.join(share, "worlds", LaunchConfiguration("world").perform(context) + ".world")
    return [ExecuteProcess(cmd=["gzserver", "-s", "libgazebo_ros_init.so", "-s", "libgazebo_ros_factory.so", world],
                           output="screen", additional_env={
                               "GAZEBO_MODEL_DATABASE_URI": "",
                               # TurtleBot3 meshes (visual only; collisions are primitives)
                               "GAZEBO_MODEL_PATH": os.path.join(get_package_share_directory("turtlebot3_gazebo"), "models")
                               + ":/usr/share/gazebo-11/models:" + os.environ.get("GAZEBO_MODEL_PATH", "")})]


def generate_launch_description():
    share = get_package_share_directory("fleet_scenarios")
    world = LaunchConfiguration("world")
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value="corridor_swap_w110"),
        DeclareLaunchArgument("task", default_value="n2_s0"),
        DeclareLaunchArgument("params_file", default_value=""),
        DeclareLaunchArgument("spawn", default_value="0", description="spawn only the first k robots (0 = all)"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("model", default_value="waffle_gt.model",
                              description="waffle_gt_gated.model: base listens to cmd_vel_gated (policy bridge)"),
        DeclareLaunchArgument("dress", default_value="",
                              description="dir from scripts/dress_world.py: demo-video look, same physics"),
        OpaqueFunction(function=gzserver),
        ExecuteProcess(cmd=["gzclient"], output="screen", condition=IfCondition(LaunchConfiguration("gui"))),
        OpaqueFunction(function=robots),
    ])
