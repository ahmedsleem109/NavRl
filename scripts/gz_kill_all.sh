#!/usr/bin/env bash
# Stop every Gazebo / Nav2 process from earlier episodes (a stray sim on the same machine
# corrupts timing and, on the same ROS domain, the data).
pkill -INT -f "ros2 launch fleet_scenarios" 2>/dev/null; sleep 3
pkill -KILL -f "gzserver|gzclient|navrl.marl.policy_server|lib/rmf_traffic_ros2/rmf_traffic_schedule|lib/fleet_scenarios/rmf_nav2_adapter|lib/fleet_scenarios/rmf_episode|ros2 launch fleet_scenarios|/opt/ros/humble/lib/(nav2_|robot_state_publisher|tf2_ros/static_transform_publisher)|spawn_entity.py" 2>/dev/null
sleep 1
left=$(pgrep -f "gzserver|/opt/ros/humble/lib/nav2_" | wc -l)
[ "$left" -eq 0 ] || { echo "gz_kill_all: $left processes still running"; exit 1; }
