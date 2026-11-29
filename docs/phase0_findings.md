# Phase 0 findings (ROS 2 Humble, Nav2 1.1.20), 2026-11-29

* Install: packages.ros.org served a `*.osuosl.org` TLS cert. Workaround: `http://` in
  `/etc/apt/sources.list.d/ros2.sources` (apt still verifies the GPG signatures).
* Headless smoke test: `tb3_simulation_launch.py headless:=True use_rviz:=False
  params_file:=ros2_ws/src/fleet_scenarios/params/nav2_mppi.yaml` (waffle, MPPI, AMCL initial
  pose set) navigates to a goal and returns SUCCEEDED.
* Gazebo start-up: set `GAZEBO_MODEL_DATABASE_URI=""`. Otherwise gzserver tries the online model DB
  and `spawn_entity` times out after 30 s.
* **Runtime MPPI params (verified)**: `ros2 param set /controller_server FollowPath.<x>` is accepted
  for all critic weights (PathAlign, PathFollow, Goal, PreferForward, Obstacles repulsion/critical
  weight, collision_margin_distance), `temperature` and `vx_max`. Behavioural check: setting
  `vx_max` 0.26 → 0.08 at runtime capped the commanded speed at 0.083 m/s (1144 samples).
* `controller_server` subscribes to `/speed_limit` (`nav2_msgs/msg/SpeedLimit`).
* ⇒ The planned continuous action space (speed limit + MPPI critic weights + collision margin) is
  actuatable at runtime in Humble without restarting nodes.
* Note: Nav2 bringup uses TB3 **waffle** (r ≈ 0.22 m, 0.26 m/s), while sim2d currently uses burger
  (r = 0.105 m, 0.22 m/s). Align before calibrating the surrogate in Phase 2.
