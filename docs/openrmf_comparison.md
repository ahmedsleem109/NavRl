# Open-RMF vs Open-RMF + navRl: method

**Status:** the code is written; it has not run yet. It needs the Open-RMF packages:

```
sudo apt install -y ros-humble-rmf-fleet-adapter ros-humble-rmf-fleet-adapter-python \
  ros-humble-rmf-traffic-ros2 ros-humble-rmf-task-ros2 ros-humble-rmf-building-map-tools
```

## Question

Open-RMF coordinates robots through a central traffic schedule:
- fleet adapters report each robot's position;
- Open-RMF plans routes on a lane graph and negotiates conflicts.

That works when every robot is in the schedule and its state messages arrive. Multi-vendor sites
break both assumptions. Does adding navRl (a decentralized right-of-way layer at each robot) help
there, and does it cost anything where Open-RMF's assumptions hold?

## Setup (Gazebo + Nav2, same worlds and tasks as the other Gazebo runs)

- **Lane graph:** `scripts/make_nav_graph.py`, generated from the map so that nothing is hand-tuned
  for either side.
  - A 0.5 m lattice of waypoints with clearance ≥ 0.27 m, and lanes between neighbours.
  - Every robot's start (a parking spot) and goal are added as waypoints.
- **Fleet adapter:** `fleet_scenarios/rmf_nav2_adapter.py`, built on Open-RMF's Humble template.
  - Drives each waypoint of an Open-RMF path through the robot's own Nav2.
  - Holds robots at waypoints until their scheduled time.
  - Reports positions back to Open-RMF at 2 Hz.
- **Tasks:** one Open-RMF patrol task per integrated robot, sent as a `robot_task_request` to
  that robot, going to its goal waypoint.
- **Open-RMF + navRl:** identical, plus the navRl velocity gate on the integrated robots
  (`rmf_episode.py --navrl`).
  - Open-RMF still plans and dispatches.
  - navRl decides go / yield / back off / make way.
- **Same Nav2 parameters in both modes:** `nav2_mppi_policy.yaml`, whose long progress allowance
  keeps Nav2 from aborting while a robot is held.

## Conditions

| | foreign robots (plain Nav2, not in Open-RMF) | Open-RMF state updates lost |
|---|---|---|
| A, Open-RMF's best case | none | 0 % |
| B | robots 1 and 5 (8 robots) / robot 1 (4 robots) | 0 % |
| C | none | 30 % |
| D | as B | 30 % |

- Foreign robots drive straight to their goal with plain Nav2. They are invisible to Open-RMF.
  navRl treats them as non-cooperative robots: sensed, but sending no messages, as in training.
- Success means every robot reaches its goal, foreign robots included.

## Run

```
scripts/gz_rmf_batch.sh corridor_swap_w110_wf policies/mixed_v1 results/gazebo/rmf_n4 n4_s5000 ... n4_s5009
scripts/gz_rmf_batch.sh warehouse_w120_wf     policies/mixed_v1 results/gazebo/rmf_wh8 n8_s6000 ... n8_s6009
python scripts/rmf_report.py results/gazebo/rmf_wh8 --md docs/rmf_table.md
```

## What would count as a result

- **A:** Open-RMF + navRl is no worse than Open-RMF alone. If Open-RMF alone wins A, we report
  that.
- **B, C, D:** the claim is that navRl holds up where Open-RMF's assumptions break. It is shown
  only if the numbers say so.

## Before the first real run

The adapter was written before the packages could be installed. Check the Python API
(`rmf_adapter`) on the installed version. In particular check which task-acceptance call exists:
`consider_patrol_requests`, or the legacy `accept_task_requests`.
