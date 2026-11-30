# A1: Solo feasibility of benchmark tasks (2026-11-30)

**Question.** Can every robot of every benchmark task reach its goal *alone* with the B0 Nav2
configuration? Multi-robot episodes should only fail because of interactions between robots.
Single-robot failures would be counted as deadlocks and overstate the coordination problem.

## Method
* Worlds: `corridor_swap_w110`, `intersection_w110`, `warehouse_aisles_w110` (Checkpoint 1 set),
  tasks with 3 and 4 robots, seeds s0–s19.
* One Gazebo instance per world with a single waffle (`spawn:=1`). For each task and robot i, the
  robot is teleported to start i (`/gazebo/set_entity_state`), its costmaps are cleared, and it
  is sent to goal i (`solo_check.py`). Aborts are re-sent until a timeout, as in the episode runner.
* **Ideal time** = planned path length / 0.26 m/s + (start turn + goal turn) / 1.82 rad/s
  (2D planner, inflated by r = 0.22).
* **Feasible** = for every robot, in **two independent runs**: goal reached, no abort/retry,
  **no controller stall**, time ≤ 1.5 × ideal. A stall is a controller_server "Failed to make
  progress": the Nav2 BT recovers from it (clear costmaps, spin, back up) *without* aborting the
  goal, so it never shows up as a retry, only as extra time. `solo_check` counts stalls from
  `/rosout`; for runs recorded before that, `scripts/solo_stalls_from_log.py` assigns them from
  the launch log (both methods agree exactly on the second pass: 14/14 stalls).
* Three worlds run in parallel (separate ROS domains / Gazebo ports), one robot each. CPU stays
  ~75 % idle. The few "control loop missed its rate" warnings occur almost only during stalls
  (recoveries), not in normal driving, so parallel runs don't distort times.

## Findings that changed the benchmark
The first batch (old setup, `results/gazebo/solo_v1_invalid/`) had **~24 % of solo runs slow or
failed**, many at a tight 4–5× ideal (recovery behaviours eventually freed the robot). Tracing the
robot pose and the controller events showed two causes, both fixed:

1. **Goal yaw was "direction start → goal"**, unrelated to how the robot arrives. Next to the
   goal, MPPI's goal-distance and goal-angle critics cancel out and it outputs zero velocity.

   | goal yaw vs approach direction | slow or failed |
   |---|---|
   | < 15° | 1 % |
   | 15–30° | 17 % |
   | > 30° | ~50 % |

   Fix: goals are `[x, y, yaw]` with yaw = heading of the last 0.4 m of the planned path, as when
   sending a robot to a dock or shelf. Positions and seeds are unchanged (verified).
2. **MPPI was under-sized** (left over from the CPU-starved setup): 40 steps × 0.05 s = 0.5 m
   look-ahead at 0.26 m/s, 1000 samples, `wz_max` 1.0 (waffle: 1.82). Robots overshot goals and
   then sat in a local minimum. Fix: **B0 = Nav2's documented MPPI defaults** (56 steps,
   2000 samples, documented critic weights) **+ the waffle's limits** (±0.26 m/s, ±1.82 rad/s).

Result on `corridor_swap_w110`, 3 robots, 20 seeds (60 solo runs): **60/60 clean**, time/ideal
median 0.98, p95 1.10, max 1.24, zero "failed to make progress", zero missed control cycles.

## Results (full batch)
3 worlds × {3, 4} robots × 20 seeds = 120 tasks, 420 robots. Pass 1 on all tasks; pass 2 on every
task clean in pass 1; tasks that stalled or were borderline in pass 1 were also re-run, to see
whether the stall repeats. 840 solo robot-runs in total
(`results/gazebo/solo_b0v2/`: `<world>.yaml`, `.rerun.yaml`, `.pass2.yaml`).

* **0 failures, 0 aborts** in 840 runs: every goal is reachable solo.
* **23 runs with a stall**, in 12 tasks. Stalls and time separate perfectly:

  | | time / ideal |
  |---|---|
  | runs without a stall (n = 404 clean task-robots, worst of their runs) | median 1.01, p95 1.15, p99 1.22, **max 1.28** |
  | runs with a stall | **≥ 1.29**, typically 2–3.5 |

  So the 1.5× limit lies in an empty gap; the stall rule alone would give the same selection.
* **Stalls depend on the task.** Of the 10 stalled tasks that were re-run, 9 stalled again
  (often the same robot with the same number of stalls, e.g. corridor n4_s14 robot 2: 4 stalls in
  both runs). Of the 110 tasks clean in pass 1, only 3 stalled in pass 2 (~3 %). These are
  start/goal poses next to walls or room corners where stock MPPI needs recoveries, i.e.
  single-robot problems that the multi-robot benchmark must not count as deadlocks.

| world | n3 feasible | n4 feasible | rejected tasks |
|---|---|---|---|
| corridor_swap_w110 | 20/20 | 18/20 | n4_s8, n4_s14 |
| intersection_w110 | 18/20 | 19/20 | n3_s7, n3_s15, n4_s15 |
| warehouse_aisles_w110 | 16/20 | 17/20 | n3_s0, n3_s2, n3_s4, n3_s5, n4_s0, n4_s6, n4_s10 |

**Selection** (`ros2_ws/src/fleet_scenarios/tasks/selected.yaml`): the first 10 feasible seeds per
world and robot count, 60 tasks. Every robot of every selected task is clean in ≥ 2 runs.

**Residual risk.** A task clean twice can still stall solo now and then (~3 % per task-run on
the pass-2 rate, lower after two clean runs). In A2, a multi-robot failure where a robot was
stalled *with no other robot near it* should be flagged as a solo stall, not a deadlock.

**Ideal times** (the denominator of normalized metrics in A2) are the 2D path-length + turn model
above; for clean runs, measured solo time / ideal is 0.96–1.15 (p10–p95).

## Reproduce
```
results/gazebo/solo_b0v2/run_batch.sh       # pass 1 (corridor n3 was run first, separately)
results/gazebo/solo_b0v2/rerun_batch.sh     # re-run of stalled / borderline tasks
results/gazebo/solo_b0v2/pass2_batch.sh     # pass 2 on the tasks clean in pass 1
python scripts/solo_stalls_from_log.py <world>.yaml <world>.launch.log <world>.out   # older files only
python scripts/select_tasks.py results/gazebo/solo_b0v2/*_w110*.yaml
```
