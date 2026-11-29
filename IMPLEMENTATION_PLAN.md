# Implementation Plan — MARL Coordination Layer for Nav2

Companion to `RESEARCH_PLAN.md` (the research plan). This file turns each phase into concrete,
ordered work items with deliverables and exit criteria.

## Positioning (updated 2026-11-29, see `docs/related_work.md`)

No established decentralized multi-robot coordination package exists for Nav2. The maintainers keep
it out of core and point to plugins. The project is therefore framed **package-first**:

* **`nav2_fleet_coordination`**: drop-in, decentralized, with stock Nav2/MPPI left untouched.
  A **rule-based coordinator is the default** (B2/B3) and the **learned policy is an optional
  upgrade**. Users get value on day one; the paper claim is that the learned policy beats the rules.
* **Standalone benchmark**: multi-robot Nav2 scenarios + metrics. No such benchmark exists, and it is
  the most reusable piece.
* **Headline claim**: robustness under unreliable communication and mixed fleets, plus
  bottleneck deadlocks. This is where traffic-light / Open-RMF approaches are weakest and what
  CoRL-MPPI (closest competitor) does not test.
* Generalize across robots: normalize observations by robot radius and max speed, and train across
  robot sizes, so users need **no retraining**.
* Distros: develop on Humble (this laptop), and support **Jazzy and Kilted through Docker**. Investigate
  feeding blocked edges to Kilted's `nav2_route` ReroutingService.

## Machine & stack decisions

Checked on this laptop (2026-11-29):

| Item | Found | Decision |
|---|---|---|
| OS | Ubuntu 22.04.5 | **ROS 2 Humble** (Jazzy needs 24.04) |
| Simulator | none installed | **Gazebo Classic 11**: it is what `nav2_bringup` and `turtlebot3_gazebo` ship with on Humble. It is EOL, but it has the fewest integration problems. Move to Gazebo Fortress only if Classic blocks us. |
| Controller | — | `nav2_mppi_controller` (shipped in Humble) |
| CPU / RAM | 16 threads / 15 GB | Gazebo capped at 4 robots, headless. Training env runs on vectorized NumPy. |
| GPU | RTX 3060 Laptop, 6 GB | Enough for MAPPO, which is small MLPs. A CPU-only torch install also works. |
| Python | 3.10, no torch / pettingzoo / mujoco | One venv for training (`.venv-train`). ROS nodes use the system Python plus `onnxruntime`. |
| Disk | 13 GB free after cleanup | Enough for ROS (~4 GB). Install CPU torch first; CUDA torch only if training is too slow. |
| ROS apt | packages.ros.org TLS cert currently wrong (served `*.osuosl.org`) | Use `http://` in `ros2.sources`; apt still verifies GPG signatures. |

## Repository layout (target)

```
navRl/
├── navrl/                  # pip-installable Python package (pyproject.toml), no ROS deps
│   ├── sim2d/
│   │   ├── maps.py         # [done] 5 width-parameterized scenarios + PGM/YAML export
│   │   ├── planner.py      # [done] Dijkstra on inflated grid (NavFn-like), geodesic field
│   │   ├── controller.py   # [done] sampling controller w/ MPPI critic names + collision monitor
│   │   ├── world.py        # [done] multi-robot sim, Nav2-like BT recovery, coordinator API
│   │   ├── env.py          # Phase 2: PettingZoo ParallelEnv + batched core
│   │   ├── lidar.py        # Phase 2: vectorized raycast
│   │   └── mppi_surrogate.py  # Phase 2: calibrated MPPI surrogate
│   ├── baselines.py        # [done] B0, B1 (tuned), B2 (priority yield), B3 (virtual traffic lights)
│   ├── metrics.py          # [done] shared metrics (2D + rosbag)
│   └── marl/               # Phase 2: spec.py, MAPPO, ablations, ONNX export
├── scripts/                # run_2d_baselines.py, tune_b1.py, calibrate_pass_width.py, debug_plot.py
├── tests/
├── ros2_ws/src/
│   ├── fleet_msgs/         # AgentState.msg
│   ├── fleet_scenarios/    # worlds, maps, multi-robot launch, Nav2 param sets (B0/B1)
│   ├── fleet_baselines/    # B2/B3 rule-based coordinators (the package's default mode)
│   ├── marl_coordinator/   # ONNX inference node + watchdog
│   └── fleet_bt_nodes/     # BT plugins: YieldWait, BackOff, RequestReplan, condition node
├── eval/                   # rosbag → log arrays → navrl.metrics
└── docs/related_work.md
```

Key design choice: **observation, action and reward are defined once** (`marl/spec.py`), and
`sim2d` and `marl_coordinator` both import that spec. This prevents sim-to-sim drift caused by
mismatched feature encoding, which is the most common silent bug in this kind of project.

---

## Phase 0: Setup (2–3 days)

1. Free disk space (target ≥ 25 GB free).
2. Install ROS 2 Humble: `ros-humble-desktop`, `ros-humble-navigation2`, `ros-humble-nav2-bringup`,
   `ros-humble-turtlebot3*`, `ros-humble-gazebo-ros-pkgs`, `python3-colcon-common-extensions`.
3. Smoke test: one TB3 running Nav2 + MPPI in the stock world, headless, reaching a goal sent from the CLI.
4. `git init`, `.gitignore`, and the training venv (`numpy`, `torch`, `pettingzoo`, `gymnasium`, `onnx`, `onnxruntime`, `matplotlib`, `pandas`).
5. **Verify before designing around it:** on Humble, list which MPPI parameters accept runtime updates
   (`ros2 param set /controller_server FollowPath.<critic>.cost_weight ...` and confirm the behaviour
   changes), and confirm that `controller_server` listens on `speed_limit`. The results decide the
   continuous action set.

**Exit:** a single robot navigates with MPPI, and we have a written list of the MPPI params that can be changed at runtime.

---

## Phase 1: Baselines & failure analysis (weeks 1–3)

Order adjusted to get the go/no-go signal early and cheaply:

### 1a. Quick 2D pre-check (week 1, in parallel with Gazebo setup) **[DONE, verdict GO, docs/phase1a_results.md]**
- Build a minimal `sim2d` with diff-drive, the 5 maps, and a pure-pursuit-plus-obstacle-slowdown controller
  (not full MPPI yet).
- Implement B2 (ID-based right-of-way + wait zones) in 2D.
- Measure B2's deadlock rate at 4 and 8 robots across corridor and doorway widths.
- **Why:** this gives an early read on the go/no-go question before weeks of Gazebo work, and this
  code becomes the base of Phase 2 anyway.

### 1b. Gazebo multi-robot (weeks 1–2)
- `fleet_scenarios`: N namespaced TB3s (`/robot_i`), one Nav2 stack each, using the same static map. Start
  with AMCL per robot, or skip localization with ground-truth odom → map TF to save CPU. **Use
  ground truth initially**, because localization noise is not what we are studying.
- 5 parameterized worlds (generated from templates by width, so 2D and Gazebo maps come from the same source).
- Scenario runner: spawns robots, sends goals (single-shot or lifelong random), records a rosbag, then tears down.
  It must be scriptable so runs can be batched overnight.

### 1c. Metrics (week 2)
- `eval/`: rosbag → per-run CSV with success, deadlock (no progress for T s while within d of
  another robot), makespan, goals/hour, min separation, collisions, and jerk.
- The 2D env reports the same metrics through the same functions.

### 1d. Baselines (week 3)
- B0: default Nav2 MPPI params.
- B1: hand-tuned params, using a small grid search per scenario family.
- B2: `fleet_baselines` node that reads `/fleet/agent_state` and pauses or resumes navigation by
  ID priority inside conflict zones. **[2D done]** Uses a passage-width map, a narrow threshold
  calibrated to the controller (1.1 m) and platooning.
- B3: Virtual Traffic Lights (Gupta et al. 2025), a central zone-reservation arbiter. **[2D done]**
- B4 (optional, strong): Shifted Yielding Areas (He, Pan, Manocha, ICRA 2023), a decentralized
  rule that moves the conflict point into open areas.
- At least 10 seeds × 5 scenarios × {2, 3, 4} robots.

### 1e. Literature note
- `docs/related_work.md`, one page, covering the papers listed in the research plan.

**Go/no-go gate:** if B2 gets under ~2% deadlocks with good throughput at 4 robots, tighten the scenarios
(narrower, denser, lifelong) until it clearly fails, or shift the focus to throughput.
**Deliverable:** a baseline results table plus 3–4 recorded failure cases.

---

## Phase 2: Fast env & MARL (weeks 4–8)

1. **Vectorize `sim2d`** (week 4): batch the env core over E environments × N robots in NumPy,
   wrap it in the PettingZoo Parallel API. Target ≥ 20k agent-steps/s on CPU.
2. **MPPI surrogate** (week 5): sampled trajectories, with the same critic set as the Nav2 config
   (Goal, PathAlign, PathFollow, Obstacles/Cost, Constraint) and the same parameter names.
   Calibrate it against the Phase 1 logs by fitting a small set of scale factors so that time-to-goal
   and path deviation match on single-robot runs.
   *Cost:* MPPI per step is expensive. Keep sample counts low (e.g. 64 × 20) and run the surrogate
   at the controller rate with the policy acting every k steps.
3. **`marl/spec.py`**: observation layout (own state, 16–32 lidar bins, K=3 neighbours, bottleneck
   width, stall time), hybrid action (4-way categorical plus a bounded Gaussian squashed into safe
   ranges), and reward terms with their weights.
4. **MAPPO** (weeks 6–7): single-file implementation (easier to debug than BenchMARL for a
   hybrid action space). Shared actor, centralized critic over all agents' observations.
   Curriculum: 2 → 4 → 8 robots, wide → narrow.
5. **Ablations** A1 (IPPO, no neighbours), A2 (discrete only), A3 (params only) share the code path
   and are switched with config flags.
6. **Domain randomization:** sensor noise, 50–300 ms latency, neighbour-message dropout, speed limits.
7. Evaluate in 2D against B0–B3 with the shared metrics.
8. Generalization: normalize observations by robot radius and max speed; randomize robot size and speed
   during training (TB3 burger → waffle-sized).

**Exit:** the full model beats the best of B2/B3 on deadlock rate in 2D at 4 robots, and beats A1.

---

## Phase 3: Nav2 integration (weeks 9–12)

1. `fleet_msgs/AgentState.msg`: pose, velocity, path heading, last action, stamp.
2. `marl_coordinator` (Python, onnxruntime): builds the observation from TF, scan, plan and
   `/fleet/agent_state` **using `marl/spec.py`**, runs inference at 5 Hz, then:
   - publishes speed on `speed_limit`
   - sets MPPI critic weights through an async parameter client, rate-limited and applied only when the change exceeds a threshold
   - sends discrete actions to the BT through a topic or blackboard
3. `fleet_bt_nodes`: C++ BT plugins plus a modified `navigate_w_replanning` BT XML containing
   YieldWait, BackOff and RequestReplan branches.
4. Watchdog: if inference is stale for more than 500 ms, restore the default params and hand over to the
   rule-based coordinator (which is also the package's default mode).
5. Package hygiene for adoption: C++ BT plugins, YAML params, lifecycle nodes, CI, and a Docker image for
   Jazzy/Kilted.
6. Sim-to-sim: run the Phase 1 scenarios in Gazebo. If performance degrades, go back to Phase 2, step 2.

**Exit:** the full model runs on 4 Gazebo robots across all scenarios with no new collisions compared with B0.

---

## Phase 4: Evaluation & release (weeks 13–16)

- Batch runner: every method × scenario × ≥ 30 seeds, run overnight, then aggregate means and 95% CIs.
- Scaling: 2/4/8 robots in 2D and 2/3/4 in Gazebo. Robustness: unseen maps, 0–50% dropout, latency, mixed fleet.
- Interpretability plots: parameters against bottleneck width, and a timeline of yield decisions.
- Release: README with a before/after GIF (plain Nav2 deadlock vs. coordinated), one-command Docker demo,
  benchmark released as its own package, ROS Discourse announcement. Write-up.

---

## Status / next steps (2026-11-29)
- [x] Phase 1a: 2D sim, B0/B2/B3, metrics, sweep → GO
- [x] Related work + positioning (`docs/related_work.md`)
- [ ] B1 grid search (`scripts/tune_b1.py`), then 2D sweep of B0–B3 at 4 and 8 robots
- [ ] Install ROS 2 Humble (user, http workaround) → Phase 0 smoke test + runtime-param check
- [ ] Phase 1b: Gazebo multi-robot scenarios from the same map builders
