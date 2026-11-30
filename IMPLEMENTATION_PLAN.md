# Implementation Plan: Decentralized Coordination for Nav2 Fleets

> **2026-11-30: direction changed.** The project is the MARL policy (Stage R in `TASKS.md`); the Nav2-plugin milestones below are now optional/later. `TASKS.md` is authoritative.

Companion to `RESEARCH_PLAN.md` (the original research idea). **Day-to-day work: follow `TASKS.md`.** This file is the background plan:
positioning, milestones, concrete tasks, exit criteria and status.
Updated 2026-11-30 after the community review (`docs/related_work.md`, ROS Discourse threads).

---

## 1. Positioning

**One line:** a drop-in, decentralized coordination layer for Nav2 fleets. It runs on every robot,
needs no central server, keeps stock Nav2/MPPI unchanged, and resolves deadlocks and congestion at
bottlenecks.

### Why decentralized (and how it relates to centralized systems)
The community's organized effort (Open-RMF Next-Gen, GSoC 2026; Interoperability SIG Feb 2026) is
**centralized**: a central path server plans for all robots, and Nav2 follows locally. Nobody is building
the decentralized, drop-in option. Nav2 core has no multi-robot coordination, and its maintainers point
to plugins.

| Setting | Role of this project |
|---|---|
| **No central system** (labs, hospitals, small warehouses, research fleets, 2–15 robots) | The complete coordination solution: install on each robot, no nav-graph drawing, no fleet adapters, no server |
| **With a central system** (Open-RMF) | The **local layer** that resolves what the central plan cannot (people, delays, robots falling behind) without a "global stop", and the **fallback** when the server or WiFi is unreachable |

**Benefits we must demonstrate, not just claim:**
1. No single point of failure (server crash ≠ fleet stop)
2. Graceful degradation with message loss and latency (WiFi dead zones)
3. Near-zero setup (no annotated route graph)
4. Mixed fleets and gradual roll-out (works next to robots that don't run it)
5. Fast local reaction (no server round-trip)

**What we concede:** centralized MAPF gives near-optimal plans and provable deadlock-freedom when
infrastructure and communication are reliable. Large single-vendor warehouses should use it. We
position as complementary, not as a replacement.

### Deliverables, in order of community value
1. **Benchmark** (`fleet_scenarios`): multi-robot Nav2 scenarios, metrics and baseline numbers. None
   exists. It is neutral ground, so we also offer it to Open-RMF Next-Gen / pycoordination to evaluate
   their planners.
2. **Rule-based coordinator** (`fleet_coordination`): priority yielding (decentralized default) and
   zone reservation (centralized comparison / option). Useful on day one.
3. **Learned policy** (optional upgrade): adapts coordination decisions **and** bounded MPPI
   parameters to width and density. This is the research contribution and the paper.

### Evidence so far that the learned policy has room to help
* No single rule wins in 2D: priority yielding (B2t) is best in narrow passages, while tuned Nav2
  without coordination (B1) is best in wider ones. The right behaviour depends on the situation, which is
  the case for an adaptive policy (`docs/baselines_2d_results.md`).
* At 8 robots every baseline deadlocks in corridor / intersection / lifelong.
* MPPI weights and the speed limit can be changed at runtime in Humble (`docs/phase0_findings.md`).

---

## 2. Milestones

### Milestone 1: Benchmark v0.1 (≈ 2 weeks)
**Goal:** a reproducible multi-robot Nav2 benchmark that shows the problem in real Nav2.

| # | Task | Status |
|---|---|---|
| 1.1 | 2D sim, 5 scenarios, shared metrics, B0–B3 baselines | **done** |
| 1.2 | Export scenarios → Gazebo worlds, Nav2 maps and task files (same geometry and tasks as 2D) | **done** |
| 1.3 | `fleet_scenarios` ROS package: N namespaced waffles, one Nav2+MPPI stack each, ground-truth localization | **done**, needs validation |
| 1.4 | Episode script + analyzer (`gz_episode.sh`, `gz_analyze.py`) | **done** |
| 1.5 | **Validation**: valid 2/3/4-robot runs with no CPU starvation; profile the CPU; reduce the per-robot Nav2 cost if needed (identical for all methods) | next |
| 1.5b | **Solo feasibility filter**: each robot of each task must reach its goal alone with stock Nav2; tasks that fail solo are replaced (they measure single-robot failure, not coordination) | done (`docs/a1_solo_feasibility.md`) |
| 1.6 | **Checkpoint 1**: B0 vs B1 in Gazebo, corridor / intersection / aisles, 3–4 robots, ≥ 10 seeds. Does real Nav2 deadlock? | |
| 1.7 | Lifelong mode in Gazebo (goal sequences in task files) | |
| 1.8 | README, deadlock GIF, results table → public GitHub repo | |
| 1.9 | **Design note on ROS Discourse (RFC, before building the plugin)**: benchmark evidence (GIF + numbers), proposed interface (§2.5), and questions to Nav2 maintainers: which integration point would they accept? Invite Open-RMF Next-Gen / pycoordination authors to use the benchmark | |

**Gate (Checkpoint 1):** if real Nav2 barely deadlocks at 3–4 robots, make the scenarios harder
(narrower / denser) or refocus on throughput **before** investing in Milestones 2–3.

### Milestone 2: Coordinator plugin v0.1 (≈ 3 weeks)
**Goal:** the rule-based coordinator working with unmodified Nav2 on **Jazzy/Kilted**, built so the same
logic runs in sim2d, unit tests and ROS.

| # | Task |
|---|---|
| 2.1 | **ROS-independent core library** `fleet_coordination_core`: refactor B2 (priority yield) and B3 (zone reservation) into pure functions/classes, with inputs = own state + neighbour `AgentState`s + passage-width/zone map, output = action. sim2d's coordinators become thin wrappers around it (identical code in 2D, tests and ROS) |
| 2.2 | Unit tests for the core (head-on, crossing, platoon, dropout, stale neighbours) |
| 2.3 | **Jazzy dev container** (Docker: ros:jazzy + Nav2 + Gazebo Harmonic, ~3–5 GB). The plugin is developed against Jazzy from day one; Humble support is a back-port if cheap |
| 2.4 | `fleet_msgs/AgentState.msg` (pose, velocity, path-ahead summary, action, stamp) + per-robot publisher |
| 2.5 | `fleet_coordination` node per robot (thin adapter over the core): decentralized priority yield by default; zone reservation as an optional central mode |
| 2.6 | **Nav2 integration (interface chosen with maintainer feedback from 1.9)**: BT.CPP **v4** nodes (`WaitForRightOfWay` condition, `BackOff` action) + example BT XML; `speed_limit` for slow-down. Note: `speed_limit = 0.0` means *no limit* in Nav2 (verified: `SpeedLimit.msg`, `NO_SPEED_LIMIT = 0.0`), so pausing must go through the BT |
| 2.7 | CI: unit tests + Nav2 **loopback-simulator** integration tests (Jazzy+, no physics) on every commit |
| 2.8 | Robustness hooks: message dropout / latency injection; robots without the coordinator (mixed fleet) |
| 2.9 | Gazebo (Harmonic) results on the benchmark: coordinator vs B0/B1 |
| 2.10 | Docs, release v0.1, **announce** on ROS Discourse (Navigation + Open-RMF General) |

### Milestone 3: Learned policy + paper (≈ 6–8 weeks)
**Goal:** an optional learned coordinator that matches or beats the best rule in every regime and
degrades gracefully under bad communication.

| # | Task |
|---|---|
| 3.1 | **GPU-batched 2D env** in PyTorch (`.venv-gpu`, RTX 3060): E envs × N robots stepped in parallel; same maps, planner fields and metrics as sim2d. Target ≫ 20k agent-steps/s |
| 3.2 | MPPI surrogate with Nav2 critic names; calibrate against Gazebo logs from Milestone 1 (time-to-goal, path deviation). Align the robot model to waffle (r = 0.22) |
| 3.3 | `marl/spec.py`: obs (own state, lidar bins, K=3 neighbours, passage width ahead, stall time), all **normalized by robot radius and max speed**; hybrid action (PROCEED/YIELD/BACK_OFF/REPLAN + bounded speed and critic weights); team reward (progress, goal, collision, deadlock, jerk/param-change). Shared by the env and the ROS node |
| 3.4 | MAPPO (single file, parameter sharing, centralized critic); curriculum 2 → 4 → 8 robots, wide → narrow |
| 3.5 | Domain randomization: robot size/speed, sensor noise, 50–300 ms latency, 0–50 % message dropout, non-cooperative robots |
| 3.6 | Ablations: A1 no-neighbour IPPO, A2 discrete only, A3 params only |
| 3.7 | Optional: MuJoCo (mjlab env, MuJoCo Warp) dynamics check: slip/acceleration randomization between 2D and Gazebo |
| 3.8 | ONNX export → learned mode **behind the same core interface** (onnxruntime, 5 Hz), with a watchdog falling back to the rule-based mode |
| 3.9 | Gazebo evaluation: all methods × scenarios × ≥ 30 seeds, 95 % CIs; robustness (dropout, latency, mixed fleet, unseen maps); interpretability plots |
| 3.10 | Paper / thesis chapter; release v1.0 |

**Exit (2D first, then Gazebo):**
1. Deadlock rate ≥ 50 % lower than the **best** rule-based baseline at 4 robots in narrow scenarios
2. Throughput ≥ 15 % higher than the best of B1/B2t/B3t in lifelong mode
3. No increase in collisions or min-separation violations vs B0
4. Beats A1 (no neighbour information), so the multi-agent part matters
5. With ≥ 20 % message dropout it still beats the zone-reservation arbiter, which is the decentralization claim

If 1–2 fail, Milestones 1–2 still stand on their own; publish them as a benchmark/tool paper.

### 2.5 Plugin integration options (decide with maintainers in 1.9)
| Integration point | Good for | Cost |
|---|---|---|
| External node + `speed_limit` | Slow-down | Easiest, all distros; cannot pause (0.0 = no limit, verified) |
| **BT condition/action nodes** | Yield / wait / back off | Idiomatic; users add nodes to their BT XML. BT.CPP v3 (Humble) ≠ v4 (Jazzy+) |
| Costmap layer (others' intended paths as cost) | Planner/controller avoid reserved passages | Idiomatic, planner-agnostic (later) |
| MPPI critic plugin | Smooth "don't enter a held passage" | MPPI-only (later) |
| Route Server operation | Route-graph users | Kilted+ only (later) |

Default proposal: coordinator node + BT v4 nodes + `speed_limit`.

### 2.6 Development workflow (test pyramid)
1. **Unit tests** of the core library (ms) on every change
2. **2D sim** with the same core code (seconds; hundreds of episodes; baseline sweeps)
3. **Nav2 loopback-sim integration tests** (Jazzy+, no physics) in CI
4. **Gazebo** only for benchmark numbers and demos (minutes per episode; never alongside heavy CPU jobs)

---

## 3. Baselines

| ID | Description | Where |
|---|---|---|
| B0 | Default Nav2 (MPPI defaults) | 2D, Gazebo |
| B1 | Tuned controller params (grid search, held-out seeds) | 2D done; Gazebo: tune MPPI weights similarly |
| B2 / B2t | Priority yielding: passage-width map, threshold calibrated to the controller, platooning (decentralized). B2t = on B1 params | 2D done |
| B3 / B3t | Virtual traffic lights (Gupta et al. 2025): central zone-reservation arbiter, FIFO + same-direction sharing | 2D done |
| B4 | Shifted Yielding Areas (He, Pan, Manocha, ICRA 2023), decentralized (optional, strong) | — |
| ext. | Open-RMF Next-Gen / pycoordination, if their authors want to run on the benchmark | — |

---

## 4. Machine & stack

| Item | Decision |
|---|---|
| OS / ROS | Ubuntu 22.04 → **ROS 2 Humble** (installed) for the benchmark (Milestone 1). **The plugin is developed on Jazzy in Docker** (Milestone 2; BT.CPP v4, Gazebo Harmonic, loopback sim) |
| Simulator | **Gazebo Classic 11**, headless, ≤ 4 robots, `GAZEBO_MODEL_DATABASE_URI=""`. CPU-bound by design (physics + Nav2 MPPI); the GPU does not help here |
| Controller | `nav2_mppi_controller`; params in `ros2_ws/src/fleet_scenarios/params/nav2_mppi.yaml` (global costmap static-only for multi-robot) |
| Robot | TB3 **waffle** in Gazebo (r = 0.22 m, depth camera removed, ground-truth odometry). sim2d uses burger: align in 3.2 |
| Python | `.venv-train` (py3.10, CPU: sim2d, baselines, sweeps); `.venv-gpu` (py3.11, torch 2.9.1+cu129 hard-linked from mjlab: training) |
| GPU | RTX 3060 6 GB: batched env + MAPPO (Milestone 3). Not for Gazebo/Nav2 |
| MuJoCo | Optional dynamics check (3.7), available in the mjlab venv |
| Disk | 13 GB free (2026-11-30, after archiving `~/so101_work` to the external drive: `~/so101_work.MOVED.txt`). The Jazzy image needs ~3–5 GB. Keep logs as compressed npz. Moving `~/venvs/mjlab-1.2` frees only ~0.7 GB (8.4 GB is hard-linked into `.venv-gpu`) |
| ROS apt | packages.ros.org TLS cert wrong (`*.osuosl.org`): `http://` in `ros2.sources` (GPG still verified) |
| DDS | **Cyclone DDS** (`ros-humble-rmw-cyclonedds-cpp`) for multi-robot Gazebo runs: Fast DDS drops lifecycle service replies during multi-robot Nav2 bring-up and hangs it (observed 2026-11-30) |
| Rule | Never run heavy 2D sweeps while Gazebo runs (CPU starvation invalidates episodes) |

## 5. Repository layout

```
navRl/
├── navrl/                    # Python package (no ROS deps)
│   ├── sim2d/                # maps, planner, controller, world (done); torch batched env (M3)
│   ├── baselines.py          # B0–B3 (done) → wrappers over coordination core (M2.1)
│   ├── coordination/         # ROS-independent core library: B2/B3 + learned policy interface (M2.1)
│   ├── metrics.py            # shared metrics (done)
│   ├── export_gazebo.py      # 2D scenarios → worlds/maps/tasks (done)
│   └── marl/                 # spec, MAPPO, ONNX export (M3)
├── ros2_ws/src/
│   ├── fleet_scenarios/      # benchmark: worlds, maps, tasks, launch, runner (M1)
│   ├── fleet_msgs/           # AgentState (M2)
│   ├── fleet_coordination/   # thin ROS node over the core library (M2/M3)
│   └── fleet_bt_nodes/       # C++ BT plugins (M2)
├── scripts/                  # sweeps, tuning, Gazebo episode/analyze
├── tests/
└── docs/                     # related work, phase results, findings
```

Key design rule: observation, action and reward are defined once (`navrl/marl/spec.py`) and imported
by both the training env and the ROS node, so features cannot drift between sim and Nav2.

---

## 6. Status log
- 2026-11-29: Phase 1a 2D pre-check, verdict GO (`docs/phase1a_results.md`)
- 2026-11-29: related work and community landscape (`docs/related_work.md`)
- 2026-11-29: Phase 0 on ROS Humble: MPPI runtime params verified (`docs/phase0_findings.md`)
- 2026-11-29: B1 tuning; B2 strengthened; B3 added; full 2D baseline sweep (`docs/baselines_2d_results.md`)
- 2026-11-29: Gazebo benchmark package built (Milestone 1.2–1.4); first run invalid due to CPU contention
- 2026-11-30: repositioned as decentralized and complementary to Open-RMF; plan restructured into 3 milestones
- 2026-11-30: plugin workflow revised: shared core library, Jazzy-first plugin (BT.CPP v4), design RFC before building, test pyramid with loopback sim; disk freed to 13 GB
- 2026-11-30: Gazebo validation fixes: Cyclone DDS (Fast DDS hung bring-up); per-robot scan topic (local costmaps were empty); TB3 sensor skirt (robots were invisible to each other's lidar: scan plane z=0.15 above the whole robot); kill-all before/after episodes. First valid 2-robot run (corridor 1.4 m): 0 collisions (old centre-distance check; see `docs/a2_gazebo_b0.md`), **head-on deadlock until timeout**
- 2026-11-30: MPPI ObstaclesCritic `cost_scaling_factor` 10 → 3 to match the costmap (mismatch stalled MPPI in 1.1 m passages). CPU profile, 4 robots: ~75 % idle, gzserver ~60 % of one core, each controller ~11 %, so no starvation. Valid runs: intersection 4 robots → all jam at the centre (deadlock); corridor 1.4 m, 2 robots → head-on deadlock / robot parked on a goal blocks the other
- Found: some exported starts are infeasible **solo** for stock MPPI (tight turn out of a room corner), which would confound multi-robot results
- 2026-11-30: A1 solo feasibility filter done. Two fixes first: goal yaw = approach direction (was start→goal; made MPPI stall next to goals) and B0 = Nav2 documented MPPI defaults + waffle limits (was under-sized). 840 solo runs: 0 failures; 23 runs with a controller stall in 12/120 tasks, task-dependent (9/10 repeat); stall-free runs ≤ 1.28× ideal, stalled ≥ 1.29×. 60 tasks selected (10 per world × {3, 4} robots), each robot clean in 2 runs (`docs/a1_solo_feasibility.md`, `tasks/selected.yaml`)
- 2026-11-30: **refocused on the MARL contribution.** The benchmark/plugin path was proving what nobody disputes (stock Nav2 has no coordination, so it deadlocks). The project is now the learned right-of-way policy in 2D (Stage R in `TASKS.md`); Gazebo/Nav2 becomes an optional deployment demo; plugin, RFC and B1-in-Gazebo moved to "Later". A2 (B0 in Gazebo) finishes in the background as a reference number.
- 2026-11-30: A2 stopped after 13/60 episodes (all deadlocked: 0/43 robots reached the goal; 2 episodes with real body contact). Contacts are now measured on the Gazebo collision bodies (`docs/a2_gazebo_b0.md`)
- **Next:** R1 waffle size in 2D, then R2 GPU env (see `TASKS.md`)
