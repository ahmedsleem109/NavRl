# Implementation Plan: Decentralized Coordination for Nav2 Fleets

Companion to `RESEARCH_PLAN.md` (the original research idea). This file is the working plan:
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
| 1.6 | **Checkpoint 1**: B0 vs B1 in Gazebo, corridor / intersection / aisles, 3–4 robots, ≥ 10 seeds. Does real Nav2 deadlock? | |
| 1.7 | Lifelong mode in Gazebo (goal sequences in task files) | |
| 1.8 | README, deadlock GIF, results table → public GitHub repo | |

**Gate (Checkpoint 1):** if real Nav2 barely deadlocks at 3–4 robots, make the scenarios harder
(narrower / denser) or refocus on throughput **before** investing in Milestones 2–3.

### Milestone 2: Coordinator v0.1 (≈ 2–3 weeks)
**Goal:** the rule-based coordinator working with unmodified Nav2, and the first community announcement.

| # | Task |
|---|---|
| 2.1 | `fleet_msgs/AgentState.msg` (pose, velocity, path-ahead summary, action, stamp) and a `/fleet/agent_state` publisher per robot |
| 2.2 | `fleet_coordination` node per robot: B2 priority yielding (decentralized). Actuation: pause/resume via `speed_limit` + BT, back-off |
| 2.3 | B3 zone-reservation arbiter as an optional central mode (comparison and option) |
| 2.4 | BT plugins (C++): `YieldWait`, `BackOff`, `RequestReplan` + an example BT XML |
| 2.5 | Gazebo results: B2/B3 vs B0/B1 on the benchmark |
| 2.6 | Robustness hooks: message dropout / latency injection, and robots that don't run the coordinator (mixed fleet) |
| 2.7 | Docker image for Jazzy/Kilted, CI, docs |
| 2.8 | **Announce** on ROS Discourse (Navigation + Open-RMF General): benchmark, coordinator, and an invitation to the Open-RMF Next-Gen / pycoordination authors to evaluate on the benchmark. Ask Nav2 maintainers which plugin interface they prefer (BT nodes, `speed_limit`, Route Server ReroutingService). |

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
| 3.8 | ONNX export → `fleet_coordination` learned mode (onnxruntime, 5 Hz) with a watchdog falling back to the rule-based mode |
| 3.9 | Gazebo evaluation: all methods × scenarios × ≥ 30 seeds, 95 % CIs; robustness (dropout, latency, mixed fleet, unseen maps); interpretability plots |
| 3.10 | Paper / thesis chapter; release v1.0 |

**Exit (2D first, then Gazebo):**
1. Deadlock rate ≥ 50 % lower than the **best** rule-based baseline at 4 robots in narrow scenarios
2. Throughput ≥ 15 % higher than the best of B1/B2t/B3t in lifelong mode
3. No increase in collisions or min-separation violations vs B0
4. Beats A1 (no neighbour information), so the multi-agent part matters
5. With ≥ 20 % message dropout it still beats the zone-reservation arbiter, which is the decentralization claim

If 1–2 fail, Milestones 1–2 still stand on their own; publish them as a benchmark/tool paper.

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
| OS / ROS | Ubuntu 22.04 → **ROS 2 Humble** (installed). Jazzy/Kilted via Docker for release |
| Simulator | **Gazebo Classic 11**, headless, ≤ 4 robots, `GAZEBO_MODEL_DATABASE_URI=""`. CPU-bound by design (physics + Nav2 MPPI); the GPU does not help here |
| Controller | `nav2_mppi_controller`; params in `ros2_ws/src/fleet_scenarios/params/nav2_mppi.yaml` (global costmap static-only for multi-robot) |
| Robot | TB3 **waffle** in Gazebo (r = 0.22 m, depth camera removed, ground-truth odometry). sim2d uses burger: align in 3.2 |
| Python | `.venv-train` (py3.10, CPU: sim2d, baselines, sweeps); `.venv-gpu` (py3.11, torch 2.9.1+cu129 hard-linked from mjlab: training) |
| GPU | RTX 3060 6 GB: batched env + MAPPO (Milestone 3). Not for Gazebo/Nav2 |
| MuJoCo | Optional dynamics check (3.7), available in the mjlab venv |
| Disk | ~8–9 GB free: watch rosbag/log sizes; keep logs as compressed npz |
| ROS apt | packages.ros.org TLS cert wrong (`*.osuosl.org`): `http://` in `ros2.sources` (GPG still verified) |
| Rule | Never run heavy 2D sweeps while Gazebo runs (CPU starvation invalidates episodes) |

## 5. Repository layout

```
navRl/
├── navrl/                    # Python package (no ROS deps)
│   ├── sim2d/                # maps, planner, controller, world (done); torch batched env (M3)
│   ├── baselines.py          # B0–B3 (done)
│   ├── metrics.py            # shared metrics (done)
│   ├── export_gazebo.py      # 2D scenarios → worlds/maps/tasks (done)
│   └── marl/                 # spec, MAPPO, ONNX export (M3)
├── ros2_ws/src/
│   ├── fleet_scenarios/      # benchmark: worlds, maps, tasks, launch, runner (M1)
│   ├── fleet_msgs/           # AgentState (M2)
│   ├── fleet_coordination/   # rule-based + learned coordinator nodes (M2/M3)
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
- **Next:** Milestone 1.5 (Gazebo validation + CPU profile), then 1.6 (Checkpoint 1)
