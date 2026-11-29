# MARL Coordination Layer for Nav2: Deadlock-Aware, Fleet-Adaptive Controller Parameters

**Idea in one line:** Keep Nav2 (planner, MPPI controller, collision monitor) as it is. Run a small decentralized MARL policy on each robot that watches its neighbours and, a few times per second, (a) picks a coordination action (go / yield / back off / reroute) and (b) adjusts bounded MPPI parameters and the speed limit, so that robots sharing a space stop deadlocking and move through bottlenecks faster.

**Hardware:** one laptop. **Simulators:** custom 2D vectorized env (training), Gazebo + Nav2 + RViz (integration and evaluation), MuJoCo (optional dynamics check).

---

## 0. Impact assessment (read before committing)

### Why it matters
| Evidence | What it means for operations |
|---|---|
| Nav2 has no multi-robot coordination layer, and its maintainer says no single method fits the user base (Nav2 Route Server RFC, ROS Discourse) | Anyone running several Nav2 robots in one space has to build coordination themselves or adopt Open-RMF, whose Nav2 adapter (free_fleet) has lagged behind |
| Deadlock handling in AMR intralogistics still relies mostly on rigid rules (Müller, MARL for Deadlock Handling, arXiv 2511.07071) | Deadlocks are binary failures. A blocked corridor stops every robot behind it and usually needs a person to clear it |
| Congestion caps fleet scaling: in one hybrid order-picking study, adding 10 AGVs under heavy congestion raised throughput by only 3% (Oxford ORA study) | The value of extra robots is lost to traffic, so better traffic handling pays off directly in throughput per robot |
| Tuning Nav2 is still "more art than science", with hundreds of parameters | Every new site and fleet size means expert retuning. Adaptive parameters cut commissioning time |
| Single-robot RL parameter tuning (APPLR) gave a 6–10% faster traversal than DWA and works inside a classical planner, so it keeps its safety and explainability | It's proven that acting in parameter space is safe and learnable. No one has extended it to multiple interacting robots |

### Why the two ideas belong together
- Deadlock resolution alone (yield / wait / back off) fixes failures but leaves robots slow and over-cautious in open space.
- Parameter tuning alone makes each robot locally better but can't resolve a symmetric face-off: two well-tuned robots still meet head-on in a corridor.
- **Combined**, one policy uses the same neighbour-aware observation to handle both the rare discrete conflict and the continuous "how aggressive should I be right now" question. One learned module and one Nav2 integration point cover two pain points.

### Honest limits (where the impact is smaller)
- Large commercial fleets already use centralized traffic managers (lane reservation, vendor fleet managers). The impact is highest for **decentralized, mixed-vendor, small-to-mid fleets on Nav2 without heavy infrastructure**: hospitals, labs, small warehouses, research fleets.
- Single-robot gains from parameter tuning are modest (around 6–10%). The multi-robot benefit has to show up mainly in **deadlock rate and throughput under congestion**, not in solo speed.
- **The project only has impact if it beats a strong rule-based baseline** (priority right-of-way + Nav2 collision monitor), not just default Nav2. Phase 1 includes a go/no-go check for this.

**Verdict:** Real and relevant impact *if* you frame it as a drop-in, decentralized Nav2 coordination plugin and show it beats rule-based yielding at 4+ robots in bottleneck-heavy layouts. Without that comparison it's just another RL-navigation paper.

---

## 1. System design (reference)

**Per-robot agent (decentralized execution, centralized training: CTDE / MAPPO with parameter sharing)**

- **Decision rate:** 2–5 Hz. MPPI keeps running at its normal rate underneath.
- **Observation:**
  - own velocity, distance to goal, curvature of the next ~2 m of the global path
  - 16–32 downsampled lidar or local-costmap bins
  - K=3 nearest neighbours: relative pose, velocity, heading of their path, their last action (shared over a `/fleet/agent_state` topic)
  - bottleneck feature: free width along the path ahead
  - time without progress
- **Action (hybrid):**
  - discrete: `{PROCEED, YIELD_WAIT, BACK_OFF, REQUEST_REPLAN}`
  - continuous, clipped to safe ranges: `max_vel_x` scale (via Nav2 `speed_limit` topic), MPPI critic weights (e.g. PathFollow / PathAlign / Goal / Obstacles or Cost critic weights), and the collision-margin scale
- **Team reward:**
  - `+` progress toward the goal (summed over the team), `+` bonus on reaching the goal
  - `−` collision (large), `−` deadlock (no progress for T seconds while within distance d of another robot)
  - `−` small time penalty, `−` jerk or parameter-change penalty (stops parameters flickering)
- **Safety:** Nav2 `collision_monitor` stays as the hard safety layer. RL can only move parameters inside bounded ranges, and can never command velocity directly.

---

## 2. Phases and tasks

### Phase 1: Baselines and failure analysis (≈ weeks 1–3)
Goal: measure how bad the problem is with what Nav2 already offers.

- [ ] Literature check: confirm no existing Nav2-native *multi-agent* parameter policy exists (APPL family, RL-MAPF hybrid arXiv 2511.22685, Müller 2511.07071, Social Mini-Games 2508.13459). Write a one-page related-work note.
- [ ] Set up 2–4 TurtleBot3 (or a similar diff-drive robot) in Gazebo, **headless** (no GUI; RViz only for debugging), each with its own namespaced Nav2 stack running MPPI.
- [ ] Build 5 scenarios with parameterized width: corridor swap, doorway, 4-way intersection, warehouse aisles, lifelong random goals.
- [ ] Write a metrics logger (rosbag → Python): success rate, deadlock rate, makespan, throughput (goals/hour), min separation, collisions, jerk.
- [ ] Run baselines: B0 default Nav2, B1 hand-tuned Nav2, B2 rule-based priority yielding (ID-based right-of-way + wait zones).
- [ ] **Go/no-go:** if B2 already gets deadlock rate < ~2% and good throughput at 4 robots, make the scenarios harder (narrower, denser) or pivot the focus toward throughput tuning.

Laptop tips: lower the lidar rate and resolution, use a real-time factor < 1 if needed, and keep each run to 3–4 robots in Gazebo.

### Phase 2: Fast training environment and MARL (≈ weeks 4–8)
Goal: train a policy fast on a laptop. Gazebo is too slow to train in, so it's only used for evaluation.

- [ ] Write a vectorized 2D environment (NumPy/PyTorch, PettingZoo parallel API): diff-drive kinematics, raycast lidar, occupancy-grid maps of the Phase 1 scenarios plus procedurally generated ones.
- [ ] Implement a **simplified MPPI surrogate** with the same critics and parameters as Nav2 MPPI. Calibrate it against Phase 1 Nav2 logs (trajectories, time-to-goal) so the parameters mean the same thing in both.
- [ ] Optionally use MuJoCo for a diff-drive model with friction/slip to randomize the dynamics.
- [ ] Train MAPPO with parameter sharing (CTDE): use BenchMARL / TorchRL or a single-file MAPPO implementation; run on CPU (and laptop GPU if you have one).
- [ ] Curriculum: 2 → 4 → 8 robots, wide → narrow passages.
- [ ] Ablations, needed for the impact claim:
  - A1 independent PPO, no neighbour observations (= multi-robot APPLR)
  - A2 discrete coordination actions only
  - A3 parameter actions only
  - Full model
- [ ] Domain randomization: sensor noise, latency (50–300 ms), dropped neighbour messages, robot speed limits.

### Phase 3: Nav2 integration (≈ weeks 9–12)
Goal: the trained policy controls real Nav2 stacks in Gazebo.

- [ ] Export the policy to ONNX. Write a ROS 2 node `marl_coordinator` (one per robot, runs inference with onnxruntime on CPU).
- [ ] Publish and subscribe to `/fleet/agent_state` (small custom message, 5 Hz).
- [ ] Action execution:
  - speed via the `speed_limit` topic
  - MPPI critic weights via dynamic parameter updates (check which MPPI params can be changed at runtime in your ROS 2 distro)
  - `YIELD_WAIT` / `BACK_OFF` / `REQUEST_REPLAN` via a custom Behavior Tree node or condition in the navigator BT
- [ ] Sim-to-sim transfer: evaluate in Gazebo on the Phase 1 scenarios. If it degrades, recalibrate the surrogate and retrain with more randomization.
- [ ] Watchdog: if the policy times out, fall back to the default parameters plus the B2 rule-based behaviour.

### Phase 4: Evaluation, robustness and release (≈ weeks 13–16)
Goal: evidence strong enough to claim operational impact.

- [ ] Full benchmark: B0, B1, B2, A1–A3 and the full model on all scenarios, ≥ 30 seeds each. Report the mean and 95% confidence interval.
- [ ] Scaling: 2/4/8 robots in the 2D environment, 2/3/4 robots in Gazebo. Show where rule-based yielding breaks down.
- [ ] Robustness: unseen maps, communication dropout (0–50%), message latency, mixed fleet (some robots running vanilla Nav2).
- [ ] Explain the learned behaviour: plot parameter values against the bottleneck feature, and log when it decides to yield.
- [ ] Release: open-source ROS 2 package (`marl_coordinator`, BT node, scenarios, metrics scripts), README with a one-command demo, and a short video from RViz.
- [ ] Write-up: workshop or conference paper, or thesis chapter.

---

## 3. Success criteria (must hit to claim impact)
1. **Deadlock rate** ≥ 50% lower than B2 (rule-based) at 4 robots in narrow scenarios.
2. **Throughput** (goals/hour) ≥ 15% higher than B1/B2 in lifelong mode.
3. **No increase** in collisions or minimum-separation violations compared with B0.
4. The full model beats A1 (no neighbour information), which shows the *multi-agent* part is what helps.
5. It works with ≥ 20% message dropout and degrades gracefully.

These targets are a starting point; adjust them after you see the Phase 1 numbers.

## 4. Main risks and mitigations
| Risk | Mitigation |
|---|---|
| Surrogate MPPI ≠ Nav2 MPPI | Calibrate on Phase 1 logs, domain randomization, short fine-tuning in Gazebo if needed |
| Policy learns to "freeze" to avoid collisions | Team progress reward + deadlock penalty, and track time-to-goal |
| Laptop too slow for multi-robot Gazebo | Headless runs, ≤ 4 robots, lower sensor rates, batch runs overnight |
| Non-stationarity / poor MARL convergence | Parameter sharing, CTDE critic, curriculum, small action ranges |
| Rule-based baseline is already good enough | Phase 1 go/no-go; shift the focus to throughput in denser layouts |

## 5. Key references
- Nav2 Route Server RFC (multi-robot scope): discourse.ros.org/t/nav2-request-for-comment-route-server/28410
- APPLR: arXiv 2011.00397
- MARL for deadlock handling among AMRs: arXiv 2511.07071
- Deadlock-free hybrid RL-MAPF: arXiv 2511.22685
- Multi-robot navigation in Social Mini-Games: arXiv 2508.13459
- slam_toolbox multi-robot + Nav2 on 3 TurtleBot3s (Jazzy): discourse.openrobotics.org/t/59212
