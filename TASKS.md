# Task list

One list, in order. Work top to bottom. **Rule: one active task at a time, plus at most one
background run** (Gazebo batches run unattended on the CPU; GPU work can go alongside them).

Each task has a **Done when** line. If a task isn't on this list, it's not in scope (see "Parked").

---

## ✅ Done
- 2D simulator, 5 scenarios, metrics, baselines B0–B3, full 2D sweep
- Phase 0: MPPI params and speed limit change at runtime in Humble
- Gazebo benchmark package: worlds, maps, tasks, launch, runner, analyzer
- Gazebo validation fixes (DDS, scan topic, sensor skirt, MPPI scaling): valid 2- and 4-robot runs
- **A1** solo feasibility filter: 60 tasks selected, each robot clean solo in 2 runs (`docs/a1_solo_feasibility.md`)

---

## Stage A: Benchmark (Milestone 1), **current**

| # | Task | Depends on | Done when |
|---|---|---|---|
| ~~A1~~ | ✅ Solo feasibility filter → `tasks/selected.yaml` | none | Done 2026-11-30 |
| **A2** | Checkpoint 1 batch (background): default Nav2 (B0), corridor / intersection / aisles × 3–4 robots × the 10 tasks per group in `tasks/selected.yaml` | A1 | Results table with deadlock rate, success, throughput |
| **A3** | **Decision gate:** do real Nav2 robots deadlock often? Yes → continue. No → narrower or denser scenarios, rerun A2 | A2 | Decision written in `docs/` |
| A4 | Tuned Nav2 (B1) in Gazebo: small MPPI weight grid, then the same batch as A2 | A3 | B0 vs B1 table |
| A5 | README + deadlock GIF + results → public GitHub repo | A3 | Repo public |
| A6 | Design note (RFC) on ROS Discourse: evidence + proposed plugin interface | A5 | Posted; maintainer feedback collected |

## Stage B: Rule-based plugin (Milestone 2)

| # | Task | Depends on | Done when |
|---|---|---|---|
| B1 | Core library: B2/B3 as ROS-independent code, used by sim2d; unit tests | none (start after A3) | 2D sweep gives identical numbers through the core library |
| B2 | Jazzy Docker dev container | disk ≥ 5 GB free | Nav2 loopback sim runs inside it |
| B3 | `AgentState.msg` + coordinator node (priority yield) | B1, B2 | Node runs on 2 robots in loopback sim |
| B4 | BT v4 nodes (`WaitForRightOfWay`, `BackOff`) + example BT XML | B3, A6 feedback | Robots yield in Gazebo with unmodified Nav2 |
| B5 | CI: unit + loopback integration tests | B3 | Green CI on every commit |
| B6 | Gazebo results: coordinator vs B0/B1 | B4, A4 | Results table |
| B7 | Robustness: message dropout, latency, robots without the plugin | B6 | Dropout curve plotted |
| B8 | Docs, release v0.1, Discourse announcement | B6, B7 | Released |

## Stage C: Learned policy (Milestone 3)
C1–C3 are GPU work and may run alongside Gazebo batches in Stage A. Nothing else from Stage C starts before A3.

| # | Task | Depends on | Done when |
|---|---|---|---|
| C1 | Oracle headroom check from the existing 2D sweep (best rule per situation vs best single rule) | none | Number in `docs/`; decides how much RL must rely on parameter tuning |
| C2 | Switch the 2D robot to waffle size (r = 0.22, 0.26 m/s); rerun the 2D baselines | none | Updated 2D baseline table |
| C3 | GPU-batched 2D env (PyTorch) matching sim2d | C2 | Same metrics as sim2d on a test set; ≫ 20k agent-steps/s |
| C4 | `marl/spec.py`: obs / action / reward, shared with the plugin | C3, B1 | Used by both env and core library |
| C5 | MAPPO, first runs: 2 robots, corridor | C4 | Learns to beat B0 in 2D |
| C6 | Calibrate 2D against Gazebo logs | C3, A2 | Time-to-goal within ~15 % |
| C7 | Curriculum (2→4→8 robots), randomization, ablations A1–A3 | C5, C6 | Meets exit criteria 1–4 in 2D |
| C8 | ONNX → learned mode in the plugin, fallback to rules | C7, B3 | Runs in Gazebo |
| C9 | Full Gazebo evaluation + paper | C8, B7 | Paper draft |

---

## Parked (explicitly out of scope until v0.1 ships)
- B4 baseline (Shifted Yielding Areas)
- MuJoCo dynamics check
- Costmap layer / MPPI critic / Route Server integrations
- Humble back-port of the plugin
- Lifelong mode in Gazebo (add after A3 only if throughput becomes the focus)
- 8 robots in Gazebo
