# Task list

**The gap (fixed 2026-11-30, do not re-plan): decentralized coordination for dense robot traffic in
narrow shared spaces, where every hand-made rule breaks down.**
* Evidence: default Nav2 deadlocks 13/13 in Gazebo; in 2D at 8 robots the *best* rule gets 0–50 %
  (corridor) and 10–70 % (intersection), and switching between rules can't fix it (oracle +7 points).
  Open-RMF's Interoperability SIG asked for this local layer (no code exists).
* Not closed by prior work: learned yielding for small teams (ReCoDe); hybrids that fall back to a
  central planner (RL-MAPF); learned priorities with a central server (MIT RL-RH-PP).
* **Solved =** at 8 robots in narrow corridors / intersections / aisles: ≥ 90 % success where the best
  rule gets ≤ 50 %; never worse than the best rule elsewhere; holds on unseen layouts and widths.
  Evaluated in sim2d vs B0–B3 on identical seeds, then confirmed in Gazebo/Nav2 (transfer evidence).
* **Stop condition:** no clear win over the best rule at 8 robots within a fixed training budget →
  MARL is not worth it for this gap; report that.

**Fixed plan:** (1) density ladder: 4 → 8 robots corridor → 8 robots intersection / aisles;
(2) fair comparison in sim2d vs B2/B3 on identical seeds; (3) if closed: unseen layouts, message-loss
robustness, ablations, paper.

One list, in order. **Rule: one active task at a time, plus at most one background run.**
Each task has a **Done when** line. If a task isn't on this list, it's not in scope (see "Later").

---

## ✅ Done
- 2D simulator, 5 scenarios, metrics, rule baselines B0–B3, full 2D sweep: no single rule wins
  (priority yield best in narrow passages, plain tuning best at 0.8 m; 8 robots break all rules)
- Gazebo benchmark: worlds, launch, runner; validation fixes; default Nav2 deadlocks at every
  head-on / intersection meeting
- A1 solo feasibility filter: 60 Gazebo tasks, each robot clean solo (`docs/a1_solo_feasibility.md`)

- A2 (partial, stopped on purpose): default Nav2 in Gazebo, 13/13 episodes deadlocked, 0/43 robots
  reached the goal (`docs/a2_gazebo_b0.md`). Resumable for the Gazebo demo (R9) if needed.

---

## Stage R: Learned policy (the project)

| # | Task | Depends on | Done when |
|---|---|---|---|
| **R1** | Robot size: switch 2D to the waffle (r = 0.22, 0.26 m/s, 1.82 rad/s), scale widths; rerun the 2D baselines | none | Updated 2D baseline table; "no single rule wins" checked at waffle size |
| R2 | GPU-batched 2D env (PyTorch): same dynamics, maps, planner paths and metrics as sim2d | R1 | Same metrics as sim2d on a fixed test set (scripted actions); ≥ 50k agent-steps/s |
| R3 | Problem spec `marl/spec.py`: local observation, action (go / yield / back off + aggressiveness on a path follower), reward | R2 | Env runs random and rule policies through the spec |
| ~~R4~~ | ✅ first cut: MAPPO, 2 robots, corridor 1.1 m: 99 % held-out (B0 0 %), 15 % faster than scripted yield (`docs/r4_first_mappo.md`) | R3 | vs B2 in sim2d: in R6 |
| R5 | Curriculum 2 → 4 → 8 robots, widths, scenarios; domain randomization | R4 | Trains stably on the full mix |
| R6 | Evaluation in 2D vs B0–B3, every regime, + unseen layouts | R5 | Table: learned ≥ best rule per regime (or an honest gap analysis) |
| R7 | Ablations: observation range, communication on/off, parameter vs discrete action | R6 | Ablation table |
| R8 | Paper draft (2D results) | R6, R7 | Draft |

## Later (optional, after R6)
| # | Task |
|---|---|
| R9 | Gazebo/Nav2 demo: run the trained policy on the A1 tasks (ONNX, speed limit / pause via the BT) vs A2 numbers |
| — | Calibrate 2D against Gazebo logs (time-to-goal within ~15 %) |
| — | Nav2 plugin (core library, Jazzy container, BT v4 nodes, CI), RFC on ROS Discourse, B1 tuning in Gazebo |
| — | B4 baseline (Shifted Yielding Areas), lifelong mode in Gazebo, 8 robots in Gazebo, MuJoCo check |
