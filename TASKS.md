# Task list

**The gap (fixed 2026-11-30, framing locked 2026-11-30, do not re-plan): decentralized right-of-way
for robots from different vendors sharing narrow spaces with no central coordinator, where every
hand-made rule breaks down.**
* Who has it: hospitals, airports, factories running delivery / cleaning robots from several
  vendors. A single-vendor warehouse is *not* the target (its central fleet manager solves it).
  Open-RMF exists because of this; its traffic negotiation is slow / fails in tight spaces and its
  Interoperability SIG asked for a local "safety bubble" layer (no code exists).
* Narrow corridors / intersections / aisles are the test bench: where the problem is hardest.
* Evidence: default Nav2 deadlocks 13/13 in Gazebo; in 2D (waffle, corridor 1.1 m) the best rule
  gets 50 % at 4 robots and **every rule gets 0 % at 8 robots** (20 seeds each).
* Not closed by prior work: learned yielding for small homogeneous teams (ReCoDe); hybrids that
  fall back to a central planner (RL-MAPF); learned priorities with a central server (MIT RL-RH-PP).
* **Multi-vendor conditions (part of "solved", not extras):**
  - mixed fleet: sizes and speeds differ in one scene (burger / waffle / delivery types)
  - non-cooperative robots: some are plain Nav2 (no messages, don't yield); ours must cope
  - message loss: neighbours' messages drop at random
* **Solved =** at 8 robots in narrow corridors / intersections / aisles, under the multi-vendor
  conditions: >= 90 % success where the best rule gets <= 50 %; never worse than the best rule
  elsewhere; holds on unseen layouts and widths. Evaluated in sim2d vs B0-B3 on identical seeds,
  then confirmed in Gazebo/Nav2 (transfer evidence).
* **Stop condition:** no clear win over the best rule at 8 robots within a fixed training budget ->
  MARL is not worth it for this gap; report that.

**Fixed plan:** (1) density ladder: 4 → 8 robots corridor → 8 robots intersection / aisles,
then the same ladder under the multi-vendor conditions (mixed fleet, non-cooperative robots,
message loss); (2) fair comparison in sim2d vs B2/B3 on identical seeds (sim2d gets per-robot
specs and plain-Nav2 robots for this); (3) if closed: unseen layouts, ablations, paper.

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

## Status 2026-12-01 (open-source release track)
- ✅ R9 Gazebo/Nav2 transfer, 4 robots, corridor 1.1 m: learned + Nav2 9/10 vs plain Nav2 0/10 (`docs/r9_table.md`); 3D video `docs/media/gazebo_demo.mp4`
- ✅ R6 generalisation: one policy (corridors, intersections, aisles) on the unseen warehouse: 87-89 % at 8 robots vs best rule <= 52 % (`docs/r6_generalisation.md`)
- ✅ R7-gap: warehouse added to training changes nothing (-1.0..+1.6 pts): no generalisation gap; the 8-robot shortfall to 90 % is not about layout (`docs/r7_warehouse_in_training.md`)
- ⏳ Gazebo 8 robots, unseen warehouse (seeds 6000+), learned (mixed_v1) vs plain Nav2: batch `results/gazebo/r10_wh8`
- ⏳ Open-RMF comparison: code written, needs `sudo apt install` of the Open-RMF packages (`docs/openrmf_comparison.md`)
- ✅ Release prep: Apache-2.0, README, pretrained policies, Dockerfile, CI (not yet published)
- Next: diagnose the 8-robot failures by cause (plain-Nav2 robots / timeouts / jams) before more training

---

## Stage R: Learned policy (the project)

| # | Task | Depends on | Done when |
|---|---|---|---|
| **R1** | Robot size: switch 2D to the waffle (r = 0.22, 0.26 m/s, 1.82 rad/s), scale widths; rerun the 2D baselines | none | Updated 2D baseline table; "no single rule wins" checked at waffle size |
| R2 | GPU-batched 2D env (PyTorch): same dynamics, maps, planner paths and metrics as sim2d | R1 | Same metrics as sim2d on a fixed test set (scripted actions); ≥ 50k agent-steps/s |
| R3 | Problem spec `marl/spec.py`: local observation, action (go / yield / back off + aggressiveness on a path follower), reward | R2 | Env runs random and rule policies through the spec |
| ~~R4~~ | ✅ first cut: MAPPO, 2 robots, corridor 1.1 m: 99 % held-out (B0 0 %), 15 % faster than scripted yield (`docs/r4_first_mappo.md`) | R3 | vs B2 in sim2d: in R6 |
| R5 | Curriculum 2 → 4 → 8 robots, widths, scenarios; domain randomization (`docs/r5_density_ladder.md`: 4 robots 74 % vs best rule 50 %; 8 robots running) | R4 | Trains stably on the full mix |
| R5b | Multi-vendor conditions in the GPU env: ✅ mixed fleet (`--fleet`), plain-Nav2 robots (`--p-uncoop`), message loss (`--msg-loss`). Train the ladder with them | R5 | Policy under all three ≥ homogeneous policy − 5 points; rules re-measured under the same conditions |
| R5c | sim2d: per-robot specs + plain-Nav2 robots + policy bridge (run the trained actor in sim2d) | R5b | Rules and policy on identical seeds and conditions |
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
