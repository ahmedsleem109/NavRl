# Phase 1a results: 2D baseline pre-check (go/no-go)

Sweep: 5 scenarios × widths {0.5, 0.6, 0.8} m × {2, 4, 8} robots × {B0, B2} × 10 seeds
(900 episodes, `scripts/run_2d_baselines.py`, raw data in `results/phase1a/`).
Robot: TurtleBot3 burger (r = 0.105 m, 0.22 m/s). Zero collisions in all 900 episodes.

Deadlock = a stall (no geodesic progress for 20 s while within 1 m of another robot) that
never resolves or lasts ≥ 60 s.

## Deadlock rate at 4 robots

| scenario | width | B0 | B2 |
|---|---|---|---|
| corridor_swap | 0.5 / 0.6 / 0.8 | 1.0 / 1.0 / 1.0 | 1.0 / 0.7 / 1.0 |
| doorway | 0.5 / 0.6 / 0.8 | 0.3 / 0.3 / 0.0 | 0.0 / 0.0 / 0.0 |
| intersection | 0.5 / 0.6 / 0.8 | 1.0 / 0.7 / 0.7 | 0.6 / 0.5 / 0.6 |
| warehouse_aisles | 0.5 / 0.6 / 0.8 | 0.9 / 0.7 / 0.4 | 0.4 / 0.1 / 0.3 |
| lifelong | 0.5 / 0.6 / 0.8 | 1.0 / 1.0 / 0.5 | 0.8 / 0.8 / 0.9 |

## Verdict: GO, with caveats

* B2 is far above the ~2% no-go threshold at 4 robots in the corridor, intersection and
  lifelong scenarios. At 8 robots it fails almost everywhere.
* B2 clearly helps in narrow passages: aisles (w = 0.6, 4 robots) succeed 0.4 → 0.9, and
  lifelong throughput is 176 → 257 goals/h.
* The doorway is too easy (B2 gets 0% deadlocks at 4 robots). Keep it only for 8 robots, or make it harder.

## Before B2 counts as a *strong* baseline (otherwise reviewers will reject it)

1. **Calibrate B2's notion of "narrow" to the controller.** At w = 0.8 the corridor is
   geometrically passable, so B2 does not intervene, but the local controller cannot pass
   head-on (B0/B2 4-robot success 0.6/0.0). Make `pass_width` a tunable and sweep it.
2. **Platooning.** Let same-direction followers go through with the committed leader.
   B2 currently serializes, which is the main cause of 4-robot corridor failures.
3. **B1.** Grid-search the controller params (PathFollow, PathAlign, Obstacles, collision_margin).
4. Report waits of ≥ 60 s separately from true unresolved deadlocks (both are in `episodes.csv`).
