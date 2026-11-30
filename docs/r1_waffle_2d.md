# R1: 2D at waffle size (2026-11-30)

The 2D robot now matches the Gazebo robot: `ROBOTS["waffle"]` in `navrl/sim2d/controller.py`
(r = 0.22 m circumscribed, vx ±0.26 m/s, wz 1.82 rad/s, as in the Gazebo B0 params).
All scripts take `--robot {burger,waffle}`; burger stays the default so earlier results reproduce.

## Size-dependent settings
| setting | burger | waffle | how |
|---|---|---|---|
| intersection end rooms | 1.6 m | 2.0 m | 1.6 m fits 8 burgers but not 8 waffles (placement failed in 14–20/20 seeds); 2.0 m fits all. Gazebo worlds (≤ 4 robots) keep 1.6 m |
| B2 `off_path` | 0.40 m | 0.63 m | 2 r + 0.19 |
| B2/B3 `pass_width` | 1.1 m | 1.8 m | calibration below |
| B1 params | tuned | re-tuned | `scripts/tune_b1.py --robot waffle` (pending) |

## Task sampling for the waffle
Goals keep 0.98 m (4 r + 0.1) from every start, not only from other goals; rooms are enlarged so 8
waffles fit (corridor rooms 3.0 × 4.5 m, intersection end rooms 2.8 m, aisle cross-aisles 1.6 m).
Before this, 80 % of 4-robot corridor tasks had a goal within 0.5 m of another robot's start,
which made them near-unsolvable (the first 4-robot MAPPO run trained on those: 0 % success).
The calibration below was re-run on the corrected tasks: same numbers within noise (1.1 m: 0.3 → 0.5).

## Pass-width calibration (B0, 2 robots head-on, corridor, 30 seeds)
| width (m) | 1.1 | 1.2 | 1.3 | 1.4 | 1.6 | 1.8 | 2.0 | 2.2 |
|---|---|---|---|---|---|---|---|---|
| success | 0.3 | 0.6 | 0.6 | 0.7 | 0.7 | 0.9 | 0.9 | 0.9 |

(0.9 and 1.0 m: 0/10.) Success levels off at 0.9 from 1.8 m, so `pass_width` = 1.8 m (same
criterion as the burger's 1.1 m). **The remaining 10 % never goes away with width**: alone, the
robot succeeds in 30/30 seeds; the pair failures at 2.2 m are symmetric head-on deadlocks on the
corridor centre line (each planner ignores the other robot and keeps pulling it back to the centre).
This is the same failure as Gazebo at 1.4 m: a local-planner pathology, not a width problem.

## Baseline sweep at waffle size
_Pending (runs after the Gazebo A2 batch frees the CPU):_ 4 scenarios × widths {0.9, 1.1, 1.4, 1.8}
× {4, 8} robots × 10 seeds × B0, B1, B2, B3, B2t, B3t.
