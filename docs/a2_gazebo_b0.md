# A2: default Nav2 (B0) in Gazebo, partial batch (2026-11-30)

**Stopped after 13 of 60 episodes, on purpose.** Every episode was a full deadlock, so the
remaining 47 (about 3 h) would only narrow the error bars on "about 100 %", and nothing in the
RL plan depends on that number. The batch can be resumed with
`scripts/gz_batch.sh results/gazebo/a2_b0` (it skips finished episodes); the intersection and
aisles episodes can be run later for the Gazebo demo (R9) if needed.

Setup: the A1-selected tasks (`tasks/selected.yaml`), B0 = Nav2 documented MPPI defaults +
waffle limits, one episode at a time, timeout 90 + 30 N s.

## Result
* **0/13 episodes succeeded; 13/13 deadlocked; 0 of 43 robots reached their goal.** In the
  corridor (1.1 m) the robots meet head-on and stop; Nav2's recoveries never resolve it.
  (Earlier smoke test, intersection with 4 robots: same, all 4 jam at the centre.)
* **Robots also touch.** In 2 of 13 episodes, robots leaving the same start room together
  bumped within the first 5–11 s (overlap of the collision bodies up to 3.9 cm; odometry spikes
  to 0.4–0.6 m/s, above the 0.26 m/s limit, so the physics engine pushed them apart).
* Health: real-time factor 0.99–1.00. The 20–30 missed control cycles per episode happen during
  stalls (recoveries), as in A1. Controller stalls: 13–17 per robot (it stalls, recovers, stalls).

**Contacts** are now measured on the real Gazebo collision bodies (base box 0.265 m + sensor skirt
r = 0.16 m, centred 0.064 m behind the robot origin; `scripts/gz_analyze.py:body_gap`). The
earlier check (robot centres < 0.34 m) was wrong for the waffle: the body sits behind the origin,
so robots facing each other can be closer than that without touching, and robots side by side
can touch while further apart. The "0 collisions" of the earlier Gazebo validation runs used
the old check.

| world | robots | episodes | success | deadlock | robots reached | makespan / ideal (median, successes) | robot time / ideal (median) | contacts | min body gap (m) |
|---|---|---|---|---|---|---|---|---|---|
| corridor_swap_w110 | 3 | 10 | 0/10 (0%–28%) | **10/10** (72%–100%) | 0% | – | 6.09 | 4 | -0.04 |
| corridor_swap_w110 | 4 | 3 | 0/3 (0%–56%) | **3/3** (44%–100%) | 0% | – | 6.94 | 1 | -0.02 |
| **all** | | 13 | 0/13 (0%–23%) | **13/13** (77%–100%) | 0% | | | 5 | |

Per episode:

| episode | success | deadlock | reached | stall events (metric) | time / ideal per robot | ctrl stalls | aborts | missed cycles | RTF |
|---|---|---|---|---|---|---|---|---|---|
| corridor_swap_w110 n3_s0 | 0 | 1 | 0% | 4 | 5.9 6.0 6.7 | [13, 14, 14] | [0, 1, 1] | 22 | 1.00 |
| corridor_swap_w110 n3_s1 | 0 | 1 | 0% | 5 | 5.8 6.9 5.6 | [14, 14, 14] | [1, 1, 1] | 21 | 1.00 |
| corridor_swap_w110 n3_s2 | 0 | 1 | 0% | 4 | 6.3 7.0 5.6 | [13, 14, 14] | [0, 1, 1] | 22 | 1.00 |
| corridor_swap_w110 n3_s3 | 0 | 1 | 0% | 5 | 6.1 6.5 5.4 | [14, 13, 14] | [1, 0, 1] | 23 | 1.00 |
| corridor_swap_w110 n3_s4 | 0 | 1 | 0% | 4 | 6.3 6.0 5.4 | [14, 14, 14] | [1, 1, 1] | 22 | 1.00 |
| corridor_swap_w110 n3_s5 | 0 | 1 | 0% | 5 | 8.3 5.6 6.1 | [14, 14, 14] | [1, 1, 1] | 21 | 1.00 |
| corridor_swap_w110 n3_s6 | 0 | 1 | 0% | 4 | 5.5 5.9 5.8 | [14, 14, 13] | [1, 1, 0] | 19 | 1.00 |
| corridor_swap_w110 n3_s7 | 0 | 1 | 0% | 6 | 6.5 6.2 5.8 | [14, 14, 13] | [1, 1, 1] | 21 | 1.00 |
| corridor_swap_w110 n3_s8 | 0 | 1 | 0% | 6 | 7.1 6.2 6.1 | [14, 14, 14] | [0, 1, 1] | 19 | 1.00 |
| corridor_swap_w110 n3_s9 | 0 | 1 | 0% | 6 | 6.3 6.3 5.7 | [14, 14, 14] | [1, 1, 1] | 21 | 1.00 |
| corridor_swap_w110 n4_s0 | 0 | 1 | 0% | 9 | 7.0 7.0 7.0 6.8 | [16, 16, 16, 17] | [1, 1, 1, 1] | 30 | 0.99 |
| corridor_swap_w110 n4_s1 | 0 | 1 | 0% | 8 | 7.2 6.9 6.5 7.7 | [17, 16, 16, 16] | [1, 1, 1, 1] | 33 | 0.99 |
| corridor_swap_w110 n4_s2 | 0 | 1 | 0% | 7 | 6.8 7.7 6.6 6.5 | [15, 16, 17, 16] | [1, 1, 1, 1] | 31 | 0.99 |

Health: RTF min 0.99, median 1.00; missed control cycles total 305
