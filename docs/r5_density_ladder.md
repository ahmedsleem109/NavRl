# R5: density ladder (corridor_swap, width 1.1 m, waffle)

Fixed plan step 1: 4 -> 8 robots in the corridor, then intersection / aisles.

## Rules in sim2d (20 seeds each, `results/baselines_2d_waffle`)

| robots | B0 | B1 | B2 | B2t | B3 | B3t |
|---|---|---|---|---|---|---|
| 4 | 5 % | 20 % | **50 %** | 30 % | 35 % | 40 % |
| 8 | 0 % | 0 % | 0 % | 0 % | 0 % | 0 % |

At 8 robots every rule deadlocks in all 20 episodes.

## Learned policy (GPU env, held-out tasks seed0 = 5000, one episode per env)

| robots | run | always proceed | sequential rule | learned, greedy | **learned, sampled** | makespan |
|---|---|---|---|---|---|---|
| 4 | `runs/r5_corridor_n4_w110_v2` (60M steps) | 0 % | 28.9 % | 62.2 % | **73.6 %** | 110.6 s |
| 8 | `runs/r5_corridor_n8_w110` (120M steps, warm start from 4) | | | | running | |

Caveats:
* Learned and rule numbers come from different task seeds and simulators (GPU env vs sim2d,
  same maps, planner and dynamics model). Plan step 2 runs the policy inside sim2d on identical
  seeds.
* The 4-robot run peaked at about 94 % training success near update 100, then slipped to 75–80 %.
  From the 8-robot run onwards: linear learning-rate decay, sampled-action eval during training
  (as deployed), and `agent_best.pt` kept by held-out success.

## 8 robots: why the first run failed, and the fix (2026-11-30)

`runs/r5_corridor_n8_w110` (3 actions, warm start from 4 robots) was stopped at 52M of 120M steps:
0 % success **and 0 robots reached**. Diagnosis in the GPU env:
* Only robot 0 moving, the other 7 yielding in place: robot 0 reaches its goal only ~55 % of the time.
  Robots waiting in place block doorways and goal spots; none of go / yield / back-off-along-route
  clears them.
* With a pull-over action (sequential order + make way), 87 % of the remaining stuck cases are
  blocked by a robot **parked at its goal** (it never moves again).

Fix (`make_way=True`): 4th action MAKE_WAY (drive to a nearby free spot off every neighbour's
planned route, as B2's pull-over), and parked cooperative robots stay under policy control (hold /
make way / return to the spot; reaching the goal stays latched). Parked plain-Nav2 robots stay frozen.

Scripted bound: strict ID order + make way + parked robots make way when a travelling robot is
within 1.5 m. This uses **global** knowledge (everyone's arrival), so it is not deployable
decentralized; it shows the tasks are solvable and what simple rules can reach. 128 held-out tasks:

| 8 robots, corridor 1.1 m | success | robots reached | makespan |
|---|---|---|---|
| homogeneous waffles | 95 % | 98 % | 292 s |
| mixed fleet (burger / waffle / delivery) | 37 % | 86 % | 288 s |
| 25 % plain-Nav2 robots | 17 % | 21 % | 279 s |
| both | 23 % | 31 % | 284 s |
(4 homogeneous robots: 100 %, 144 s.)

So simple rules work for uniform cooperative fleets once robots can pull over; they break under the
multi-vendor conditions (one-at-a-time is too slow for mixed speeds; plain-Nav2 robots don't make
way). The sim2d rule results at 8 robots need the same check: do parked robots freeze there too?

Next run: `runs/r5b_corridor_n4_mv`: 4 robots, make_way, mixed fleet, p_uncoop 0.15, msg_loss up
to 0.3, 60M steps; then warm start to 8.
