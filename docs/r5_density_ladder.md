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
