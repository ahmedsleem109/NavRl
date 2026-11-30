# R4: first MAPPO run, 2 robots head-on in a 1.1 m corridor (2026-11-30)

GPU env (`navrl/marl/env.py`), waffle, corridor_swap 1.1 m, 2 robots; 256 training tasks
(seeds 1000+), 256 held-out tasks (seeds 5000+). MAPPO, shared actor (local obs), centralized
critic, team reward. 40M agent decisions, 24 min on the RTX 3060 (GPU capped at 78 °C).
Run: `runs/r4_corridor_w110` (not in git). Eval: `scripts/marl_eval.py runs/r4_corridor_w110`.

| policy | success | makespan |
|---|---|---|
| always proceed (B0 behaviour) | 0 % | – |
| scripted: robot 1 yields until robot 0 arrives | 100 % | 56.3 s |
| **MAPPO, sampled actions, held-out tasks** | **99.0 %** | **48.1 s** |
| MAPPO, greedy (argmax), held-out tasks | 81 % | 46.2 s |
| MAPPO, greedy, training tasks | 77 % | 46.7 s |

* The learned policy beats the scripted yield by ~15 % in makespan: instead of waiting in the
  corridor, the loser briefly backs off (8 % of actions) to let the other through.
* **Greedy fails because of symmetry, not overfitting** (greedy is worse on training tasks than
  on held-out ones). Two robots with the same deterministic policy in a mirrored meeting choose the
  same action. Sampling breaks the tie, a standard decentralized mechanism. Alternative to test
  (R7 ablation): a per-robot priority token in the observation (like B2's robot-ID priority), which
  allows deterministic conventions.
* Learning curve: held-out success 0 % until 13M steps, 92 % at 26M, then 80–90 % greedy.
* Comparison with B2/B3 is in sim2d (R6), not here.
