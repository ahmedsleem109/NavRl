# R6: one policy, mixed training, tested on an unseen warehouse

**Training (`runs/r6_mix`):** one shared policy, 200M agent steps (38 min on an RTX 4090, Runpod).
- Layouts: corridor_swap, intersection, warehouse_aisles.
- Widths 1.1 / 1.4 / 1.8 m; 4 / 6 / 8 robots; 64 tasks per combination (27 combinations).
- Multi-vendor conditions: mixed fleet (burger / waffle / delivery), 15 % plain-Nav2 robots
  (never cooperate, send no messages), up to 30 % message loss.
- Warm start: `runs/r5b_corridor_n4_mv`.
- Held-out success on the training layout types: best 92 %.

**Test:** the `warehouse` layout (parking, two rack banks with 6 aisles each, packing room with
2 doorways). It was never seen in training.
- Widths 1.1 / 1.2 / 1.4 m; 128 held-out tasks (seeds 5000+) per cell.
- Same multi-vendor conditions; sampled actions.
- Command: `scripts/eval_unseen.py runs/r6_mix --scenario warehouse --widths 1.1 1.2 1.4 --robots 4 8`
- Raw results: `runs/r6_mix/unseen_warehouse.jsonl`.

Success = all robots reached their goal within the time limit.

| width (m) | robots | learned | always proceed | strict order + make way | learned robots reached | learned makespan (s) |
|---|---|---|---|---|---|---|
| 1.1 | 4 | **96%** | 81% | 77% | 99% | 69 |
| 1.1 | 8 | **87%** | 50% | 32% | 97% | 106 |
| 1.2 | 4 | **96%** | 80% | 77% | 99% | 71 |
| 1.2 | 8 | **88%** | 52% | 32% | 97% | 107 |
| 1.4 | 4 | **96%** | 81% | 70% | 99% | 76 |
| 1.4 | 8 | **89%** | 48% | 28% | 97% | 108 |

No contacts under any method.

## Reading

- **It generalises.** On a layout it never trained on, the policy beats both rules in every
  cell.
  - At 8 robots: learned 87–89 % against at most 52 % for the best rule, which is a gap of
    about 37 points.
  - At 4 robots: 96 % against at most 81 %.
- **Against the bar** ("at 8 robots, ≥90 % where the best rule ≤ 50 %"):
  - The rule side holds: the best rule scores 48–52 %.
  - The learned side is 1–3 points short of 90 %.
  - With 128 tasks per cell, the 95 % interval around 88 % is about 81–93 %, so 90 % is
    neither reached nor ruled out.
  - Next: add the warehouse to the training mix and report the score gap, as planned.
- **The strict-order rule** uses global knowledge of who has arrived. It does worse than
  "always proceed" here because plain-Nav2 robots and mixed speeds break the queue.
- **Makespan.** When it succeeds, the learned policy is about 20 % slower than "always proceed"
  at 8 robots (106 vs 89 s). It is far faster than strict order (about 266 s).
