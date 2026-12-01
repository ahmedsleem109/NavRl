# R7: does training on the warehouse close the gap?

**Question:** R6's policy had never seen the warehouse and reached 87–89 % at 8 robots there, just
under the 90 % bar. Is the shortfall a generalisation gap, i.e. would training on the warehouse
fix it?

**Run `runs/r7_mix_wh`:**
- Same as R6 plus `warehouse` in the training mix: 4 layouts × widths 1.1 / 1.4 / 1.8 m ×
  4 / 6 / 8 robots, 64 tasks each.
- Same multi-vendor conditions: mixed fleet, 15 % plain-Nav2 robots, ≤ 30 % message loss.
- 150M further steps, warm-started from R6's best (RTX 4090, Runpod).
- Best checkpoint-selection score: 92.8 %.

**Test:**
- Both policies on the *same* 128 fresh warehouse tasks per cell, seeds 6000+.
- These seeds are used neither in training (1000+) nor in checkpoint selection (5000+).
- Results: `runs/r7_mix_wh/warehouse_s6000.jsonl`.

| width | robots | R6, warehouse unseen | R7, warehouse in training | gap | always proceed | strict order + make way |
|---|---|---|---|---|---|---|
| 1.1 | 4 | 95.9% | 96.5% | +0.6 pts | 80.7% | 70.9% |
| 1.1 | 8 | 86.7% | 85.7% | -1.0 pts | 42.2% | 35.0% |
| 1.2 | 4 | 95.5% | 97.1% | +1.6 pts | 82.2% | 70.7% |
| 1.2 | 8 | 89.6% | 88.9% | -0.8 pts | 52.1% | 35.2% |
| 1.4 | 4 | 95.5% | 96.3% | +0.8 pts | 77.9% | 69.5% |
| 1.4 | 8 | 87.1% | 88.1% | +1.0 pts | 46.5% | 27.7% |

With 128 tasks per cell, ±1–2 points is noise (the 95 % interval is about ±6 points).

## Reading

- **There is no generalisation gap.** Training on the warehouse changes success by −1.0 to
  +1.6 points, all within noise. The policy trained only on corridors, intersections and aisles
  already does as well on the full warehouse as one trained on it. This is the strongest form of
  the generalisation result.
- **The 8-robot shortfall (86–90 %) is therefore not about layout.** More layout data doesn't
  help, so the remaining ~11 % of failures come from something the layouts don't change. Likely
  candidates are the multi-vendor conditions themselves:
  - plain-Nav2 robots that never yield, blocking a passage;
  - mixed speeds (slow robots timing out);
  - message loss.
  The next step is to break failures down by cause (number of plain-Nav2 robots, timeouts vs
  jams) before training more.
- **The rule baselines** stay at 42–52 % (always proceed) and 28–35 % (strict order) at
  8 robots, so the margin over the best rule is 37–44 points everywhere.
