# 2D baseline results (B0–B3t), 2026-11-29

4 scenarios × widths {0.5, 0.6, 0.8} × {4, 8} robots × 10 seeds × 6 methods = 1,440 episodes
(`results/baselines_2d/`). Zero collisions for every method.

* B0 default Nav2 · B1 tuned params · B2 priority yield · B3 virtual traffic lights
* B2t / B3t = B2 / B3 running on the B1 params

## Key findings
1. **No single rule wins.** In narrow passages (0.5–0.6 m) B2t is best (4 robots: corridor success
   0.8–0.9 vs 0.0–0.1 for B1). At 0.8 m, B1 (no coordination) is best and coordination
   over-yields (8-robot lifelong throughput: B1 894 goals/h, B2t 625).
   → The right behaviour depends on width and density. **This is the case for an adaptive
   (learned) policy**: matching the best rule in every regime is already a result.
2. **8 robots break every baseline** in corridor / intersection / lifelong (deadlock rate 0.5–1.0).
3. B3 is mostly below B2t. It fails completely at the 0.8 m intersection (see fix below).
4. Parameter tuning alone (B0 → B1) is a large gain, so the parameter half of the action space matters.

## B3 junction flaw (fixed after this sweep)
At 0.8 m the junction centre is wider than the threshold, so it was not part of any zone, and the
four arms became separate zones. Robots from different arms were granted at the same time and
met in the centre. Fix: zones whose padded regions touch are merged.
