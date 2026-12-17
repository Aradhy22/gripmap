# Phase 5, step 2: E* and the checkpoint rule (2026-12-16)

E* = driver D's inputs plus the map written from the true grip of the cells within 0.5 m of every robot of its group at every
step (no delay, loss or position error; fades with the same time constant, 60 s). Trained like E: random sharing groups of 1, 2, 5, 10
per hall, 150M samples, seed 1 (`runs/phase5/estar1.policy`, 2409 s).

Validation worlds, speed at 1% incidents (`runs/phase5/val_*.txt`):

| Driver | speed at 1% (m/s) |
|---|---|
| D1 / D2 / D3 (phase 4) | 1.067 / 1.045 / 1.044 (mean 1.052) |
| **E\*** (groups of 10) | **1.131** at c = 0, 0.92% incidents (the curve does not reach 1%, so this is a lower bound) |

E* is 0.079 m/s above D, more than the 0.02 of the rule. **Checkpoint passed: a map can help in this task** (as far as the
true grip of visited places goes), so E is trained with seeds 1 to 3 and A+ is tuned (step 3). The difference between D (0.07 below F on test) and E*
means that a perfect map of the visited places closes most of the gap between D and F.
