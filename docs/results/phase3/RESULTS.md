# Phase 3 results (2026-12-15)

Task and score: `docs/TASK.md` (frozen). Test worlds, 20 000 trips per row, 95% intervals by
bootstrap over worlds. "At 1%" searches the setting on the test worlds so that every driver
has exactly 1% incidents; it is the fair comparison when the chosen settings land at different
incident levels. Raw outputs: the `score_*.txt` and `rules_score.txt` files beside this one.

| Driver | Knows the floor | Learned | Speed (m/s) | Incidents | Speed at 1% | vs A at 1% |
|---|---|---|---|---|---|---|
| A, tuned rules | no | no | 0.864 [0.860, 0.868] | 0.9% [0.7, 1.2] | 0.870 | |
| C, policy, 3 seeds | no | yes | 0.918 (sd 0.005) | 1.1 to 1.2% | 0.887 (sd 0.012) | +2% |
| F0, tuned rules | true grip ahead | no | 1.111 [1.103, 1.119] | 0.8% [0.6, 1.0] | 1.113 | +28% |
| F, policy, 3 seeds | true grip ahead | yes | 1.139 (sd 0.005) | 0.3 to 0.4% | 1.146 (sd 0.005) | +32% |
| B, policy, dry floor only | no | yes | 1.144 | 19.2% | never reaches 1% | |

Harder worlds at the same settings: A 0.798 m/s at 7.8%, C 0.869 at 12.4%, F0 0.959 at 20.3%,
F 0.975 at 3.4 to 5.8%, B 1.019 at 98%.

## What it shows

- **Learning without floor knowledge gains little.** C beats the best rules by about 2% at equal
  safety, which is 1.4 seed standard deviations: small, not clear. C learns a speed cap that the
  caution input controls well, but it is only about 2% slower on trips that cross a slick
  stretch: it barely senses slipperiness. Nine in ten of its incidents are failed protective stops.
- **Knowing the grip ahead is worth about 30%,** with rules (F0, +28%) or learned (F, +32%). The
  learned F is also safer than F0 (0.3% against 0.8% incidents) and almost as fast as the dry
  ceiling (B drives 1.14 to 1.22 m/s but crashes on wet floors).
- So the room for phase 4 (memory: can a robot sense the floor itself?) and phase 5 (a shared map)
  lies between 0.89 and 1.15 m/s.
- Policies transfer worse to Harder worlds than the rules (C 12% incidents against A 8%).

## Limits

- Tyre grip is estimated, and the policies were not run on a real robot.
- C was still improving slowly at 150 million samples.
- One change of training settings was needed (horizon 32 to 128 steps per update); it was chosen on
  validation worlds. See `training_notes.md`.
- C seed 1 was resumed from a checkpoint at 100 million samples.
