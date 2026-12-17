# Phase 5, step 1: hindsight sensor, map, quality of the map (2026-12-16)

Code: `crates/task/src/shared_map.rs` (tests `crates/task/tests/shared_map.rs`, `crates/train/tests/mapped.rs`),
`crates/train/src/sensor.rs` (`train_hindsight`), examples `train_hindsight`, `eval_hindsight`, `map_quality`.
Data: 2300 robots x 3000 steps of D1..D3 (c = 0.65 and c drawn per trip) and of C and A (Split::Train), 400 robots of D on
validation worlds. Numbers: `runs/phase5/` (eval_hindsight.txt, fit_*.txt, quality_*.txt).

## Hindsight sensor
MLP 273 - 64 - 64 - 1 on every second reading of the 41 readings from 2 s before to 2 s after the moment (odometry,
wheels, currents, previous action), output the logit of "soft-rubber grip under the robot below 0.3". Validation drives of D
(394 000 moments, 3.75% slippery), against the live sensor of D (P(slippery) output):

| | hindsight | live |
|---|---|---|
| log loss | 0.0501 | 0.0658 |
| slippery moments found (P > 0.5) | 69% | 53% |
| false alarms on dry floor | 0.9% | 0.8% |
| steady straight driving: found | 65% | 46% |
| protective stop: found | 83% | 71% |

A larger net (128 units) overfits (held-out loss 0.0486 against 0.0453), so 64 is used.
**Evidence.** A report is `logit(P) - logit(base rate 0.0358)`. A "situation" net on odometry and commands alone, to subtract
the log-odds of "knowing nothing in this driving situation", was tried and is worse (skill 0.15 against 0.41 on training worlds,
`fit_grid_train_situation_net.txt`): odometry alone already says much about slip, so the subtraction removes real information.
Not used (a deviation from the wording of the specification); the constant base rate is used.

## Map and fusion
Cells of 0.25 m per sharing group; a report goes to the cells within 2 cells with a Gaussian weight (sigma 0.25 m); evidence of
one robot to one cell within 3 s counts once (the largest); sum of evidence and of its size per cell, both fading with time
constant tau. Dirt as specified: 3 cm, delay 0.2 to 1 s (uniform), 5% lost. A report is made every 0.3 s per robot at the place
passed 2 s earlier, so it reaches the map 2.2 to 3 s after the robot was there. Fitted on training worlds (64 worlds, 4500 steps =
450 s, driven by D2 at c = 0.685, groups of 10, 12 points of the route ahead every fifth step; about 200 variants, score = share of the
log loss of the best constant that is removed, over the part after 200 s):
sum fusion (clipped to +-5), tau 60 s, sigma 0.25 m, gain 1.5, prior 0.12. Best of other variants: max-fusion 0.43, latest-wins 0.40,
sum without clip 0.15 to -0.6 (a dry reading adds up from every pass and then outweighs a new mop).

## Quality (validation worlds, groups of 10 unless said; the part after 200 s; 12 route points ahead of every robot)
| | skill | slippery points flagged (P > 0.5) | false alarms | slippery stretches flagged when they come into view (5 m) |
|---|---|---|---|---|
| chosen fusion (sum) | 0.50 | 61% | 1.1% | 43% |
| tau 200 | 0.48 | 67% | 1.4% | 46% |
| max | 0.45 | 65% | 1.8% | 49% |
| no fade | 0.41 | 68% | 1.6% | 47% |
| latest | 0.36 | 51% | 1.3% | 34% |
| no spread | 0.21 | 50% | 1.2% | 36% |
Sharing: group of 1 / 2 / 5 / 10: skill 0.12 / 0.24 / 0.41 / 0.50 (training worlds 0.09 / 0.23 / 0.40 / 0.48), flagged 15 / 28 / 49 / 61%.
Calibration (validation, settled, chosen): predicted 0.004 true 0.009; 0.032 / 0.026; 0.073 / 0.040; 0.14 / 0.12; 0.45 / 0.51; 0.79 / 0.72; 0.93 / 0.85.
Over all steps (map empty at the start) the skill is 0.46 against 0.50 after 200 s.

## Cost
Training throughput with the map (4M samples, 2560 robots, 16 threads): rollout 4.39 s per iteration against 3.96 s for D
(+11%, about 1.3 us per robot step). Memory: about 0.5 MB of per-robot pass records and 0.07 MB per map per world (256 worlds: 0.2 GB).

## Choices and deviations
- Position of a report: true position at the moment plus 3 cm Gaussian (the specification's position error).
- A robot replaced after an incident loses the reports it has not yet made (new body); its group's map continues (also for a
  group of one, E-own). Same in training and in the test.
- Constant base rate instead of a situation-dependent one (see above).
