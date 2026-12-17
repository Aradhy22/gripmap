# Phase 5 results (2026-12-17): does a shared map help?

Specification `docs/SHARED_MAP.md`; map and sensor: `CHECKPOINT1.md`, E*: `CHECKPOINT2.md`. Same frozen task as before. Test worlds
(64 worlds from index 100 000, 10 robots each), 20 000 trips per run, 3 seeds per policy driver (60 000 trips), all drivers on the same worlds.
Settings chosen on validation worlds only. Intervals: 95%, bootstrap over seeds and worlds; differences paired by world and seed.
Numbers: `runs/phase5/compare_*.txt`, `runs/phase5/scores/*.tsv`. Commands: `runs/phase5/run_step4.sh`, `run_step5.sh`, `run_firstmetre.sh`, `run_compare.sh`.

## The claim
**E is faster than E-own at 1% incidents: the claim holds by the rule of the specification.** (E = groups of 10 reporting; E-own = same policy, group of 1.)

| Comparison (m/s) | difference | 95% interval |
|---|---|---|
| E minus E-own, equal 1% incidents on test | +0.041 | [+0.030, +0.059] |
| E minus E-own, equal 1.5% | +0.035 | [+0.028, +0.040] |
| E minus E-own, validation-chosen setting | +0.051 | [+0.045, +0.058] |
| E minus D, equal 1% | +0.025 | [+0.015, +0.032] |
| E minus D, equal 1.5% | +0.021 | [+0.011, +0.027] |
| E minus D, validation-chosen setting | +0.054 | [+0.040, +0.066] |
| E-own minus D, equal 1% | **-0.016** | [-0.027, -0.007] |
| E-own minus D, equal 1.5% | -0.013 | [-0.017, -0.009] |
| E-own minus D, validation-chosen | +0.002 | [-0.018, +0.021] |

The interval of the main difference lies above zero, so no further seeds were needed. **Part of E minus E-own is not sharing:** the policy that serves E and E-own
is trained with random groups, and with only its own map it is slower than D (-0.016 at equal 1%). Against D (no map at all) the gain from sharing
is +0.025 m/s at equal 1%, +0.054 at the validation-chosen setting (there E has 1.06% incidents and D 0.79%, so the equal-incident row is the fair one). Sharing helps, and
what a map brings in total (E minus D) is 2.3% at equal 1% (5% at the chosen setting), much less than the 0.07 gap D to F. Equal-incident speeds
are measured with the setting searched on the test worlds themselves (`TASK.md` provides for this comparison when test incidents differ). The conclusion does not depend on that:
with settings chosen on validation worlds only, the interval of E minus E-own also lies above zero.

## Table (test, 3 seeds unless one run; speed m/s [interval], incidents)
| Driver | validation-chosen setting | equal 1% | equal 1.5% |
|---|---|---|---|
| A (rules, no floor knowledge) | 0.864 [0.861, 0.866], 0.93% | 0.870 [0.867, 0.872] | 0.903 [0.900, 0.905] |
| A+ (rules + shared map, 1 tuning) | 0.946 [0.941, 0.950], 0.74% | 0.970 [0.965, 0.974] | 1.039 [1.033, 1.044] |
| C | 0.919 [0.913, 0.925], 1.13% | 0.885 [0.874, 0.902] | 0.944 [0.940, 0.948] |
| D | 1.048 [1.037, 1.063], 0.79% | 1.072 [1.063, 1.085] | 1.092 [1.085, 1.102] |
| E-own (E, group 1) | 1.050 [1.041, 1.062], 0.89% | 1.056 [1.038, 1.071] | 1.079 [1.072, 1.086] |
| E, group 2 | 1.067 [1.058, 1.075], 1.00% | 1.062 [1.056, 1.068] | 1.092 [1.084, 1.099] |
| E, group 5 | 1.088 [1.079, 1.097], 1.00% | 1.083 [1.077, 1.090] | 1.104 [1.098, 1.111] |
| **E, group 10** | **1.102 [1.094, 1.109], 1.06%** | **1.097 [1.091, 1.102]** | **1.113 [1.109, 1.118]** |
| E* (1 seed, group 10) | 1.127 [1.122, 1.132], 0.91% | 1.128 [1.123, 1.132] | 1.127 (same run) |
| F | 1.139 [1.133, 1.146], 0.32% | 1.139 (same run) | 1.139 (same run) |

Notes. (1) **E\* and F did not reach 1%**: even at the lowest caution (c = 0) they have 0.91% and 0.32%. Their numbers are speeds reached at the end of the knob, not an
exact ceiling at 1%: E* validation 1.131 at c = 0 (0.92%), test 1.127; F's speed at 1% would be higher than 1.139 with a bolder knob range (phase 4 reported 1.146 for F). (2) The C and D rows
at "equal" use the setting searched on the test worlds. (3) A+ is bracketed and tuned with the same budget as A and F0 (`tune_aplus.txt`, 0.957 m/s on selection worlds,
0.959 at 0.82% on fresh validation worlds). A+ gains +0.10 m/s over A at equal 1%, but E is 0.13 above A+: learning is needed on top of the map.
Sharing in numbers: group 1 / 2 / 5 / 10 at equal 1%: 1.056 / 1.062 / 1.083 / 1.097; the second robot helps little at 1% (+0.006, interval contains zero), the
step from 2 to 5 brings +0.021 [+0.017, +0.029] (0.007 per added robot) and the step from 5 to 10 another +0.014 [+0.009, +0.021] (0.003 per added robot). So, as
expected, the last robots add least each, but the gain has not levelled off at 10.

## After the map has settled
Trips that ended after 200 s of a run (the maps start empty) give the same picture: E minus E-own +0.041 [+0.029, +0.058] at equal 1%, E minus D +0.027 [+0.016, +0.036]; chosen setting
E 1.103, D 1.047, E-own 1.052. The first 200 s do not change the result by more than 0.002 m/s. Maps of groups of 10 have skill 0.46 against 0.50 after 200 s (CHECKPOINT1).

## First metre (protective stops on a slippery stretch, test worlds, 640 robots x 6000 steps x 3 seeds, each driver at its validation-chosen setting)
Share of stops that fail (stops counted):
| | D | E-own | E |
|---|---|---|---|
| first metre, all | 3.99% (7872) | 3.83% (7733) | 3.88% (7881) |
| this robot crossed the stretch before | 3.75% | 2.84% | 3.00% |
| only others of the group crossed it before | 4.42% | 7.44% | 6.49% |
| nobody crossed it before | 4.89% | 4.23% | 5.70% |
| later in the stretch, all | 1.14% | 2.68% | 3.55% |
**The map did not remove first-metre failures.** The share is about 4% for all three drivers. E is faster than D at these settings (1.102 against 1.048 m/s) and has more
incidents (1.06% against 0.79%), so its rates are not comparable with D's at equal speed; E-own is (1.050 m/s). What can be read from the table:
- Where the robot had been before, both map drivers fail less than D (2.8% and 3.0% against 3.75%). E-own does as well as E there, so this is the robot's *own memory*, not sharing.
- Where only others had been, the place sharing is meant for, E fails 6.5% of the time: about as often as E-own (7.4%, the difference is within the noise) and more than D (4.4%).
  Sharing therefore shows up as speed in the main score, not as safer first metres.
- Later in the stretch both map drivers fail more than D (2.7% and 3.6% against 1.1%).
A possible reason, not tested: the map misses more than half of the stretches coming into view (CHECKPOINT1), and a driver trained to trust it may be bolder where it says nothing.
"Nobody before" includes stretches mopped before the run began.

## Robustness of E (groups of 10, no retraining, validation-chosen setting of the clean run kept; test; 3 seeds, speed m/s / incidents)
| Perturbation | E1 | E2 | E3 | mean speed | mean incidents |
|---|---|---|---|---|---|
| clean | 1.103 / 0.95% | 1.095 / 0.93% | 1.107 / 1.30% | 1.102 | 1.06% |
| position error 10 cm | 1.103 / 1.03% | 1.095 / 0.94% | 1.108 / 1.25% | 1.102 | 1.07% |
| position error 20 cm | 1.104 / 1.06% | 1.095 / 0.89% | 1.107 / 1.17% | 1.102 | 1.04% |
| half of the reports lost | 1.103 / 1.05% | 1.092 / 1.02% | 1.105 / 1.22% | 1.100 | 1.09% |
| delay 5 s | 1.104 / 1.20% | 1.095 / 1.04% | 1.105 / 1.30% | 1.101 | 1.18% |
| one robot always "dry" | 1.106 / 1.06% | 1.098 / 1.14% | 1.109 / 1.49% | 1.104 | 1.23% |
| one robot always "slippery" | 1.066 / 0.83% | 1.051 / 0.78% | 1.075 / 1.01% | 1.064 | 0.87% |
E is robust to position error, loss and delay (changes below the noise of 0.003 m/s; position error 20 cm is small against the 0.25 m spread of a report and the 0.25 m cells).
A robot that always says "slippery" costs 0.04 m/s (E falls back to D's speed, 1.064 against D 1.048) and stays safe; one that always says "dry" costs nothing in speed and adds about 0.2% incidents (not significant here).
Note that tests do not vary which of the ten is broken.

## What did not work or was weaker than expected
- Hindsight evidence relative to a *situation* net (odometry and commands only) removed information: map skill 0.15 against 0.41; the constant base rate is used (deviation from the wording of the specification).
- Fusion by plain sums without a clip on the evidence became overconfident (dry readings pile up); clip 5 fixed it. Short fade time (60 s) beats long ones.
- The shared policy is worse than D when it has only its own map (-0.016 at equal 1%): training with random groups of 1, 2, 5, 10 costs the single-robot case; a separate policy for group 1 was not trained.
- A map of 10 robots with everything fitted flags only 61% of slippery places and 43% of slippery stretches coming into view; E closes about 37% of the gap
  between D and F (equal 1%: 0.025 of 0.067) and 45% of that between D and E* (0.025 of 0.055). What E lacks against E* is most likely the quality of the reports and not their
  delay: 5 s of delay instead of 0.2 to 1 s changed the speed by only 0.001 m/s (incidents 1.18% against 1.06%).
- E* and F do not reach 1% incidents inside the knob range; "equal 1%" for them is the end of the range.
- First-metre failures did not fall (see above).
- A calm pass can erase a warning. In the recorded run of film shot 12 one robot slides and marks the stretch as slippery; a second one then crosses it steadily, feels nothing,
  and its reports turn most of the mark back to "dry" although the floor is still wet (grip 0.20). Seen in one run, not measured over many. It fits the weak result where only others
  had crossed before, and is the first thing to try to improve: a report of "felt nothing" should count less when the robot did not brake or turn.

## Cost and checks
Map update: about +11% of the training rollout time (4.39 s against 3.96 s per 327 680 robot steps, 16 threads), roughly 1.3 microseconds per robot step; memory about 0.2 GB for 256 halls.
`cargo fmt --check`, `cargo clippy --release --all-targets -p fleet-task -p fleet-train` (no warnings), `cargo test --release -p fleet-task -p fleet-train`: 77 tests pass,
including `crates/task/tests/shared_map.rs` (reports about the place 2 s ago, applied no sooner than 2.2 s, groups isolated, a pass counts once, replaced robot keeps the map and makes no report for 4 s,
no leaks into the map without readings, results equal for 1, 3, 8 threads), `crates/train/tests/mapped.rs` (training environment equals the exported driver) and the unchanged `crates/task/tests/default_obs.rs`.
