# Phase 6a results: driver G, mop announcements (2026-12-18)

Specification: `docs/PHASE6.md` part 6a. Task, mops, routes and score are the frozen ones; the new thing is a message about mopped stretches.
**The cleaner is not driven physically in this task**: the announcements come from the mop events of the simulated world.
Fresh test worlds: `Split::Test` from index 200 000, 64 worlds, 20 000 trips per run and seed, 3 seeds, paired by world and seed, 95% intervals by bootstrap over seeds and worlds.
Settings (caution c) were chosen on validation worlds for every driver before any run on the fresh worlds (D, E, E-own, F: those of phase 5; G: new validation curves, `runs/phase6a/val/`).
"Equal 1%" is the setting searched on the fresh worlds themselves so that incidents are 1%, as in phase 5. The "equal 1%" runs came out between 0.76% and 1.00%, so that column is equal only roughly;
the column at the chosen setting is the cleaner one where the two differ. Numbers: `runs/phase6a/compare_*.txt`, `runs/phase6a/fresh/*.tsv` (not in git).

## What is announced
Interface: `TaskEnv::mop_events(w)` gives `MopEvent {time, x0, y0, x1, y1}` and nothing else (no surface, wetness or grip). A stretch is announced with probability `share` (nested: what is announced at 0.5 is announced at 1),
with one position error for the whole stretch (10 cm per axis), arriving 0.2 to 1 s after it was mopped, and lost with probability 5%. Stretches mopped before the start of the run and still wet are announced at the start.
All robots of the hall receive the messages, whatever group they share reports in. G's input: for each of the 12 route points the value `exp(-age/480 s)` of the newest announcement covering it, else 0.
G = E plus these 12 numbers (same sensor, map, budget: 150M samples, seeds 1 to 3); in training the share of every hall is drawn from 0, 0.5, 1 and the sharing group from 1, 2, 5, 10.

Check before training (train worlds, E1 driving; 4106 slippery stretches coming into view after 200 s): the map alone misses 64.4%. Missed = neither announced nor flagged by the map:
share 0: 64.4%, share 0.5: 33.2%, share 1: 13.9% (18.1% are not announced; 13.9% are neither announced nor flagged). Share 1 more than halves the misses, as required.
Fading time constant: of 30 to 1000 s and no fading, 480 s predicted slippery floor ahead best (binned log loss 0.1509; 240 s 0.1516; 120 s 0.1539; none 0.1743).
Announced places are slippery 11.9% of the time, other places 0.63%: an announcement says "wet", and only part of it is slippery. This is measured; that it limits what G can use is my reading.

## Table (fresh worlds; speed m/s [95% interval], incidents)
| Run | Share | Sharing group | chosen setting | equal 1% |
|---|---|---|---|---|
| D | - | - | 1.040 [1.029, 1.055], 0.87% | 1.048 [1.040, 1.056] |
| E-own | 0 | 1 | 1.043 [1.036, 1.053], 1.08% | 0.999 [0.976, 1.020] |
| E | 0 | 10 | 1.096 [1.088, 1.103], 1.13% | 1.090 [1.086, 1.095] |
| G-0-own | 0 | 1 | 1.012 [0.992, 1.026], 1.00% | 0.961 [0.925, 1.010] |
| G-100-own | 1 | 1 | 1.072 [1.067, 1.077], 0.96% | 1.054 [1.023, 1.073] |
| G-0 | 0 | 10 | 1.077 [1.061, 1.090], 0.88% | 1.075 [1.056, 1.090] |
| G-50 | 0.5 | 10 | 1.094 [1.088, 1.100], 1.12% | 1.081 [1.072, 1.089] |
| **G-100** | 1 | 10 | **1.099 [1.093, 1.105], 0.94%** | **1.093 [1.086, 1.100]** |
| F | - | true grip | 1.135 [1.128, 1.142], 0.32% | same (F did not reach 1%) |
Validation speed at 1% of G-100 (seeds 1/2/3): 1.104 / 1.109 / 1.111; G-0: 1.069 / 1.096 / 1.100; G-100-own: 1.081 / 1.082 / 1.085; G-0-own: 1.014 / 1.030 / 1.036.

## Decisions by the rules of PHASE6.md (equal 1% on fresh worlds; the chosen-setting difference is in brackets)
| Rule | Difference | 95% interval | Result |
|---|---|---|---|
| 1. G-100 minus G-0 (announcing helps if above zero) | +0.019 (+0.022) | [+0.010, +0.033] ([+0.013, +0.033]) | **Announcing helps.** |
| 2. G-100 minus G-100-own (own reports still add if above zero) | +0.040 (+0.027) | [+0.016, +0.074] ([+0.024, +0.028]) | **Own reports still add**; the announcement does not replace the shared map. The size (0.027 to 0.040) is above the written expectation (under 0.02). |
| 3. E minus E-own | +0.091 (+0.053) | [+0.073, +0.116] ([+0.047, +0.060]) | Repeats the phase 5 claim (phase 5: +0.041, test worlds 100 000). The equal-1% gap is larger here mainly because E-own's speed at equal 1% is low on these worlds (0.999 against 1.043 at its chosen setting). |
| 3. E minus D | +0.043 (+0.056) | [+0.037, +0.048] ([+0.045, +0.068]) | Repeats the phase 5 claim (phase 5: +0.025 at equal 1%). On fresh worlds the gain of the map over the best driver without one is larger: 4.1%. |
| 4. G-0 minus E (does G pay for its input?) | **-0.016** (-0.019) | [-0.037, -0.001] ([-0.039, -0.009]) | **Yes: G with nothing announced is slower than E.** |
| G-50 minus G-0 | +0.006 (+0.017) | [-0.001, +0.018] ([+0.005, +0.030]) | contains zero at equal 1% |
| G-100 minus G-50 | +0.012 (+0.005) | [+0.010, +0.015] ([+0.002, +0.008]) | above zero |
| **G-100 minus E** (the practical gain) | **+0.003 (+0.003)** | **[-0.003, +0.008] ([-0.006, +0.011])** | **contains zero: no measurable gain over E** |
| G-100 minus F | -0.041 (-0.036) | [-0.054, -0.033] | F is still above |

**Against the expectation written before the results** (G-100 0.03 to 0.04 above E, G-50 about half of that): not met. G-100 is +0.003 above E, with an interval that contains zero; G-50 is below G-100.
How the +0.019 of rule 1 is made up: G-0 is 0.016 below E, so about 0.016 of the 0.019 is G recovering what its extra input costs when nothing is announced, and about 0.003 is gain over E.
Why G-0 is below E I did not test; a guess is that one policy serving three shares and four group sizes, with 12 more inputs, is a worse policy for any single case, as with E-own in phase 5.
The settled part (trips ending after 200 s of a run) gives the same: G-100 minus E +0.001 [-0.007, +0.006] at equal 1%, G-100 minus G-0 +0.018 [+0.008, +0.033].

## First metre (fresh worlds, 640 robots x 6000 steps x 3 seeds, each at its validation-chosen setting; share of protective stops that fail)
| | D | E | G-100 |
|---|---|---|---|
| first metre of a slippery stretch, all | 3.42% (8796 stops) | 3.06% (9111) | **2.00%** (9048) |
| this robot crossed it before | 3.21% | 2.01% | 1.26% |
| only others of the group crossed it before | 4.45% | 6.43% | 4.85% |
| nobody crossed it before | 3.14% | 4.12% | 2.07% |
| later in the stretch, all | 0.94% | 3.01% | 2.37% |
First-metre failures fell with G as expected, from 3.06% to 2.00% against E (difference -1.06 +- 0.46 points, counting stops as independent, so the true interval is somewhat wider). Later in the stretch G also fails
less than E (2.37% against 3.01%, -0.65 +- 0.52) but more than D (0.94%). Over all stops on slippery stretches: D 2.33%, E 3.04%, G 2.17%. E and G drive at the same speed here (1.096 and 1.099 m/s), D slower
(1.040). So the announcement shows up as fewer failed stops on slippery floor at the same speed, not as speed. This comparison was not one of the decision rules, and the share of all trips with an incident
(E 1.13% [0.93, 1.37], G 0.94% [0.84, 1.05]) does not separate the two. "Nobody before" includes stretches mopped before the run began.

## Robustness of G-100 (no retraining, validation setting kept; fresh worlds; speed m/s, incidents; seeds 1/2/3)
| | speed | incidents (mean) |
|---|---|---|
| clean | 1.094 / 1.100 / 1.103 | 0.94% |
| announcements with a position error of 0.5 m | 1.095 / 1.100 / 1.102 | 0.99% |
| 10% false announcements (a dry stretch announced as mopped) | 1.094 / 1.100 / 1.103 | 0.93% |
Both change nothing measurable. This fits that G uses the announcement little (G-100 minus E is 0.003); it does not show that a driver that uses it strongly would be robust.

## What did not work or was not done
- The gain over E that was expected (0.03 to 0.04) is absent; in speed, the announcement only makes up what G's extra input costs. Fewer stops on slippery floor fail (see above).
- G-0 is slower than E (-0.016): one policy for all shares and group sizes costs the cases without announcements.
- E-own on these worlds is slow at equal 1% (0.999), and G-0-own and G-100-own have wide intervals (3 seeds, 0.92 to 1.07 per seed); differences involving the group of 1 at equal 1% are noisy.
- Not tested: a G trained for share 1 only, other forms of the input (for example announcement plus which cells the robots then felt), a physically driven cleaner.
- Robustness was only run for G-100 with 3 seeds; announcements with a delay or loss larger than specified were not run.

## Cost and checks
G's extra input costs a fraction of the map update (12 route points times 3 cells against a handful of rectangles per hall); training took 2988 to 3132 s per seed (E: 2409 to 2909 s, with other jobs on the machine at the time, so not comparable).
Tests: `crates/task/tests/announce.rs` (nothing announced at share 0 and zero features; area, delay, loss and position error as specified; share 0.5 is nested in share 1; the message holds area and time only; false share; equal for 1, 3 and 8 threads),
`crates/task/tests/shared_map.rs` (a G file round-trips, equal for any thread count, announcements reach the actor, E files unchanged, pinned phase 5 map checksums), `crates/train/tests/mapped.rs` (the training environment equals the exported driver for E, E* and G),
and the unchanged `default_obs.rs`. Final fmt, clippy and test output: see the end of this file.

## Final checks
`cargo fmt --all --check`: clean. `cargo clippy --release --workspace --all-targets`: no warnings. `cargo test --release --workspace`: all tests pass (`runs/phase6a/tests.txt`).
