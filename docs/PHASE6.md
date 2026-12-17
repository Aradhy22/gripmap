# Phase 6: the cleaner speaks, a benchmark, and the release

**Outcome of 6a** (`results/phase6/RESULTS.md`): announcing helps driver G, and the robots' own reports still add to it, but G with every mop announced is
no faster than E without any announcement (+0.003 m/s, interval -0.003 to +0.008). Fewer of its stops on slippery floor fail. E stays the project's driver. On fresh worlds
E is again faster than D (+0.043) and E-own. **Outcome of 6b:** `docs/BENCHMARK.md`. **Outcome of 6c:** a fresh clone
passed all tests and `gripmap-bench table` reproduced every row (`results/phase6/benchmark_table.txt`).

Three parts. 6a is the last experiment; 6b lets others check and beat the results; 6c makes the
repository ready to publish. Publishing itself is the owner's decision and not part of this work.

## 6a. Cleaning: what if whoever mops tells the robots where?

**Why.** Two thirds of the slippery stretches that the shared map misses had not been visited by any robot since they
became wet (`results/mapfix/RESULTS.md`). No sensor can report those. But in a real hall somebody made the floor wet: a
cleaning robot, or a person with a mop and a button. That somebody knows where, though not how slippery it is:
mopped concrete keeps a grip of about 0.5, mopped polished floor does not.

**Task.** The frozen task of phase 3, unchanged: same halls, mops, routes, stops and score. New is only a message. When a
stretch is mopped, it is *announced* with probability `share`: which cells, with a position error of 10 cm for the
whole stretch, arriving 0.2 to 1 s later, 5% lost. The robots are not told the surface or the grip. The cleaner is
not driven physically in this task; that must be said with every result.

**Driver G.** E plus, at the 12 points of the route ahead, one number: how recently the place was announced as mopped
(1 when new, fading with a time constant fitted on training worlds; 0 if never). Same sensor, same map, same training budget. In training
the share of each hall is drawn from 0, 0.5 and 1 and the sharing group from 1, 2, 5 and 10, so that one policy serves all
comparisons. Three seeds.

**Comparisons, fixed before any result** (equal 1% incidents, fresh test worlds: `Split::Test` from index 200 000, 64 worlds,
20 000 trips per run and seed, paired by world and seed, protocol of phase 5; settings chosen on validation worlds):

| Run | Share announced | Robots sharing what they feel |
|---|---|---|
| G-100 | 1 | 10 |
| G-50 | 0.5 | 10 |
| G-0 | 0 | 10 |
| G-100-own | 1 | 1 (only its own) |
| G-0-own | 0 | 1 |
| D, E, E-own, F | as before | as before |

1. **Announcing helps** if the 95% interval of G-100 minus G-0 lies above zero.
2. **Robots' own reports still add something** once everything is announced if the interval of G-100 minus G-100-own lies above
   zero. If not, the announcement replaces the shared map, and that will be said.
3. E minus E-own and E minus D on these fresh worlds repeat the claim of phase 5 and are reported whatever they show.
4. G-0 minus E shows whether G pays for its extra input when nothing is announced.
Also: first-metre failures by who was there before (D, E, G-100); robustness of G-100 without retraining: a position error of
0.5 m, and 10% false announcements (a dry stretch announced as mopped).

Before training: the share of slippery stretches coming into view that are announced or flagged, for share 0, 0.5 and 1. If share 1 does
not at least halve the misses, something is wrong in the announcement: find it before training.

**Expectation, written before any result.** G-100 between E* (1.13) and F (1.14 to 1.15), about 0.03 to 0.04 m/s above E; G-50 about half of that. Robots'
own reports still add a little (under 0.02), because only they know which wet floor is slippery. First-metre failures fall.

## 6b. Benchmark

Crate `crates/bench`, program `gripmap-bench`, for someone who has only cloned the repository:

- `gripmap-bench table` reproduces the results table from `models/`: all drivers at the settings published, test worlds of the published
  results, speed, incidents and intervals next to the published numbers, and says whether each agrees. `--quick` does it in a few minutes with fewer trips and says so.
  Same seed, same numbers, whatever the number of threads.
- `gripmap-bench score DRIVER`: scores one driver by the whole protocol (caution curve on validation worlds, setting at 1%, test). DRIVER is a policy file, a built-in, or `--exec "python3 my_driver.py"`:
  any program that reads observations and writes actions over pipes. The protocol is documented, with a small example in Python (standard library only).
- `docs/BENCHMARK.md`: task, observation and action layout, score, rules (which worlds may be used for what), results table, how to add a driver, known limits.
- Test worlds must not be used for choosing anything; `score` says which worlds it used in its output file.

## 6c. Ready to publish

- README for someone who has never seen the project: what it shows, one picture or short clip, the results table, how to run, honest limits (simulation only, estimated tyre
  values, task chosen where floor knowledge matters).
- **Name: `gripmap`** (owner's choice, 2026-12-17). Title, crates (`gripmap-sim`, `-task`, `-train`, `-viewer`, `-bench`), programs and documents are renamed after 6a and 6b
  are finished, in one commit of its own. The format tag `fleet_rl_policy` inside the policy files stays, so that published models keep loading; results do not change.
- Licence of the code: MIT or Apache-2.0 (owner's choice), licences of everything that is not ours (`assets`, fonts, models), checked one by one.
- A continuous-integration file: format, clippy, tests.
- A fresh clone in an empty directory builds, passes its tests and runs `gripmap-bench table --quick`, on this machine, using only what the README says.
- No personal data, absolute home paths, private files or large files in the repository or its history.

## Done-check
One command reproduces the results table from a fresh clone.
