# The benchmark: the mopped-floor task

For someone who has only cloned the repository. Everything here is simulation. The program is `gripmap-bench`
(`crates/bench`); build it with `cargo build --release -p gripmap-bench`, run it from the repository root.

```
gripmap-bench table --quick            # a few minutes: the published table, measured again on a small part
gripmap-bench table                    # the full table, same worlds and trips as published (about an hour)
gripmap-bench score models/D1.policy   # the whole protocol for one driver
gripmap-bench score --exec "python3 examples/bench/driver.py"
```

## 1. The task

About 10 wheeled robots (the FR-1: four driven wheels, lidar odometry, gyro, motor encoders and motor
currents) share a warehouse hall. Each robot repeatedly gets a planned route of at least 9 m with sharp turns, follows
it and stops at its end ("one trip"), then gets a new route from where it stands. The floor is mixed (concrete, tile,
polished concrete, ...), mostly dry. Every so often a stretch of aisle 1.6 to 3.6 m long is mopped over the whole aisle
width; about 3 stretches are wet at any time, they dry in 60 to 600 s, half of them lie at turns of likely routes, and
20% of the goals lie on a wet stretch. About half of all trips cross a slippery place.

**The protective stop.** A person steps in front of the robot: the safety system takes over, commands standstill whatever the
driver wants, and the robot must be at rest within **0.70 m** (measured from the control step at which the stop was
triggered). One second after rest the way is free again. A stop is triggered once at a random point of every slippery
stretch on the route (soft-rubber grip below 0.3) and, in half of all trips, once at a random point of the whole
route. A driver does not know when or where, only that one is active at the moment (`obs[67]`). A robot without
knowledge of the floor has to drive everywhere as if it were slippery; that is where floor knowledge pays.

**Incident.** A trip ends with an incident if: not at rest within 0.70 m in a protective stop; more than 0.30 m from the
route; stopped more than 0.20 m beyond the goal, or more than 0.30 m from it; touched a solid; not finished within 4
times the time the route takes at 1 m/s. After an incident the trip ends and the robot is put on a new route, at rest.

The full specification and how the task was chosen: `docs/TASK.md` (frozen: nothing changes after the first trained
policy was scored). Control runs at **10 Hz** (every 5 simulation control steps); below the driver sits a shared law
(pure pursuit with a look-ahead of 0.25 m plus 0.12 s of speed, a slew limit of +1.2 / -4 m/s^2 on the speed, a PID on the gyro
yaw rate). The driver chooses a target speed and a small correction of the turn rate.

## 2. Observation and action

All drivers act on the same row of **68 numbers** per robot and step, each scaled to about [-1, 1] (in the code:
`gripmap_task::o`, `crates/task/src/env.rs`). Index, content, scaling:

| Index | Content | Scaling |
|---|---|---|
| 0..36 | 12 points of the route ahead, 3 numbers each: (x, y, curvature); the point `k` is at route distance 0.3, 0.6, 0.95, 1.3, 1.7, 2.1, 2.55, 3.0, 3.5, 4.0, 4.5, 5.0 m ahead of the robot's position along the route; x forward and y left in the robot frame | x, y: m / 5, clipped to +-1.5; curvature: 1/m / 2, clipped to +-1 |
| 36 | distance to the goal along the route | m / 10, clipped to +-1 |
| 37 | the same, fine | m, clipped to +-1 (negative beyond the goal) |
| 38 | sideways error to the route (left positive) | m / 0.3, clipped to +-2 |
| 39 | heading error to the route | rad / 1.5, clipped to +-2 |
| 40 | forward speed (lidar odometry, noise 2 cm/s) | (m/s) / 1.5, clipped to +-2 |
| 41 | sideways speed (odometry, noise 2 cm/s) | m/s, clipped to +-2 |
| 42 | turn rate (gyro) | (rad/s) / 2, clipped to +-2 |
| 43..47 | wheel speeds (motor encoders, four wheels) | (m/s) / 1.5, clipped to +-2 |
| 47..51 | motor currents, same order | A / 10, clipped to +-2 |
| 51..53 | previous action (speed, turn correction) | as the action, [-1, 1] |
| 53 | caution knob c | 2c - 1 |
| 54..66 | true grip ahead at the 12 route points | 2 mu - 1; **0 unless the grip is known (driver F)** |
| 66 | 1 if the grip is known | 0 or 1 |
| 67 | a protective stop is active (the driver's action is ignored) | 0 or 1 |

Payload, tyre type, tyre wear, command delay and the floor are not observed. Option "window": the last `W` rows of
13 readings (indices 40..53: motion, wheels, currents, previous action), oldest first, are appended after index 67
(`68 + 13 W` numbers); the grip sensor of driver D uses `W = 20` (2 s).

**Action**: two numbers in [-1, 1] per robot. `a[0]`: target speed, `v = (a0 + 1) / 2 * 1.5` m/s (0 to 1.5 m/s, with the slew
limit above). `a[1]`: correction of the turn rate of the pure-pursuit law, `a1 * 0.6` rad/s. Values outside [-1, 1] are clipped.

**The caution knob.** Every driver has one knob that trades speed against incidents. The environment fixes a caution
`c` in [0, 1] for the whole run and shows it at index 53 (`c = 0`: bold, `c = 1`: careful). A policy is trained to
turn it into a whole curve of speed against incidents; a rule driver has its own parameter instead (the corner
allowance for A, F0, A+). The knob is the only thing `score` varies.

## 3. The score

**Mean trip speed** (route length over time; all trips, starts, protective stops and final stops included; an aborted trip counts
what it covered) **at the caution setting where 1% of trips end with an incident.** The protocol:

1. The curve (speed and incidents against the knob) is measured on **validation worlds**: a coarse grid of 11 settings
   with a quarter of the trips, then two refinements of three settings each around the crossing of 1%, each with all
   10 000 trips (`gripmap_task::score::find_setting`).
2. The setting for 1% is read off by interpolation (linear in the knob, and in the logarithm of the incident share
   for the speed). If the curve never crosses 1%, the fastest point at or below 1% is used and the result says that 1% was **not bracketed** (F and E* are like that:
   even at their boldest they stay below 1%).
3. That setting is run once on the **test worlds**, at least 20 000 trips. Reported: speed and incidents, with 95% intervals by
   bootstrap over worlds.

If the test incidents of two drivers differ noticeably, speeds can also be compared at equal test incidents (the phase 5
results do; `gripmap_task::score::speed_at_equal` searches the setting on the test worlds, so it is a comparison and not a score).
`gripmap-bench score` reports the protocol above; the table below also gives the published numbers at the validation-chosen settings.

## 4. Which worlds may be used for what

A world is identified by its split and index; everything in it (hall, floor, robots, mops) follows from them.

| Use | Worlds | Rule |
|---|---|---|
| Training, tuning, anything | `Split::Train`, any index | free |
| Validation: caution curve, choosing the setting, tuning rules, choosing between variants | `Split::Test`, indices 0 to 99 999 (the benchmark uses 0 to 63) | free |
| **Test**: the reported number | `Split::Test`, indices 100 000 to 199 999 (the benchmark uses 100 000 to 100 063, 10 robots each) | **nothing may be chosen on them**: no setting, no early stop, no comparison of variants. Look once, at the end. |
| Harder worlds (extra report) | `Split::Harder`, from 200 000 | as test |

Phase 6a of the project uses further test worlds, `Split::Test` from index 200 000, for its own comparisons; a new
claim should do the same and not reuse 100 000 to 100 063 once they have been looked at often. `gripmap-bench score` writes the
worlds it used into the result file, and `"test_worlds_used_for_choosing": false` is true by construction: the setting is fixed
on validation worlds before the test worlds are touched. (`table` does use the test worlds, to check published numbers, and chooses nothing.)

## 5. Results

Phase 5 table (`docs/results/phase5/RESULTS.md`), speed in m/s with 95% intervals, incidents per trip; 3 seeds pooled
where a driver has seeds; settings chosen on validation worlds; test worlds 100 000 to 100 063, 20 000 trips per run:

| Driver | Knows about the floor | Speed (m/s) | Incidents | `gripmap-bench table` |
|---|---|---|---|---|
| A, tuned rules | nothing | 0.8640 [0.8613, 0.8664] | 0.93% [0.79, 1.10] | identical |
| A+, rules and shared map | what other robots reported | 0.9455 [0.9407, 0.9500] | 0.74% [0.65, 0.84] | identical |
| C, 3 seeds | nothing, no memory | 0.9185 [0.9128, 0.9252] | 1.13% [0.94, 1.36] | identical |
| D, 3 seeds | what it feels itself | 1.0483 [1.0374, 1.0629] | 0.79% [0.63, 0.98] | identical |
| E-own (E, group of 1), 3 seeds | its own map | 1.0504 [1.0411, 1.0615] | 0.89% [0.73, 1.05] | identical |
| **E, group of 10, 3 seeds** | **what it feels and what 9 others reported** | **1.1018 [1.0940, 1.1089]** | **1.06% [0.82, 1.35]** | identical |
| E*, 1 seed | a perfect map of visited places (not possible on a robot) | 1.1270 [1.1223, 1.1315] | 0.91% [0.77, 1.06] | identical |
| F0, tuned rules (phase 3) | true grip ahead (not possible on a robot) | 1.111 [1.103, 1.119] | 0.8% [0.6, 1.0] | agrees to the printed digits |
| F, 3 seeds | true grip ahead (not possible on a robot) | 1.1392 [1.1326, 1.1461] | 0.32% [0.24, 0.43] | identical |

"Identical": `gripmap-bench table` ran the same 20 000 trips per run (64 worlds, same setting) and got the same per-world numbers bit for bit (`docs/results/phase6/benchmark_table.txt`).
The intervals of a pooled line are by bootstrap over seeds and worlds (`compare_p5`), those of F0 over worlds of its one run. Older tables print 3 decimals.

Example of a scored external driver, `examples/bench/driver.py` (reduced run: 16 test worlds, 4 000 test trips, 2 000 trips per validation point): 0.791 m/s [0.782, 0.801] at 1.15% [0.56, 1.83], caution setting 0.426, bracketed. It is slower than A (0.864) and not meant to be good.

E* and F never reach 1% inside the knob range (their incidents stay below it); their speeds are those at the boldest
setting. F0 is from phase 3 (`docs/results/phase3`) and has one decimal of incidents only. Meaning of the drivers (`docs/TASK.md`):
A rules without floor knowledge; A+ the same rules reading the shared map; C a policy without memory; D C with a learned grip sensor
(what it feels itself); E D plus a map made of what the robots of its group reported (groups of 10; E-own: group of 1); E* the same with a
perfect map of the visited places; F0/F the true grip ahead (not possible on a robot).

## 6. How to add a driver

Three ways, from least to most work. All are scored by the same protocol.

**a) A policy file.** Train anything that gives the 68 numbers in and 2 numbers out, export it in the plain format of
`crates/task/src/policy.rs` (a one-line JSON header, then little-endian `f32`: normalisation, weights, biases; an MLP with tanh), and run
`gripmap-bench score my.policy`. Add `:known` if it needs the true grip ahead (then it is not a driver for a real robot; say so).
The files in `models/` (`models/README.md`) are examples; `gripmap-bench table` scores them.

**b) An external program** (any language). `gripmap-bench score --exec "python3 examples/bench/driver.py"`. It reads observations on its
standard input and writes actions to its standard output. It sees only the observation row (and the optional window), not the
environment: no shared map. Protocol version 1, all numbers little-endian:

1. Driver to bench, one text line: `GRIPMAPDRIVER 1 name=NAME window=W grip_known=G` (`W` readings of window, default 0; `G` = 1 only for a driver with the true grip).
2. Bench to driver, one text line: `GRIPMAPBENCH 1 obs=N actions=2 robots=R hz=10 window=W grip_known=G` with `N = 68 + 13 W`.
3. Then for every step: bench to driver `u32 kind` (1 = step, 2 = end), `u32 step` (0, 1, 2, ...); for a step then `f32[R*N]` (robot 0 first)
   and `f32[R]` reset flags (1.0: this robot was replaced since the last step, clear its memory). The driver answers with `u32 step`
   (the same number) and `f32[R*2]` actions. After kind 2 it exits.

One batch for all `R` robots per step (R = 640 in the benchmark: 64 worlds of 10). The bench starts a new process for every run (every caution
setting), so no reset is needed. The caution is in the observation (index 53); the driver decides how to use it. A driver that
exits, does not answer within `--exec-timeout` seconds (default 30; 60 for the first line), sends a wrong number of bytes, a wrong step
number or a NaN is killed and `gripmap-bench` stops with a message that says which and shows the last lines of the driver's standard error.
Print your own diagnostics to standard error, never to standard output. `gripmap-bench serve models/C1.policy` is the same protocol
served by Rust, a reference for what the bench expects. The Python example is `examples/bench/driver.py` (standard library only, about 60 lines); it follows the route with
a speed profile, knows nothing of the floor and is slower than A (0.79 against 0.86 m/s). A driver in Python at 640 robots is slow
(the reduced run above took about 4 minutes; a full `score` was not run and is expected to take more than an hour); use `--worlds 16 --val-trips 3000 --test-trips 5000` while developing (and say so when reporting).

**c) Rust.** Implement `gripmap_task::Driver` (`fn act(&mut self, env: &TaskEnv, actions: &mut [f32])`), which sees the whole environment
(`env.obs()`, `env.fresh()`, and for rule drivers `env.view(i)`; the shared map is built from it, `crates/task/src/shared_map.rs`), and
`gripmap_task::score::Family` (a driver as a function of its knob: `driver(knob)`, `caution(knob)`, the range of the knob). Then
`gripmap_task::score::score(&family, &validation, &test, trips)` runs the protocol. Look at `crates/bench/src/driver.rs` (families for rules, policies, the map and processes)
and at `crates/task/src/rules.rs` for a driver written by hand. A driver may use only what the robot has: not `env.oracle`, `env.truth` or `privileged()`,
unless it says so (as F0 does).

## 7. Known limits

- **Simulation only.** Nothing was run on a real FR-1. The physics is the project's own (`crates/sim`); the policies were never checked on hardware.
- **Tyre values are estimates.** Grip of the tyre types, their wear and the stick and slip behaviour of the floors are estimated, not measured on this robot.
  Results say how drivers compare in this simulation, not what they would do on a real floor.
- **The task was chosen where floor knowledge matters.** Among the versions tried (`docs/TASK.md`), the one in which the robot must be able to stop for a person anywhere gave the largest gain from floor
  knowledge (rules with true grip 28% faster than rules without). For following known routes and stopping at known goals alone, the gain was 8%. The benchmark measures that
  case, not the whole of warehouse driving.
- Mopped stretches are drawn by a generator (lengths, places, drying) of the project; real mops differ. Robots do not touch each other (`robot_contacts: false`).
- "Bit for bit" was checked on one computer (x86-64 Linux). Another processor or C library may round differently in the last digit; after many steps that changes single
  trips, so compare with the intervals there.
- Test worlds are a fixed set: after many looks they stop being fresh. 64 worlds and 20 000 trips give speed intervals of about +-0.005 m/s and incident intervals of about +-0.3 percentage points; a difference of 0.01 m/s between two drivers is below what one run can show.
- The 1% incident target is 1% of trips, from a few hundred events; incident counts are noisy, which is why equal-incident comparisons exist.
- External drivers see the observation only; a driver that needs the shared map has to be written in Rust.

## 8. Reproducing the table

`gripmap-bench table` runs every published run again at its published setting on the published test worlds and compares trip by trip with the stored per-world numbers
(`crates/bench/data/phase5_chosen.tsv`, made from `runs/phase5/scores`): on the full run all 17 runs with stored numbers (A, A+, C1-3, D1-3, E1-3 in groups of 1 and of 10, E*, F1-3) were identical, trip for trip, and F0 agreed with the digits that phase 3 printed. Settings: the result files print the caution with 3 decimals only; the exact settings in `crates/bench/src/published.rs` were found by repeating the validation search. The one difference found on the way: with the printed knob of F0 (7.349) instead of its exact value (7.3488717) F0 has 0.73% incidents instead of 0.8% (incidents jump with the knob there: 7.242 gives 1.0%); nothing else needed an explanation.
`--quick` uses the first 8 of the 64 test worlds and 2 500 trips per run, compares with intervals instead, and prints that it is a quick run.
How the settings were found, and where the published numbers came from (commands): `crates/bench/data/README.md`.
