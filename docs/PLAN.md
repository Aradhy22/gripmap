# gripmap plan

## Goal

Show in simulation whether robots that share what they learn about floor grip drive faster
and safer on slippery floors than robots that do not.

The number of robots is a means, not a goal. Training uses many halls with few robots that
do not touch each other, so that the policy learns about floors and not about traffic.

## The task (decided by experiment, 2026-12-14)

Drive a route with turns in a hall where stretches of floor were freshly mopped, and stop
precisely at the goal. An **incident** is: more than 30 cm off the path, stopping more than
20 cm too far, or touching something. **Main score: mean speed at no more than 5% runs with
an incident**, on floors never seen in training.

Why this task: before any training, a scripted driver with perfect knowledge was compared
with a blind one (400 routes per setting, speed limited by cornering and braking allowance).

| Floor | Blind | Grip known under the robot | Grip known ahead |
|---|---|---|---|
| Small random puddles, gentle turns | 1.43 m/s, 1.2% | 1.45 m/s, 1.2% | 1.46 m/s, 1.2% |
| Mopped, gentle turns | 0.97 m/s, 4.5% | never below 32% | 1.17 m/s, 4.8% |
| Mopped, tight turns | 0.85 m/s, 4.5% | never below 22% | 1.08 m/s, 4.5% |

(mean speed, share of runs with an incident)

- On the floors used until now, grip knowledge is worth nothing. RL would have shown no effect.
- On mopped floors it is worth about 20-27% more speed at equal safety, or a third of the
  incidents at equal speed (17% against 5% at about 1.18 m/s).
- Feeling the grip only under the wheels is too late: the robot arrives at the wet stretch at
  dry-floor speed. **Knowing it ahead is what counts, which is what a shared map provides.**

Limits: the map is perfect here, the "feels" driver is a simple rule without caution, and
tyre grip values are estimates. A learned policy may do better than these rules in every column.

## Controllers compared

| # | Controller | Step up to it shows |
|---|---|---|
| A | Tuned PID + gyro | Baseline |
| A+ | A + shared grip map | Whether the map alone is enough, without RL |
| B | RL trained on one friction | Does RL help? (vs A) |
| C | RL trained on varied friction and robots, no memory | Does variety help? (vs B) |
| D | C + short-term memory | Does sensing the floor help? (vs C) |
| E | D + shared grip map | **Main result: does sharing help? (vs D)** |
| F | D + true friction | Upper limit, simulation only |

Metrics: path error, slip on the first visit to a patch, collisions per km, task
time, energy, floor area missed. Held-out floors, 5 training seeds, mean and spread.

## Phases

| # | Build | Done-check |
|---|---|---|
| 1 (done) | Robot FR-1, friction patches, warehouse viewer | Physics tests pass; robot visibly leaves the dry path on a wet floor |
| 2 (done) | Many halls at once, collisions, randomised robots, traffic, fleet view (`FLEET.md`) | Speed measured (691 000 robot steps/s); results identical for any thread count |
| 3 (done) | Mopped-floor task with protective stops, tuned rules, PPO, policies B, C, F (`TASK.md`, `results/phase3/RESULTS.md`) | At 1%: A 0.87, C 0.89, F0 1.11, F 1.15 m/s |
| 4 (done) | Memory: can a robot feel the floor? Driver D, grip sensor (`MEMORY.md`, `results/phase4/RESULTS.md`) | At 1%: D 1.07 m/s (C 0.89, F 1.15) |
| 5 (done) | Shared map: does it help when robots warn each other? Drivers E, E-own, A+ (`SHARED_MAP.md`, `results/phase5/RESULTS.md`) | At 1%: E 1.097, E-own 1.056, D 1.072 m/s; sharing +0.041 [+0.030, +0.059] |
| 6 (done) | Whoever mops announces it (driver G, `results/phase6/RESULTS.md`), benchmark (`BENCHMARK.md`), ready to publish (`PHASE6.md`) | One command reproduces the results table from a fresh clone |

## Findings so far

Robot: FR-1, specified in `docs/ROBOT.md`. All from
`cargo run --release -p gripmap-sim --example friction_sweep` (S-bend, 1 rad/s, 4 s):

- **Speed decides how much grip matters.** Wet polished floor moves the empty robot
  0.15 m off the dry path at 0.3 m/s, 1.63 m at 1.0 m/s and 3.42 m at 1.5 m/s.
  The fleet trains at 1-1.5 m/s.
- **Motor current shows grip, but payload hides it.** At 0.3 m/s the empty robot draws
  3.30 A on dry concrete; with 40 kg on polished floor it draws 3.37 A. One reading
  cannot tell those apart, so the policy needs memory and the shared map needs a
  payload correction. This is the main technical risk for phase 5.
- **Payload costs motor life.** Turning on the spot on concrete takes 4.4 A per motor
  empty and 8.2 A with 40 kg, against a 6 A continuous rating.

Tyre values are estimates and the least certain part of the model.
