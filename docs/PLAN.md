# fleet_rl plan

## Goal

Show in simulation whether a fleet of 30-50 skid-steer robots that shares what it
learns about floor grip drives better on slippery floors than robots that do not.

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
| 2 | 64 worlds x 40 robots, collisions, randomised robots (`FLEET.md`) | Benchmark prints robot-steps/s (target 1M); results identical for any thread count |
| 3 | Tuned PID baseline, comparison tool, PPO for one robot | PPO follows paths on a uniform floor |
| 4 | Fleet training on varied floors and robots | Beats A on unseen floors |
| 5 | Shared grip map | Less slip on a robot's first visit to a patch (E vs D) |
| 6 | Cleaning task, benchmark, release | One command reproduces the results table |

## Findings so far

Robot: FR-1, specified in `docs/ROBOT.md`. All from
`cargo run --release -p fleet-sim --example friction_sweep` (S-bend, 1 rad/s, 4 s):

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
