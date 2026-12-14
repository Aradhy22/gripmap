# Phase 3: the mopped-floor task, the best driver without learning, and the first policy

## The question of the whole project

**Can robots that share what they learn about floor grip drive faster and safer on slippery
floors than robots that do not?**

Every driver below gets the same robots, halls, floors and routes, and the same score.

| | Driver | Knows about the floor | Learned |
|---|---|---|---|
| A | Tuned rules | nothing | no |
| A+ | Tuned rules with the shared map | what other robots reported | no |
| B | Policy trained on one dry floor | nothing | yes |
| C | Policy trained on varied floors | nothing, no memory | yes |
| D | C with memory | what it feels itself | yes |
| **E** | **D with the shared map** | **what it feels and what others reported** | **yes** |
| F | Policy (and rules, F0) with the true grip ahead | everything, not possible in reality | yes |

- **Main claim: E scores higher than D.** Sharing helps.
- How much of the possible gain: (E - D) / (F - D).
- E against A+: is learning needed, or is the map enough?
- Any answer is a result, also "no". Nothing is tuned on the test set.

Phase 3 builds the task, A, F0 and training for B, C and F. Memory is phase 4, the map phase 5.

## Episode (`crates/task`)

One trip: follow a planned route of at least 9 m with tight turns through a random hall and
stop at its end. Then the robot gets a new route from where it stands. About 10 robots share
a hall and its floor, with `robot_contacts: false`.

**Floor.** The varied floors of phase 2, plus mopping: every so often a stretch of aisle 1.6 to
3.6 m long becomes wet over the whole aisle width. Wet tile and wet polished concrete are the
dangerous ones, so stretches are often on those. Density is chosen once so that about half of
all trips cross a slick stretch, then fixed. They dry with the world's drying time. The same
generator serves all drivers; phase 5 needs stretches to last for several trips.

**Incident.** Any of: more than 0.30 m from the route; stopping more than 0.20 m beyond the goal
(or more than 0.30 m from it); touching a solid; not finished within 4 times the time at 1 m/s.
After an incident the trip ends and the robot is put on a new route at rest.

**Score.** Mean trip speed (route length over time, all trips, standing starts and final stops
included) at the setting where 5% of trips have an incident.
Each driver has one knob for caution. Its curve (speed against incidents) is measured on
validation worlds; the setting for 5% is chosen there; the reported score is measured with
that setting on test worlds. Both numbers of the test are reported (speed and incidents), with
95% intervals by bootstrap over worlds, from at least 4000 trips.

Worlds: training seeds from `Split::Train`; validation and test are disjoint index ranges of
`Split::Test`; `Split::Harder` as an extra report.

## What a driver sees and does

Control at 10 Hz (every 5 control steps); the wheel-speed loop runs inside the robot.

**Action**, two numbers in [-1, 1]: target speed 0 to 1.5 m/s, with acceleration limits; and a
correction of up to +-0.6 rad/s to the turn rate of a pure-pursuit law that all drivers share.

**Observation**, only what a real FR-1 has, each scaled to about [-1, 1]:
- route ahead: 12 points in the robot frame, closer together near the robot, up to 5 m, with
  the curvature there; distance to the goal; distance and heading error to the route;
- motion: forward, sideways and turn rate from lidar odometry and gyro, with noise (2 cm/s,
  2 cm/s, as in `sensors.rs`); wheel speeds; motor currents; previous action;
- caution knob (see below);
- grip ahead at the 12 points, and a flag whether it is known. Zero for A to D.
Payload, tyre type, wear, delay and floor are not observed.

## Reward

Progress along the route in metres, a small price for time, for distance from the route beyond
10 cm, and for jerky actions, and a penalty for an incident. The incident penalty depends on a
**caution knob** c in [0, 1], drawn for each trip and shown to the policy, from cheap to very
expensive. One trained policy then yields the whole curve of speed against incidents.

## Rules A and F0 (`crates/task/src/rules.rs`)

The speed-profile driver of `examples/value_of_grip.rs`: limits from cornering, braking and
acceleration allowances along the route. Parameters (allowances for corners and braking
separately, lookahead, gains, reaction margin, speed cap) are tuned by random search on
validation worlds for the main score, with the same budget for A and F0. A also gets the option
to slow down after it has felt slip, if tuning finds that this helps. A must be as good as we can make it.

## Training (`crates/train`)

PPO in Rust on the `burn` library. Actor and critic are separate networks of 2 x 128 units
(tanh or similar), actions Gaussian with learned spread. The critic may also see payload, tyre,
delay and true grip, because it is not used when driving. Trained weights are saved in a plain
documented format; `crates/task/src/policy.rs` runs them without `burn` and gives the same
actions to 1e-5, so that the viewer, the tests and later an ESP32 can use them.

## Done-check

1. `cargo run --release -p fleet-task --example score` prints the table for A and F0 on test
   worlds, and F0 beats A clearly (else the task is too easy again: stop and rethink).
2. PPO solves two small known problems, then follows routes on a dry floor as well as A.
3. Policies C and F are trained on the task with 3 seeds each and scored next to A and F0.
4. Same seed gives the same environment run, and the same score, for any number of threads.
