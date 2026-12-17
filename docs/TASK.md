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

## How the task was chosen (2026-12-15)

Before any training, rules without floor knowledge (A) were compared with the same rules given the
true grip (F0). Both were tuned with the same budget for each version, then measured on 20 000
trips in fresh halls. The limit is 1% of trips with an incident.

| Version | A | F0 | Gain |
|---|---|---|---|
| First try: nearly everything wet, limit 5% | 1.11 m/s | 1.16 m/s | 4% |
| 1. Dry halls with some mopped stretches: follow the route, stop at the goal | 1.14 m/s | 1.23 m/s | 8% |
| 2. Also a protective stop at a random place | about 0.94 | about 1.05 | about 12%, not tuned |
| **3. Also a protective stop on the slippery stretch (chosen)** | **0.82 m/s** | **1.06 m/s** | **28%** |

(Version 1: validation speeds at 1%. Version 3: 0.821 m/s at 1.06% and 1.055 m/s at 0.96%.)

**What this means, and must be said with every result:** for following known routes and stopping at
known goals, floor knowledge is worth little, because a blind robot can slow down just there.
It is worth much when the robot must be able to stop for a person anywhere, because a blind
robot then has to drive everywhere as if the floor were slippery. The task was chosen for that
case. It is frozen from here on: no change after the first trained policy has been scored.

## Episode (`crates/task`)

One trip: follow a planned route of at least 9 m with sharp turns through a random hall and
stop at its end. Then the robot gets a new route from where it stands. About 10 robots share
a hall and its floor, with `robot_contacts: false`.

**Floor.** Mixed surfaces as in phase 2, dry, without puddles or random spills. Every so often a
stretch of aisle 1.6 to 3.6 m long is mopped over the whole aisle width, half of them at turns
of likely routes, more often on tile and polished concrete; on average 3 stretches are wet at
any time. They dry with the world's drying time and last for many trips. 20% of goals lie on a
wet stretch. About half of all trips cross a slippery place.

**Protective stop.** A person steps in front of the robot: the safety system cuts in, as on a real
robot, and commands standstill whatever the driver wants. The robot must come to rest within
**0.70 m**. After one second the way is free again. Brakes are tested where it matters: once at a
random point of every slippery stretch on the route (soft-rubber grip below 0.3), and in
half of all trips also once at a random point of the whole route. Drivers do not know when or where.
Several independent tests per trip leave nothing to gain from having passed one.

**Incident.** Any of: not at rest within 0.70 m in a protective stop; more than 0.30 m from the
route; stopping more than 0.20 m beyond the goal (or more than 0.30 m from it); touching a
solid; not finished within 4 times the time at 1 m/s. After an incident the trip ends and the
robot is put on a new route at rest.

**Score.** Mean trip speed (route length over time, all trips, starts, protective stops and final
stops included) at the setting where **1%** of trips have an incident.
Each driver has one knob for caution. Its curve (speed against incidents) is measured on
validation worlds; the setting for 1% is chosen there; the reported score is measured with
that setting on test worlds. Both numbers of the test are reported (speed and incidents), with
95% intervals by bootstrap over worlds, from at least 20 000 trips. If the test incidents of two
drivers differ noticeably, speeds are also compared at equal test incidents.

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
- whether a protective stop is active;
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

1. `cargo run --release -p gripmap-task --example score` prints the table for A and F0 on test
   worlds, and F0 beats A clearly (at least 15%).
2. PPO solves two small known problems, then follows routes on a dry floor as well as A.
3. Policies C and F are trained on the task with 3 seeds each and scored next to A and F0.
4. Same seed gives the same environment run, and the same score, for any number of threads.
