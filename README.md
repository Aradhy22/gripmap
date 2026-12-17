# gripmap

**Robots that warn each other about slippery floors.** A simulator, trained drivers and a benchmark, in Rust.

![Two robots share a floor map: the first one slides on a wet stretch and marks it, the second one slows down before it](docs/images/shared_map.gif)

*One robot slides on a freshly mopped stretch and reports it. The next one, which has never been there, slows down
before it. Blue: believed dry, orange: believed slippery. A real run of the trained driver, picked as a clear example.*

Warehouse robots must be able to stop for a person at any moment. On wet floor that takes much longer, so a robot that does
not know where the floor is slippery has to drive slowly everywhere. A camera sees water, not grip. The wheels feel grip,
but only where the robot already is. So: **can robots that share what they feel about the floor drive faster at the same safety?**

## Results

Mean speed over whole trips, in halls never used for training, at the setting chosen for 1% of trips with an incident (a stop that
takes too long, leaving the path, missing the goal). Every row is reproduced by `gripmap-bench table`.

| Driver | Knows about the floor | Speed | Incidents |
|---|---|---|---|
| Tuned rules | nothing | 0.864 m/s | 0.9% |
| Learned | nothing | 0.918 m/s | 1.1% |
| Tuned rules with the shared map | what 10 robots felt | 0.945 m/s | 0.7% |
| Learned, with a learned grip sensor | what its own wheels feel | 1.048 m/s | 0.8% |
| The same with a map of its own trips | what it felt before | 1.050 m/s | 0.9% |
| **The same with a map shared by 10 robots** | **what 10 robots felt** | **1.102 m/s** | **1.1%** |
| Learned, upper limit | the true grip ahead (not possible on a real robot) | 1.139 m/s | 0.3% |

- **Feeling the floor is the big step:** at equal incidents, about 21% faster than the same kind of driver without the sensor (1.07 against 0.89 m/s).
- **Sharing adds a little more:** 2.3% at equal incidents (95% interval 1.4 to 3.0%) over the best driver without a map. On a second set of fresh halls it was 4.1%.
- **Sharing beats remembering:** the same driver with only its own map is slower than with the shared one, on both sets of halls.

What did not work, also measured:

- The map did not make the first metre of a wet stretch safer. The gain is speed at equal safety.
- Two thirds of the wet stretches the map misses had not been visited by any robot yet. Having whoever mops announce the place makes them known, but the driver trained with that
  was no faster than the shared map alone (+0.003 m/s, interval -0.003 to +0.008).

**Limits.** Everything is simulation; nothing was tested on a real robot. Tyre grip values are estimates. The task was chosen because floor knowledge matters in it: for merely
following known routes the gain from knowing the floor is small. Details and intervals: [`docs/results`](docs/results).

## Run

Needs Linux, Rust 1.97 or newer from [rustup](https://rustup.rs) (the `cargo` packaged by Ubuntu 24.04 is too old), and for the 3D viewer
a GPU and these libraries:

```sh
sudo apt install pkg-config libasound2-dev libudev-dev libwayland-dev libxkbcommon-dev
```

The benchmark (no GPU needed):

```sh
cargo run --release -p gripmap-bench -- table --quick                # a rough check of the table above, some minutes
cargo run --release -p gripmap-bench -- table                        # all of it, about an hour
cargo run --release -p gripmap-bench -- score --exec "python3 examples/bench/driver.py"   # score your own driver
```

How to write a driver in Rust, as a policy file or in any other language: [`docs/BENCHMARK.md`](docs/BENCHMARK.md).

The viewer:

```sh
python3 scripts/fetch_assets.py                          # once: textures and models, 61 MB
cargo run --release -p gripmap-viewer -- --stage e       # two trained robots sharing a floor map (L: map on/off)
cargo run --release -p gripmap-viewer                    # drive yourself with WASD or arrows
cargo run --release -p gripmap-viewer -- --demo --chase  # watch it slide on a puddle
cargo run --release -p gripmap-viewer -- --fleet         # 12 robots in traffic, click one
```

Options: `--payload 0..40`, `--tyre soft|pu75|pu92|pneumatic`, `--camera chase|orbit|plan|cinematic`, `--quality low|medium|high`.
When you drive yourself, the solid robot is on the real floor; the blue translucent one gets the same commands on dry concrete and
appears when the two separate.

All tests: `cargo test --release --workspace`.

## How it works

| Part | What it does |
|---|---|
| [`crates/sim`](crates/sim) | The robot, floors and halls: 1 ms physics, about 690 000 robot steps per second on a 16-thread laptop |
| [`crates/task`](crates/task) | The task and its score, rule drivers, grip sensor, shared map |
| [`crates/train`](crates/train) | PPO written for this project; the same seed gives the same result for any number of threads |
| [`crates/bench`](crates/bench) | The benchmark |
| [`crates/viewer`](crates/viewer) | The 3D warehouse (Bevy) |

1. A small network reads the last 2 s of wheel speeds, motor currents and motion and estimates how slippery the floor is ([`docs/MEMORY.md`](docs/MEMORY.md)).
2. A second one looks back 2 s after the robot has passed a place and makes a report. Reports of all robots are merged into a map of 25 cm cells that forgets
   over about a minute ([`docs/SHARED_MAP.md`](docs/SHARED_MAP.md)).
3. The driver, trained by reinforcement learning, sees its route, its own sensor and the map ahead, and chooses the speed.

The task is in [`docs/TASK.md`](docs/TASK.md), the plan and all phases in [`docs/PLAN.md`](docs/PLAN.md). For each comparison of phases 5 and 6 the rule for deciding it was
written down before the results.

## Why not just use a camera?

A camera helps, but it sees water, not grip. How slippery a wet floor is depends on what is
under the water and on the robot: in this simulator wet concrete keeps a grip of about 0.5 and
wet polished floor about 0.1, and worn tyres lower both (typical values, not measurements). A thin
film after mopping is hard to see, a shiny dry floor looks wet, and oil or dust may not show
at all. The wheels measure grip directly, but only where the robot already is, which is why
the measurement is worth sharing. A camera would be a good extra input to the same map: an early
guess that the wheels then correct. This project has not tested one.

## Model

FR-1 is a 38.5 kg four-wheel skid-steer robot specified from real parts: maxon motors
and gearheads, ESCON drivers, a LiFePO4 battery and a Bosch IMU. `docs/ROBOT.md` lists
every parameter with its source.

Simulated: motor current, torque, heating and current limits; gearbox efficiency,
backlash and twist; battery charge and voltage sag; four tyre types with static and
sliding grip; weight transfer; encoder and IMU errors. The floor is flat.

Tyre values are estimates. Nothing has been validated on a physical robot.

Robots collide with each other, racks and walls through a rubber-bumper model
(`docs/FLEET.md`).

## Licence

The code, documents and trained models are licensed under either the [MIT licence](LICENSE-MIT) or the
[Apache License 2.0](LICENSE-APACHE), at your option. Contributions are taken under the same terms unless you say
otherwise.

Not ours: textures, models and lighting from Poly Haven and the person in the film clips by Quaternius (all CC0,
downloaded by `scripts/fetch_assets.py`, not in this repository), and the fonts Inter and JetBrains Mono (SIL Open Font
License 1.1). See `assets/CREDITS.md`.
