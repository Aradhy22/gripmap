# gripmap

Skid-steer robots learning to drive on floors with changing grip, in Rust.

Warehouse robots must always be able to stop for a person. On a freshly mopped floor that takes
much longer, so a robot that does not know where the floor is slippery has to drive slowly
everywhere. The question of this project: **can robots that share what they feel about the
floor drive faster at the same safety?**

Phases 1 to 5 of 6 are done (see `docs/PLAN.md`): a detailed simulated robot, many halls at
once, a live warehouse viewer, trained drivers, a sensor that feels the floor through the wheels,
and a floor map that robots share. Mean speed when 1% of trips go wrong,
in halls never seen before (`docs/results/phase3/RESULTS.md`, `docs/results/phase4/RESULTS.md`,
`docs/results/phase5/RESULTS.md`):

| Driver | Knows the floor ahead | Speed |
|---|---|---|
| Tuned rules | no | 0.87 m/s |
| Learned policy | no | 0.89 m/s |
| **Learned policy with a learned grip sensor** | **only what its own wheels feel** | **1.07 m/s** |
| **The same with a map shared by 10 robots** | **what its own and the others' wheels felt** | **1.10 m/s** |
| Tuned rules | yes, perfectly | 1.11 m/s |
| Learned policy | yes, perfectly | 1.15 m/s |

Perfect knowledge does not exist on a real robot. Feeling the floor closes about three quarters of
the gap.

**Do robots drive faster when they warn each other? Yes, a little.** The same driver with the
reports of all 10 robots is 0.041 m/s faster (4%, 95% interval 0.030 to 0.059) than with only its
own. Against the best driver without any map the gain is 0.025 m/s (2.3%, 0.015 to 0.032), because
the map driver is weaker than that one when it has only its own map. A perfect map of the places
visited would bring 0.055 m/s. The map did not make the first metre of a wet stretch safer: the
gain is speed at equal safety.

## Run

Needs Rust 1.97 or newer from [rustup](https://rustup.rs); the `cargo` packaged by Ubuntu
24.04 is too old.

```sh
python3 scripts/fetch_assets.py                         # once: textures and models, 61 MB
cargo run --release -p gripmap-viewer                     # drive with WASD or arrows
cargo run --release -p gripmap-viewer -- --stage e         # two trained robots sharing a floor map (L: map on/off)
cargo run --release -p gripmap-viewer -- --demo --chase   # watch it slide on a puddle
cargo run --release -p gripmap-viewer -- --fleet          # 12 robots in traffic, click one
cargo test --release                                    # all tests
cargo run --release -p gripmap-sim --example value_of_grip  # is knowing the floor worth it?
cargo run --release -p gripmap-sim --example friction_sweep
```

Viewer options: `--payload 0..40`, `--tyre soft|pu75|pu92|pneumatic`,
`--camera chase|orbit|plan|cinematic`, `--quality low|medium|high`.

The solid robot drives on the real floor. The blue translucent one gets the same
commands on dry concrete and appears when the two separate.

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
