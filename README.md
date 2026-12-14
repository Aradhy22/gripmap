# fleet_rl

Skid-steer robots learning to drive on floors with changing grip, in Rust.

Phase 1 of 6 is done (see `docs/PLAN.md`): one detailed robot, mixed floors and a live
warehouse viewer. There is no RL yet.

## Run

Needs Rust 1.97 or newer from [rustup](https://rustup.rs); the `cargo` packaged by Ubuntu
24.04 is too old.

```sh
python3 scripts/fetch_assets.py                         # once: textures and models, 61 MB
cargo run --release -p fleet-viewer                     # drive with WASD or arrows
cargo run --release -p fleet-viewer -- --demo --chase   # watch it slide on a puddle
cargo test --release                                    # all tests
cargo run --release -p fleet-sim --example friction_sweep
```

Viewer options: `--payload 0..40`, `--tyre soft|pu75|pu92|pneumatic`,
`--camera chase|orbit|plan|cinematic`, `--quality low|medium|high`.

The solid robot drives on the real floor. The blue translucent one gets the same
commands on dry concrete and appears when the two separate.

## Model

FR-1 is a 38.5 kg four-wheel skid-steer robot specified from real parts: maxon motors
and gearheads, ESCON drivers, a LiFePO4 battery and a Bosch IMU. `docs/ROBOT.md` lists
every parameter with its source.

Simulated: motor current, torque, heating and current limits; gearbox efficiency,
backlash and twist; battery charge and voltage sag; four tyre types with static and
sliding grip; weight transfer; encoder and IMU errors. The floor is flat.

Tyre values are estimates. Nothing has been validated on a physical robot.

There are no collisions yet: a robot that touches a rack or wall is put back at the start.

## Assets

Textures, models and lighting are from Poly Haven (CC0); fonts are under the SIL Open Font
License. See `assets/CREDITS.md`.
