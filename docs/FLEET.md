# Phase 2: many robots, many worlds

Goal: 64 independent halls with 40 FR-1 robots each, every robot and floor slightly
different, with real collisions, fast enough to train on and reproducible to the bit.

## Done-check

1. `cargo run --release -p fleet-sim --example fleet_speed` prints robot control steps per
   second for 64 x 40 robots that are really driving and colliding. Target 1 million.
2. Final state of every world is bit-identical for 1, 4 and 16 threads, and for the same
   seed on every run.
3. Collision tests pass against hand calculations (below).
4. `fleet-viewer --fleet 40` shows 40 robots driving in the warehouse at 60 fps or more.

The physics of a single robot must not change: all phase 1 tests stay as they are. If
1 million steps needs less accurate physics, keep the physics and report the real number.

## Hall (`sim/src/hall.rs`)

`Rect` (moved here from the viewer) and `Hall { size, solids: Vec<Rect> }`, walls at the
edges. A uniform grid of solids gives the few candidates near a robot. `Hall::random(seed)`
makes training halls: 24 x 16 m, 2 to 4 rows of racks along x or y with aisles of at least
2.2 m, some loose pallets and columns, all free space connected for a robot's footprint.

## Contact (`sim/src/contact.rs`)

Robots are oriented boxes, half extents 0.38 x 0.30 m, with a rubber bumper all round.
Contact between two boxes, and between a box and a solid or wall, is a spring and damper:

    F_n = max(0, k d + c v_n)     d penetration, v_n closing speed along the normal
    F_t = opposite to sliding, at most mu_b F_n, smoothed near zero speed

| Parameter | Value | Source |
|---|---|---|
| k | 200 kN/m | estimate: 3 m/s head-on between two robots compresses it about 2 cm |
| c | 2.0 kN s/m | estimate: rebound speed about 0.16 of impact speed between robots, 0.3 at a wall |
| mu_b | 0.5 | estimate, rubber on painted steel |
| Height of the bumper | 0.12 m | model |

Normal from the separating-axis test. One or two contact points share the force, so that
flat contacts resist rotation. Forces on a pair are equal and opposite at the same point.
All forces of a step come from the state at its start, so the order of robots does not matter.

The force enters `Robot` as an external wrench (force and yaw moment about the centre of
mass) in the implicit body solve. It also counts in the accelerometer, and in weight transfer
with its own lever arm (centre-of-mass height minus bumper height).

Broad phase once per control step with a margin for the distance covered in it; exact
tests every physics step for the pairs found.

## Variety (`sim/src/variety.rs`)

Everything from one seed: world seed, then robot seed, so that robot 7 of world 12 can be
recreated alone. Uniform ranges around the values in ROBOT.md:

| Quantity | Training range |
|---|---|
| Payload | none (30%), else 2-40 kg, offset +-0.08 m |
| Tyre type | all four, equally |
| Tyre wear (grip) | 0.75-1.05 |
| Bristle stiffness, rolling resistance | x 0.5-2, x 0.6-1.6 |
| Static over sliding grip | 1.0-1.25 |
| Wheel radius | +-2% per robot |
| Motor torque constant, resistance | +-5% per wheel side, +-10% |
| Gear efficiency, drag | 0.62-0.80, x 0.5-2 |
| Battery charge | 0.25-1.0 |
| Command delay | 0-60 ms |
| IMU offsets and noise | as in `sensors.rs` |
| Floor grip, per surface and world | x 0.8-1.2 |
| Drying time | 60-600 s |
| Spills during a run | one every 20-120 s, radius 0.3-1.2 m, on free floor |

`Split::Train` and `Split::Test` never share a world seed. Test worlds can also be drawn
`Harder`: wear 0.6-0.75, floor grip x 0.65-0.8, payload 30-50 kg, delay 60-100 ms.

## World (`sim/src/world.rs`)

    World::new(WorldConfig { robots, seed, split, hall }) -> World
    world.step(&[Command])          one control step for every robot
    world.contacts()                contacts of the last step: who, with what, peak force
    Worlds::new(...)                many worlds; step() runs them in parallel with rayon

A robot that is stuck or whose battery is empty stays in the world: that is data too.
Resetting a robot or a world is an explicit call. Robots start at random free poses with
at least 0.5 m between them.

## Traffic (`sim/src/traffic.rs`)

Scripted drivers, so that robots have somewhere to go before there is a policy. They also
give phase 3 its paths, and become part of the baseline.

- Route: A* on a 0.25 m grid of free space for the footprint, shortcut where the line is
  clear, then corners rounded. Goals are random free points at least 4 m away.
- Following: pure pursuit, speed limited by curvature and by distance to the goal.
- Giving way: slow and stop for a robot in the path ahead; the lower index goes first.
  Blocked for more than 3 s: back up briefly and plan a new route around the blocker.
- Uses true poses. Estimating position is not part of this project.

Wanted: in 10 simulated minutes with 40 robots, most robots keep reaching goals, and fewer
than 5% are blocked for more than 30 s at any time. Report the numbers.

## Viewer

`--fleet N` shows N robots with random parameters in the existing warehouse, driven by the
traffic code. Full model for the selected robot and those near the camera, low detail for
the rest. Click or keys select a robot; cameras and cards follow it. One extra card
for the fleet: goals reached, sliding now, overloaded now, contacts in the last minute. The
map shows all robots. Pouring water works as before. Without `--fleet` the viewer is as in
phase 1, except that robots now bump into things instead of being put back.
