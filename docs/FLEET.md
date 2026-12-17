# Phase 2: many robots, many worlds

Many independent halls with differing FR-1 robots and floors, real collisions, fast enough to
train on and reproducible to the bit.

## Results (2026-12-15, Ryzen 7 7435HS, 8 cores, 16 threads)

| Check | Result |
|---|---|
| Robot control steps per second, 64 halls x 40 robots, hitting each other | 638 000 |
| Same, 256 halls x 10 robots, passing through each other (training setup) | 691 000 |
| Target | 1 000 000, not reached: 85% of the time is the tyre, gear and motor solver, and going further would need less accurate physics |
| Same result for any number of threads and on every run | bit-identical (1, 3, 4, 7, 16 threads) |
| Single robot unchanged since phase 1 | bit-identical over 24 drives of 60 s |
| One simulated hour, 40 robots, 7.1 million contacts | deepest contact 2.0 cm, nobody through a wall |
| Planted errors that the tests missed at first (14) | all caught now |
| Viewer, 1920 x 1003, high quality | 119 fps with 12 robots, 99 with 20 |

`cargo run --release -p gripmap-sim --example fleet_speed`, `--example traffic 12`.

The number of robots per hall is a means, not a goal (see `PLAN.md`): training uses about 10
robots per hall with `robot_contacts: false`, so that they learn about floors, not traffic.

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
| c | 2.0 kN s/m | estimate: see rebound below |
| mu_b | 0.5 | estimate, rubber on painted steel |
| Height of the bumper | 0.12 m | model |

Normal from the separating-axis test. One or two contact points share the force, so that
flat contacts resist rotation: each point takes a share in proportion to its
penetration, so nothing jumps when one point lifts off. Forces on a pair are equal and opposite at the same point.
All forces of a step come from the state at its start, so the order of robots does not matter.

The force enters `Robot` as an external wrench (force and yaw moment about the centre of
mass) in the implicit body solve. It also counts in the accelerometer, and in weight transfer
with its own lever arm (centre-of-mass height minus bumper height).

The bumper cannot pull, so the force is never negative. Rebound speed is then 0.29 of the
impact speed between two empty robots and 0.40 at a wall. Contact is noticed up to one
step late, which changes depth and rebound by up to about 15% at 3 m/s.
Friction is also limited to half of what would stop the sliding within one step.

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

    World::new(WorldConfig { robots, seed, split, hall, robot_contacts }) -> World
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

Measured, 10 random halls of 24 x 16 m, 10 simulated minutes each:

| Robots | Goals per robot and minute | Goals per minute, whole hall | Contacts per robot and minute | Blocked over 30 s |
|---|---|---|---|---|
| 6 | 3.1 | 19 | 0.9 | none |
| 12 | 2.4 | 29 | 1.9 | none |
| 20 | 1.8 | 35 | 3.0 | none |
| 40 | 0.7 | 28 | about 7 | up to 2.5% |

Above about 20 robots the hall is full and more robots deliver less.

## Viewer

`--fleet [N]` (default 12, at most 20) shows N robots with random parameters in the warehouse,
driven by the traffic code. Click or `[` and `]` select a robot; cameras and cards follow it.
WASD takes it over until 3 s after the last key. Rings on the floor: orange selected, yellow
slipping, red overloaded. The Fleet card leads with slipping; the map shows all robots,
recent slips and contacts. Without `--fleet` there is one robot and its dry-floor ghost, as in
phase 1, except that it now bumps into things instead of being put back.
