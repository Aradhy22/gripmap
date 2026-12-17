//! Phase 2: collisions, halls, variety and determinism, checked against hand
//! calculations where there are any.

use gripmap_sim::contact::{Body2, ContactParams, manifold, respond};
use gripmap_sim::hall::{Hall, ROBOT_HALF, ROBOT_RADIUS, Rect};
use gripmap_sim::rng::Rng;
use gripmap_sim::robot::{MAX_ITERATIONS, Robot};
use gripmap_sim::sensors::Imu;
use gripmap_sim::variety::{self, RobotSpec, Split};
use gripmap_sim::world::{RandomDriver, World, WorldConfig, Worlds};
use gripmap_sim::*;
use std::f32::consts::PI;

// --- helpers --------------------------------------------------------------

/// A robot with no tyre grip at all: it only collides.
fn tyreless() -> RobotSpec {
    let mut params = RobotParams::fr1();
    params.tyre.wear = 0.0;
    spec(params)
}

fn spec(params: RobotParams) -> RobotSpec {
    RobotSpec { params, delay_steps: 0, charge: 1.0, imu: Imu::new(50.0, &mut Rng::new(1)) }
}

fn plain_floor(hall: &Hall) -> Floor {
    Floor::uniform(hall.size.0, hall.size.1, Surface::Concrete)
}

/// World with the given robots at (x, y, yaw) in a hall.
fn world_of(hall: Hall, robots: Vec<(RobotSpec, (f32, f32, f32))>) -> World {
    let floor = plain_floor(&hall);
    let (specs, poses): (Vec<_>, Vec<_>) = robots.into_iter().unzip();
    World::from_parts(hall, floor, specs, Some(poses), 1)
}

fn idle(n: usize) -> Vec<Command> {
    vec![Command::default(); n]
}

/// Linear momentum, angular momentum about the origin and kinetic energy of
/// the bodies alone (world frame).
fn motion(robots: &[Robot]) -> ((f32, f32), f32, f32) {
    let (mut px, mut py, mut l, mut e) = (0.0, 0.0, 0.0, 0.0);
    for r in robots {
        let b = Body2::of_robot(r);
        let m = r.params.body.mass;
        let i = r.params.body.yaw_inertia;
        px += m * b.vel.0;
        py += m * b.vel.1;
        l += m * (b.com.0 * b.vel.1 - b.com.1 * b.vel.0) + i * b.omega;
        e += 0.5 * m * (b.vel.0 * b.vel.0 + b.vel.1 * b.vel.1) + 0.5 * i * b.omega * b.omega;
    }
    ((px, py), l, e)
}

fn big_empty() -> Hall {
    Hall::empty((12.0, 12.0))
}

// --- 1. head-on contact -----------------------------------------------------

/// Closed form for `m x'' + c x' + k x = 0` entered at speed 1 with the
/// bumper unable to pull: the contact ends when the force `k x + c x'`
/// reaches zero, still compressed. Returns (rebound speed over approach speed,
/// deepest compression per unit approach speed).
fn oscillator(cp: &ContactParams, m_red: f32) -> (f32, f32) {
    let zeta = cp.damping / (2.0 * (cp.stiffness * m_red).sqrt());
    let root = (1.0 - zeta * zeta).sqrt();
    let omega = (cp.stiffness / m_red).sqrt();
    // x = e^(-zeta w t) sin(wd t) / wd, deepest where tan(wd t) = root / zeta.
    let depth = (-zeta / root * (root / zeta).atan()).exp() / omega;
    // Force zero when x + 2 zeta x' / w = 0: tan(theta) = -2 zeta root / (1 - 2 zeta^2).
    let theta = (-2.0 * zeta * root).atan2(1.0 - 2.0 * zeta * zeta);
    let theta = if theta < 0.0 { theta + PI } else { theta };
    let rebound = -(-zeta / root * theta).exp() * (theta.cos() - zeta / root * theta.sin());
    (rebound, depth)
}

/// Fine independent integration (0.01 ms, semi-implicit) of the same contact,
/// to check the closed form: returns (rebound, depth) per unit approach speed.
fn integrate(cp: &ContactParams, m_red: f32) -> (f32, f32) {
    let dt = 1e-5f64;
    let (k, c, m) = (cp.stiffness as f64, cp.damping as f64, m_red as f64);
    let (mut x, mut v, mut deepest) = (0.0f64, 1.0f64, 0.0f64); // v: closing speed
    loop {
        let f = k * x + c * v;
        if f <= 0.0 {
            break;
        }
        v -= f / m * dt;
        x += v * dt;
        deepest = deepest.max(x);
    }
    (-v as f32, deepest as f32)
}

/// Two robots head-on (`wall = false`) or one against a wall, with the boxes
/// first overlapping `overlap` of a physics step's travel after the start of a
/// step. Returns (deepest penetration, rebound / approach, momentum error).
fn hit(approach: f32, overlap: f32, wall: bool) -> (f32, f32, f32) {
    let travel = approach * MAX_STEP * (40.0 - overlap);
    let mut world = if wall {
        let x = 6.0 - ROBOT_HALF.0 - travel;
        world_of(big_empty(), vec![(tyreless(), (x, 0.0, 0.0))])
    } else {
        let gap = ROBOT_HALF.0 * 2.0 + travel;
        world_of(
            big_empty(),
            vec![(tyreless(), (-gap / 2.0, 0.0, 0.0)), (tyreless(), (gap / 2.0, 0.0, PI))],
        )
    };
    let n = world.robots().len();
    for i in 0..n {
        world.robot_mut(i).set_velocity(if wall { approach } else { approach / 2.0 }, 0.0, 0.0);
    }
    let mut deepest = 0.0f32;
    for _ in 0..60 {
        world.step(&idle(n));
        deepest = world.contacts().iter().map(|c| c.depth).fold(deepest, f32::max);
    }
    let a = Body2::of_robot(world.robot(0));
    if wall {
        return (deepest, -a.vel.0 / approach, 0.0);
    }
    let b = Body2::of_robot(world.robot(1));
    let momentum = motion(world.robots()).0;
    (deepest, (b.vel.0 - a.vel.0) / approach, momentum.0.hypot(momentum.1))
}

#[test]
fn head_on_and_wall_contact_match_the_clamped_spring_damper() {
    let cp = ContactParams::default();
    let m = RobotParams::fr1().body.mass;
    let mut worst: f32 = 0.0;
    for wall in [false, true] {
        let m_red = if wall { m } else { m / 2.0 };
        let (e, d) = oscillator(&cp, m_red);
        // The closed form agrees with an independent fine integration.
        let (e_num, d_num) = integrate(&cp, m_red);
        assert!(
            (e - e_num).abs() < 2e-3 * e && (d - d_num).abs() < 2e-3 * d,
            "{e} {e_num} {d} {d_num}"
        );
        eprintln!("wall {wall}: hand rebound {e}, depth per m/s {d}");
        for approach in [0.5f32, 1.0, 2.0, 3.0] {
            // The contact starts at the beginning of a step: the textbook
            // initial condition. Momentum is zero before and must stay so.
            let (depth, rebound, momentum) = hit(approach, 0.02, wall);
            assert!(momentum < 1e-4 * m * approach, "momentum {momentum}");
            eprintln!(
                "wall {wall} approach {approach}: depth {depth} vs {}, rebound {rebound} vs {e}",
                d * approach
            );
            assert!(
                (depth - d * approach).abs() < 0.05 * d * approach,
                "wall {wall} approach {approach}: depth {depth} vs {}",
                d * approach
            );
            assert!(
                (rebound - e).abs() < 0.05 * e,
                "wall {wall} {approach}: rebound {rebound} vs {e}"
            );
            // Overlap noticed late, up to one step after it began: the first
            // step's damping impulse is missing, so the answer drifts. This is
            // the price of detecting contact once per 1 ms step.
            for late in [0.5, 0.98] {
                let (depth, rebound, _) = hit(approach, late, wall);
                worst =
                    worst.max((depth / (d * approach) - 1.0).abs()).max((rebound / e - 1.0).abs());
            }
        }
    }
    eprintln!("worst error when the overlap is noticed up to a step late: {worst}");
    assert!(worst < 0.16, "worst error {worst}");
}

// --- 2. off-centre hit ------------------------------------------------------

#[test]
fn off_centre_hit_conserves_linear_and_angular_momentum() {
    let mut worst = (0.0f32, 0.0f32);
    for (offset, yaw_b) in [(0.25f32, 0.0f32), (0.45, 0.0), (0.3, 0.4)] {
        let mut world = world_of(
            big_empty(),
            vec![
                (tyreless(), (-2.0, 0.3, 0.1)),
                (tyreless(), (-2.0 + 0.9 + ROBOT_HALF.0, 0.3 + offset, yaw_b)),
            ],
        );
        world.robot_mut(0).set_velocity(1.8, 0.0, 0.0);
        let ((px, py), l, e0) = motion(world.robots());
        let mut spun = 0.0f32;
        for _ in 0..80 {
            world.step(&idle(2));
            spun = spun.max(world.robot(0).yaw_rate.abs().max(world.robot(1).yaw_rate.abs()));
        }
        let ((qx, qy), l2, e1) = motion(world.robots());
        let p = (px * px + py * py).sqrt();
        let dp = ((qx - px).powi(2) + (qy - py).powi(2)).sqrt() / p;
        let dl = (l2 - l).abs() / l.abs();
        eprintln!("offset {offset}: dp {dp:e}, dL {dl:e}, spin {spun}, energy {e0} -> {e1}");
        assert!(spun > 0.1, "an off-centre hit must spin the robots");
        worst = (worst.0.max(dp), worst.1.max(dl));
        assert!(e1 <= e0 * (1.0 + 1e-4));
    }
    assert!(worst.0 < 2e-3, "linear momentum drift {}", worst.0);
    assert!(worst.1 < 4e-3, "angular momentum drift {}", worst.1);
}

// --- 3. no energy from contact ----------------------------------------------

#[test]
fn contact_never_adds_energy_in_ten_thousand_random_collisions() {
    let hall = Hall::empty((60.0, 60.0));
    let tiny_floor = || Floor::uniform(2.0, 2.0, Surface::Concrete);
    let mut rng = Rng::new(2024);
    let (mut worst_ratio, mut collided, mut gains, mut mean_ratio) = (0.0f32, 0, 0, 0.0f32);
    let mut total = 0;
    while total < 10_000 {
        // A pair at a random relative pose, not overlapping, driving at each other.
        let yaw_a = rng.range(-PI, PI);
        let yaw_b = rng.range(-PI, PI);
        let bearing = rng.range(-PI, PI);
        let dist = rng.range(0.8, 1.5);
        let pose_b = (dist * bearing.cos(), dist * bearing.sin());
        let a = Body2::of_robot(&Robot::new(RobotParams::fr1(), 0.0, 0.0, yaw_a));
        let b = Body2::of_robot(&Robot::new(RobotParams::fr1(), pose_b.0, pose_b.1, yaw_b));
        if manifold(&a, &b).is_some() {
            continue;
        }
        total += 1;
        let mut world = World::from_parts(
            hall.clone(),
            tiny_floor(),
            vec![tyreless(), tyreless()],
            Some(vec![(0.0, 0.0, yaw_a), (pose_b.0, pose_b.1, yaw_b)]),
            1,
        );
        for (i, towards) in [(0, bearing), (1, bearing + PI)] {
            let (sp, dir) = (rng.range(0.2, 3.0), towards + rng.range(-0.8, 0.8));
            let yaw = world.robot(i).yaw;
            let (vx, vy) = (sp * dir.cos(), sp * dir.sin());
            // world velocity -> body frame
            let (s, c) = yaw.sin_cos();
            world.robot_mut(i).set_velocity(
                c * vx + s * vy,
                -s * vx + c * vy,
                rng.range(-1.5, 1.5),
            );
        }
        let e0 = motion(world.robots()).2;
        let mut touched = false;
        for _ in 0..40 {
            world.step(&idle(2));
            touched |= !world.contacts().is_empty();
        }
        // After 0.8 s the pair is apart again (nothing is pushing).
        let e1 = motion(world.robots()).2;
        collided += touched as usize;
        gains += (e1 / e0 > 1.0 + 1e-6) as usize;
        mean_ratio += e1 / e0;
        worst_ratio = worst_ratio.max(e1 / e0);
    }
    eprintln!(
        "{collided} of {total} pairs touched; energy after / before: mean {}, highest {worst_ratio}, \
         {gains} above 1 + 1e-6",
        mean_ratio / total as f32
    );
    assert!(collided > 5_000);
    // A contact is noticed up to one step (v dt) after it began, and the spring
    // then holds energy 1/2 k d^2 that was never put into it: at most about
    // 1e-4 of the kinetic energy here. Anything much beyond that would be a bug.
    assert!(worst_ratio <= 1.0 + 2e-4, "energy grew by {worst_ratio}");
    assert!(mean_ratio / (total as f32) < 0.9, "contacts must dissipate on average");
}

// --- 4. friction -------------------------------------------------------------

#[test]
fn glancing_hit_at_a_wall_loses_at_most_mu_times_the_normal_impulse() {
    let m = RobotParams::fr1().body.mass;
    let mu = ContactParams::default().friction;
    let mut saturated = 0;
    for (yaw, vn, vt) in
        [(0.0f32, 0.4f32, 1.5f32), (0.3, 0.8, 2.0), (-0.5, 0.6, 1.2), (1.2, 0.6, -1.0)]
    {
        // Wall on the right (x = 6 .. 7).
        let mut world = world_of(big_empty(), vec![(tyreless(), (5.3, 0.0, yaw))]);
        let (s, c) = yaw.sin_cos();
        world.robot_mut(0).set_velocity(c * vn + s * vt, -s * vn + c * vt, 0.0);
        let mut impulse = 0.0;
        for _ in 0..80 {
            world.step(&idle(1));
            impulse += world.contacts().iter().map(|c| c.impulse).sum::<f32>();
        }
        let v = Body2::of_robot(world.robot(0)).vel;
        let net = m * (vn - v.0);
        let lost = m * (vt - v.1).abs();
        eprintln!(
            "yaw {yaw}: normal impulse {impulse} (from velocity {net}), tangential loss {lost}, bound {}",
            mu * impulse
        );
        assert!(v.0 < 0.0, "robot must bounce back off the wall");
        assert!((net - impulse).abs() <= 0.01 * impulse, "impulses disagree");
        assert!(lost <= mu * impulse * 1.005, "loss {lost} exceeds mu * impulse {}", mu * impulse);
        if lost > 0.5 * mu * impulse {
            saturated += 1;
        }
    }
    assert!(saturated >= 2, "friction should be near its limit in glancing hits");
}

// --- 5. pushing a wall -------------------------------------------------------

#[test]
fn robot_pushing_a_wall_at_full_power_settles_by_the_static_compression() {
    let mut params = RobotParams::fr1();
    params.tyre.static_ratio = 1.0; // sliding wheels see no Stribeck peak anyway
    let robot_mass = params.body.mass;
    let mut world = world_of(big_empty(), vec![(spec(params.clone()), (4.5, 0.0, 0.0))]);
    let command = [Command { linear: 3.0, angular: 0.0 }]; // far above the wheel speed limit
    let mut depths = Vec::new();
    let mut currents = [0.0f32; 4];
    for step in 0..400 {
        world.step(&command);
        if step >= 300 {
            depths.push(world.contacts().iter().map(|c| c.depth).fold(0.0, f32::max));
            for (sum, motor) in currents.iter_mut().zip(&world.robot(0).motors) {
                *sum += motor.current / 100.0;
            }
        }
    }
    // Hand values. Friction on concrete, dry, with the PU 75A tyre. Spinning
    // wheels on a stationary robot: rolling carries the bristles out of the
    // patch, so a wheel gives mu N / (1 + kappa mu / sigma0). The wall pushes
    // at bumper height and the tyres at the floor, which tips load to the
    // rear by F h_bumper / (m g) of the wheelbase: solve for the thrust F.
    let c = world.floor().contact(0.0, 0.0, 0.0);
    let p = &params;
    let grip = c.mu_dry * p.tyre.dry * p.tyre.wear;
    let weight = robot_mass * 9.81;
    let wheel = |n: f32| {
        let mu = grip * (n / 94.0).powf(-p.tyre.load_exponent);
        n * mu / (1.0 + p.tyre.rolling_rate() * mu / p.tyre.sigma0)
    };
    let (mut thrust, mut loads) = (250.0f32, [0.0f32; 2]);
    for _ in 0..60 {
        let shift = (p.body.com.0 - thrust * ContactParams::default().bumper_height / weight)
            / p.half_wheelbase;
        loads = [weight / 4.0 * (1.0 + shift), weight / 4.0 * (1.0 - shift)];
        thrust = 2.0 * (wheel(loads[0]) + wheel(loads[1]));
    }
    let compression = thrust / 200e3; // the table in docs/FLEET.md
    let (min, max) = depths.iter().fold((f32::MAX, 0.0f32), |(a, b), &d| (a.min(d), b.max(d)));
    eprintln!(
        "thrust {thrust} N, loads {loads:?}, compression {compression} m, measured {min}..{max} m"
    );
    assert!(max <= compression * 1.02, "depth {max} beyond static compression {compression}");
    assert!(min >= compression * 0.97, "depth {min} well short of {compression}");
    assert!(max - min < 0.01 * compression, "not steady: {min}..{max}");
    // Motor current from the wheel torque r F + rolling, through the gear:
    // T = eta n Kt I - n Kt I0 - drag.
    let k = p.motor.torque_constant * p.gear.ratio;
    for i in 0..4 {
        let n = loads[i / 2];
        let torque = p.wheel_radius * wheel(n) + (p.tyre.rolling + c.rolling) * n * p.wheel_radius;
        let hand = (torque + k * p.motor.no_load_current + p.gear.drag) / (p.gear.efficiency * k);
        eprintln!("motor {i}: {} A, hand {hand} A", currents[i]);
        assert!((currents[i] - hand).abs() < 0.04 * hand, "motor {i}: {} vs {hand}", currents[i]);
        assert!(currents[i] < p.driver.current_limit);
    }
    let v = world.robot(0);
    assert!(v.velocity().0.abs() < 1e-3 && v.yaw_rate.abs() < 1e-2, "robot is not at rest");
}

/// The explicit contact force must be stable at 1 ms for the lightest robot,
/// in hard hits, and for a robot pressed against a wall by others.
#[test]
fn contact_is_stable_for_the_lightest_robot_and_for_a_robot_pressed_by_others() {
    let k = ContactParams::default().stiffness;
    let m = RobotParams::fr1().body.mass; // the lightest: no payload
    // Hard hits: 6 m/s into a wall and 8 m/s head-on, far beyond what robots do.
    for speed in [6.0f32, 8.0] {
        let mut world = world_of(big_empty(), vec![(tyreless(), (5.0, 0.0, 0.0))]);
        world.robot_mut(0).set_velocity(speed, 0.0, 0.0);
        let mut deepest = 0.0f32;
        for _ in 0..60 {
            world.step(&idle(1));
            deepest = world.contacts().iter().map(|c| c.depth).fold(deepest, f32::max);
        }
        let v = Body2::of_robot(world.robot(0)).vel;
        let bound = speed * (m / k).sqrt();
        eprintln!(
            "{speed} m/s into a wall: depth {deepest} (undamped bound {bound}), leaves at {}",
            v.0
        );
        assert!(deepest < bound && v.0.is_finite() && v.0 < 0.0 && v.0.abs() < 0.5 * speed);
    }
    // Five robots in a row all drive at full power into a wall: the first is
    // pressed by four others. Each pushes with the same thrust T, so the wall
    // takes 5 T and every contact settles: no creeping through, no jitter.
    let params = RobotParams::fr1();
    let single = {
        let mut world = world_of(big_empty(), vec![(spec(params.clone()), (4.5, 0.0, 0.0))]);
        for _ in 0..300 {
            world.step(&[Command { linear: 3.0, angular: 0.0 }]);
        }
        world.contacts()[0].depth
    };
    let poses = (0..5).map(|i| (3.2 - 0.9 * i as f32, 0.0, 0.0)).collect::<Vec<_>>();
    let mut world =
        world_of(big_empty(), poses.into_iter().map(|p| (spec(params.clone()), p)).collect());
    let commands = vec![Command { linear: 3.0, angular: 0.0 }; 5];
    let mut wall = Vec::new();
    for step in 0..500 {
        world.step(&commands);
        if step >= 400 {
            wall.push(
                world
                    .contacts()
                    .iter()
                    .filter(|c| matches!(c.other, gripmap_sim::world::Other::Wall(_)))
                    .map(|c| c.depth)
                    .fold(0.0, f32::max),
            );
        }
    }
    let (lo, hi) = wall.iter().fold((f32::MAX, 0.0f32), |(a, b), &d| (a.min(d), b.max(d)));
    eprintln!(
        "one robot: {single} m; five in a row: wall depth {lo}..{hi} m, ratio {}",
        hi / single
    );
    assert!((hi / single - 5.0).abs() < 0.05 * 5.0, "wall should take five thrusts");
    assert!(hi - lo < 0.01 * hi, "jitter {lo}..{hi}");
    for r in world.robots() {
        assert!(r.velocity().0.abs() < 1e-3 && r.settled);
    }
}

// --- 6. flat against corner contact ---------------------------------------------

/// Contact of a robot with a wall at x = 6; returns the moment about the robot's centre.
fn wall_moment(yaw: f32, front_depth: f32) -> (f32, f32) {
    let wall = Rect::new(6.0, -6.0, 7.0, 6.0);
    let mut robot = Robot::new(RobotParams::fr1(), 0.0, 0.0, yaw);
    // Slide the robot along x until its deepest corner is `front_depth` into the wall.
    let reach = ROBOT_HALF.0 * yaw.cos().abs() + ROBOT_HALF.1 * yaw.sin().abs();
    robot.x = 6.0 - reach + front_depth;
    let body = Body2::of_robot(&robot);
    let r = respond(&body, &Body2::fixed(&wall), &ContactParams::default(), MAX_STEP)
        .expect("in contact");
    // The wall is `b`: the force on the robot is minus the force on b.
    (-r.force_on_b.0, r.moment_a)
}

#[test]
fn flat_contact_resists_rotation_and_corner_contact_rotates_the_robot_flush() {
    let k = ContactParams::default().stiffness;
    // Flat: tilted by a small angle, the two front corners are at depth d0 +- 0.3 sin(a).
    let (d0, alpha) = (0.004f32, 0.004f32);
    let (force, moment) = wall_moment(alpha, d0 + ROBOT_HALF.1 * alpha.sin());
    // Corner depths along the wall normal: front face points are (0.38, +-0.30) in the body.
    let (c, s) = (alpha.cos(), alpha.sin());
    let reach = ROBOT_HALF.0 * c + ROBOT_HALF.1 * s;
    let x_robot = 6.0 - reach + d0 + ROBOT_HALF.1 * s;
    let corner = |sy: f32| {
        (
            x_robot + ROBOT_HALF.0 * c - sy * ROBOT_HALF.1 * s,
            sy * ROBOT_HALF.1 * c + ROBOT_HALF.0 * s,
        )
    };
    let depth = |sy: f32| corner(sy).0 - 6.0;
    let (d_left, d_right) = (depth(1.0), depth(-1.0));
    // Each point carries k d / (d1 + d2) of the stiffness (docs/FLEET.md: shared).
    let expected_force = k * (d_left * d_left + d_right * d_right) / (d_left + d_right);
    let expected_moment = [(1.0, d_left), (-1.0, d_right)]
        .iter()
        .map(|&(sy, d)| {
            let (px, py) = corner(sy);
            let f = -k * d * d / (d_left + d_right); // push back, -x
            let (cx, cy) =
                Body2::of_robot(&Robot::new(RobotParams::fr1(), x_robot, 0.0, alpha)).com;
            (px - cx) * 0.0 - (py - cy) * f
        })
        .sum::<f32>();
    eprintln!("flat: force {force} vs {expected_force}; moment {moment} vs {expected_moment}");
    assert!((force + expected_force).abs() < 0.01 * expected_force);
    assert!((moment - expected_moment).abs() < 0.03 * expected_moment.abs());
    // Positive tilt (counter-clockwise) pushes one corner in more: the wall turns it back.
    assert!(moment < 0.0, "a counter-clockwise tilt must meet a clockwise moment");
    assert!(moment.abs() > 0.05 * k * 0.09 * alpha, "flat contact must resist rotation");

    // Corner: a robot at 30 degrees touches with one corner. The wall's push at
    // that corner turns it towards flush: clockwise for a positive yaw.
    let (force, moment) = wall_moment(0.5, 0.01);
    assert!(force < 0.0 && moment < 0.0, "force {force}, moment {moment}");
    let (_, moment) = wall_moment(-0.5, 0.01);
    assert!(moment > 0.0);

    // And dynamically: hit the wall at 20 degrees, the yaw goes towards zero.
    for yaw in [0.35f32, -0.35] {
        let mut world = world_of(big_empty(), vec![(tyreless(), (5.3, 0.0, yaw))]);
        world.robot_mut(0).set_velocity(1.0, 0.0, 0.0);
        let mut turned = 0.0f32;
        for _ in 0..100 {
            world.step(&idle(1));
            if !world.contacts().is_empty() {
                turned += world.robot(0).yaw_rate * 0.02 * yaw.signum();
            }
        }
        assert!(turned < -0.02, "yaw {yaw}: turned {turned} (should move towards flush)");
    }
}

// --- 7. no tunnelling ----------------------------------------------------------

#[test]
fn robots_at_two_metres_per_second_never_pass_through_the_thinnest_solid() {
    // The thinnest solid of the random halls is a 0.4 m column; also a 0.1 m wall.
    let solids = [Rect::new(-0.2, -0.2, 0.2, 0.2), Rect::new(-0.05, -2.0, 0.05, 2.0)];
    let loaded = RobotParams::fr1().with_payload(40.0, 0.0, 0.0);
    for solid in solids {
        for params in [RobotParams::fr1(), loaded.clone()] {
            for degrees in (0..360).step_by(5) {
                let a = (degrees as f32).to_radians();
                let (c, s) = (a.cos(), a.sin());
                let hall = Hall::new((20.0, 20.0), vec![solid]);
                let mut world =
                    world_of(hall, vec![(spec(params.clone()), (-2.5 * c, -2.5 * s, a))]);
                world.robot_mut(0).set_velocity(2.0, 0.0, 0.0);
                let command = [Command { linear: 2.0, angular: 0.0 }];
                let mut deepest = 0.0f32;
                for _ in 0..200 {
                    world.step(&command);
                    deepest = world.contacts().iter().map(|c| c.depth).fold(deepest, f32::max);
                    // The centre of a 0.6 x 0.76 m robot stays at least 0.24 m
                    // from the solid unless the box is pushed 0.06 m in.
                    let r = world.robot(0);
                    let clear = solid.distance(r.x, r.y);
                    assert!(clear > 0.2, "{degrees} deg: centre {clear} m from the solid");
                }
                assert!(deepest > 0.0, "{degrees} deg: no contact at all");
                assert!(deepest < 0.06, "{degrees} deg: depth {deepest}");
            }
        }
    }
}

// --- 8. broad phase --------------------------------------------------------------

#[test]
fn broad_phase_misses_no_contact_in_long_random_runs() {
    let mut touches = 0;
    for seed in 0..3u64 {
        let mut world = World::new(WorldConfig {
            robots: 40,
            seed: variety::world_seed(7, Split::Train, seed),
            split: Split::Train,
            hall: None,
            robot_contacts: true,
            puddles: true,
        });
        world.set_audit(true);
        let mut driver = RandomDriver::new(seed, 40);
        for _ in 0..1500 {
            world.step(driver.commands());
            touches += world.contacts().len();
        }
        assert_eq!(world.missed_contacts(), 0, "world {seed}");
    }
    eprintln!("{touches} robot contacts in 3 x 30 s");
    assert!(touches > 3000, "the test needs collisions to mean anything");
}

// --- 9. variety ------------------------------------------------------------------

fn base_tyre(spec: &RobotSpec) -> TyreParams {
    TyreParams::new(spec.params.tyre.kind)
}

fn check_ranges(spec: &RobotSpec, split: Split) {
    let p = &spec.params;
    let harder = split == Split::Harder;
    let within = |v: f32, lo: f32, hi: f32, what: &str| {
        assert!(v >= lo - 1e-5 && v <= hi + 1e-5, "{what} = {v} outside {lo}..{hi}");
    };
    let m = p.payload.mass;
    if harder {
        within(m, 30.0, 50.0, "payload");
    } else {
        assert!(m == 0.0 || (2.0..=40.0).contains(&m), "payload {m}");
    }
    if m > 0.0 {
        within(p.payload.x, -0.08, 0.08, "payload x");
        within(p.payload.y, -0.08, 0.08, "payload y");
    }
    let t = &p.tyre;
    let b = base_tyre(spec);
    within(t.wear, if harder { 0.6 } else { 0.75 }, if harder { 0.75 } else { 1.05 }, "wear");
    within(t.sigma0 / b.sigma0, 0.5, 2.0, "bristle stiffness");
    within(t.rolling / b.rolling, 0.6, 1.6, "rolling resistance");
    within(t.static_ratio, 1.0, 1.25, "static ratio");
    within(p.wheel_radius / p.nominal_wheel_radius, 0.98, 1.02, "wheel radius");
    assert_eq!(p.nominal_wheel_radius, 0.10);
    for w in 0..4 {
        within(p.motor_trim[w].torque, 0.95, 1.05, "torque constant");
        within(p.motor_trim[w].resistance, 0.9, 1.1, "resistance");
        assert_eq!(p.motor_trim[w], p.motor_trim[w % 2], "one trim per side");
    }
    within(p.gear.efficiency, 0.62, 0.80, "efficiency");
    within(p.gear.drag / 0.15, 0.5, 2.0, "gear drag");
    within(spec.charge as f32, 0.25, 1.0, "charge");
    let (lo, hi) = if harder { (60, 100) } else { (0, 60) };
    assert!((lo..=hi).contains(&spec.delay_steps), "delay {}", spec.delay_steps);
}

#[test]
fn variety_respects_its_ranges_and_has_plausible_means() {
    for split in [Split::Train, Split::Test, Split::Harder] {
        let n = 4000;
        let (mut none, mut payload, mut wear, mut delay, mut charge, mut kt) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut tyres = [0usize; 4];
        for i in 0..n {
            let spec =
                variety::robot_spec(variety::world_seed(3, split, i as u64 % 50), i / 50, split);
            check_ranges(&spec, split);
            none += (spec.params.payload.mass == 0.0) as u32 as f32;
            payload += spec.params.payload.mass;
            wear += spec.params.tyre.wear;
            delay += spec.delay_steps as f32;
            charge += spec.charge as f32;
            kt += spec.params.motor_trim[0].torque;
            tyres[TyreType::ALL.iter().position(|&k| k == spec.params.tyre.kind).unwrap()] += 1;
        }
        let n = n as f32;
        let near = |v: f32, expect: f32, tol: f32, what: &str| {
            assert!((v - expect).abs() < tol, "{split:?} {what}: mean {v}, expected {expect}");
        };
        let harder = split == Split::Harder;
        near(none / n, if harder { 0.0 } else { 0.3 }, 0.03, "payload-free share");
        near(payload / n, if harder { 40.0 } else { 0.7 * 21.0 }, 1.0, "payload");
        near(wear / n, if harder { 0.675 } else { 0.9 }, 0.01, "wear");
        near(delay / n, if harder { 80.0 } else { 30.0 }, 1.5, "delay");
        near(charge / n, 0.625, 0.02, "charge");
        near(kt / n, 1.0, 0.01, "torque constant");
        for count in tyres {
            near(count as f32 / n, 0.25, 0.03, "tyre share");
        }
        let floors: Vec<_> = (0..300)
            .map(|i| variety::floor_spec(variety::world_seed(3, split, i), split))
            .collect();
        let (glo, ghi) = if harder { (0.65, 0.8) } else { (0.8, 1.2) };
        for f in &floors {
            for g in f.grip_scale {
                assert!(g >= glo && g <= ghi);
            }
            assert!((60.0..=600.0).contains(&f.drying_time));
        }
    }
}

#[test]
fn train_and_test_never_share_seeds_and_one_robot_can_be_recreated_alone() {
    use std::collections::HashSet;
    for base in [0u64, 1, 99, 12345] {
        let train: HashSet<u64> =
            (0..5000).map(|i| variety::world_seed(base, Split::Train, i)).collect();
        let test: HashSet<u64> = (0..5000)
            .map(|i| variety::world_seed(base, Split::Test, i))
            .chain((0..5000).map(|i| variety::world_seed(base, Split::Harder, i)))
            .collect();
        assert_eq!(train.len(), 5000);
        assert!(train.is_disjoint(&test));
    }
    let seed = variety::world_seed(5, Split::Train, 12);
    let worlds = Worlds::training(16, 10, 5, Split::Train, 1);
    let alone = variety::robot_spec(seed, 7, Split::Train);
    assert_eq!(worlds.worlds()[12].spec(7), &alone);
    assert_eq!(worlds.worlds()[12].robot(7).params, alone.params);
    assert_ne!(worlds.worlds()[12].spec(6), &alone);
    assert_ne!(worlds.worlds()[11].spec(7), &alone);
    // Same robot, new world object: same parameters again.
    let again = World::new(WorldConfig {
        robots: 10,
        seed,
        split: Split::Train,
        hall: None,
        robot_contacts: true,
        puddles: true,
    });
    assert_eq!(again.spec(7), &alone);
}

#[test]
fn every_kind_of_robot_is_stable_in_a_short_random_drive() {
    // Extremes of every range, in all combinations of tyre and payload.
    let mut patterns: Vec<u32> = vec![0, u32::MAX];
    let mut rng = Rng::new(5);
    patterns.extend((0..24).map(|_| rng.next_u64() as u32));
    let mut robots = 0;
    let mut unsettled = 0;
    let mut steps = 0;
    for split in [Split::Train, Split::Harder] {
        for kind in 0..4 {
            for payload in [0.0f32, 1.0] {
                for &pattern in &patterns {
                    let mut call = 0;
                    let mut unit = || {
                        call += 1;
                        match call {
                            1 => payload,                   // payload present?
                            5 => (kind as f32 + 0.5) / 4.0, // tyre
                            k => ((pattern >> (k % 32)) & 1) as f32 * 0.9999,
                        }
                    };
                    let spec = variety::sample_robot(split, &mut unit, &mut Rng::new(1));
                    let hall = Hall::empty((30.0, 30.0));
                    let mut floor = Floor::uniform(30.0, 30.0, Surface::Polished);
                    floor.spill(0.0, 0.0, 100.0, 0.0);
                    let mut world =
                        World::from_parts(hall, floor, vec![spec], Some(vec![(0.0, 0.0, 0.0)]), 3);
                    let mut driver = RandomDriver::new(robots as u64, 1);
                    for _ in 0..250 {
                        world.step(driver.commands());
                        let r = world.robot(0);
                        steps += 1;
                        unsettled += !r.settled as usize;
                        assert!(r.iterations <= MAX_ITERATIONS);
                        let finite = [r.x, r.y, r.yaw, r.yaw_rate, r.velocity().0, r.velocity().1]
                            .into_iter()
                            .chain(r.wheel_speed)
                            .chain(r.motors.iter().flat_map(|m| [m.current, m.speed, m.twist]))
                            .all(f32::is_finite);
                        assert!(finite, "NaN in robot {robots}");
                        assert!(r.velocity().0.abs() < 4.0 && r.yaw_rate.abs() < 8.0);
                    }
                    robots += 1;
                }
            }
        }
    }
    eprintln!("{robots} robots, {unsettled} of {steps} control steps ended unsettled");
    assert!(unsettled * 200 <= steps, "solver does not settle: {unsettled} of {steps}");
}

// --- 10. halls ---------------------------------------------------------------------

#[test]
fn random_halls_are_connected_and_robots_start_clear_of_everything() {
    for seed in 0..120u64 {
        let hall = Hall::random(seed);
        assert_eq!(hall.size, (24.0, 16.0));
        assert!((hall.solids.len() as u32) < 40);
        for s in &hall.solids {
            let (w, h) = s.size();
            assert!(w.min(h) >= 0.4 - 1e-4, "solid thinner than a column: {w} x {h}");
            assert!(s.x0 > -12.0 && s.x1 < 12.0 && s.y0 > -8.0 && s.y1 < 8.0);
        }
        // Independent flood fill on a 0.25 m grid, discs of the footprint's circumscribed radius.
        let (nx, ny) = (96usize, 64usize);
        let free = |ix: usize, iy: usize| {
            let (x, y) = (-12.0 + (ix as f32 + 0.5) * 0.25, -8.0 + (iy as f32 + 0.5) * 0.25);
            hall.solids.iter().all(|s| s.distance(x, y) >= ROBOT_RADIUS)
                && x.abs() + ROBOT_RADIUS <= 12.0
                && y.abs() + ROBOT_RADIUS <= 8.0
        };
        let cells: Vec<(usize, usize)> = (0..ny)
            .flat_map(|y| (0..nx).map(move |x| (x, y)))
            .filter(|&(x, y)| free(x, y))
            .collect();
        let mut seen = vec![false; nx * ny];
        let mut stack = vec![cells[0]];
        seen[cells[0].1 * nx + cells[0].0] = true;
        let mut reached = 1;
        while let Some((x, y)) = stack.pop() {
            for (dx, dy) in
                [(-1i32, -1i32), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
            {
                let (a, b) = (x as i32 + dx, y as i32 + dy);
                if a < 0 || b < 0 || a >= nx as i32 || b >= ny as i32 {
                    continue;
                }
                let (a, b) = (a as usize, b as usize);
                if free(a, b) && !seen[b * nx + a] {
                    seen[b * nx + a] = true;
                    reached += 1;
                    stack.push((a, b));
                }
            }
        }
        assert_eq!(reached, cells.len(), "hall {seed} has separate free regions");
        assert!(hall.is_connected(ROBOT_RADIUS));

        // Wide aisles exist: a 1.1 m disc fits somewhere, so aisles are 2.2 m.
        let wide = cells.iter().filter(|&&(x, y)| {
            let (px, py) = (-12.0 + (x as f32 + 0.5) * 0.25, -8.0 + (y as f32 + 0.5) * 0.25);
            hall.solids.iter().all(|s| s.distance(px, py) >= 1.1)
        });
        assert!(wide.count() > 100, "hall {seed} has no wide aisles");

        // Robots start apart and clear of the solids and walls.
        let world = World::new(WorldConfig {
            robots: 40,
            seed,
            split: Split::Train,
            hall: Some(hall.clone()),
            robot_contacts: true,
            puddles: true,
        });
        let bodies: Vec<Body2> = world.robots().iter().map(Body2::of_robot).collect();
        for (i, a) in bodies.iter().enumerate() {
            for (j, b) in bodies.iter().enumerate().skip(i + 1) {
                assert!(manifold(a, b).is_none(), "hall {seed}: robots {i} and {j} overlap");
                assert!((a.x - b.x).hypot(a.y - b.y) >= 2.0 * ROBOT_RADIUS + 0.5 - 1e-4);
            }
            let r = &world.robots()[i];
            assert!(world.hall().box_is_free(r.x, r.y, r.yaw, 0.19), "hall {seed}: robot {i}");
            assert!(hall.solids.iter().all(|s| !s.hits_box(r.x, r.y, ROBOT_HALF, r.yaw)));
        }
    }
}

// --- 11. determinism ---------------------------------------------------------------

/// FNV-1a over the bits of everything that evolves.
fn digest(worlds: &Worlds) -> u64 {
    digest_worlds(worlds.worlds())
}

fn digest_worlds(worlds: &[World]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bits: u64| {
        h ^= bits;
        h = h.wrapping_mul(0x100_0000_01b3);
    };
    for w in worlds {
        for r in w.robots() {
            for v in
                [r.x, r.y, r.yaw, r.yaw_rate, r.velocity().0, r.velocity().1, r.acceleration().0]
            {
                eat(v.to_bits() as u64);
            }
            for i in 0..4 {
                eat(r.wheel_speed[i].to_bits() as u64);
                eat(r.motors[i].current.to_bits() as u64);
                eat(r.motors[i].twist.to_bits() as u64);
                eat(r.motors[i].winding_temp.to_bits());
                eat(r.motor_angle[i].to_bits());
                eat(r.wheels[i].force.0.to_bits() as u64);
            }
            eat(r.battery.soc.to_bits());
        }
        let (fw, fh) = w.floor().size();
        for i in 0..8 {
            for j in 0..8 {
                let (x, y) = ((i as f32 / 7.0 - 0.5) * fw, (j as f32 / 7.0 - 0.5) * fh);
                eat(w.floor().wetness(x, y, w.time() as f32).to_bits() as u64);
            }
        }
        for s in w.spills() {
            eat(s.time.to_bits());
            eat(s.x.to_bits() as u64);
        }
    }
    h
}

fn run_fleet(threads: usize) -> u64 {
    let mut worlds = Worlds::training(8, 40, 11, Split::Train, threads);
    let mut driver = RandomDriver::new(77, worlds.robot_count());
    let mut contacts = 0;
    for _ in 0..250 {
        worlds.step(driver.commands());
        contacts += worlds.worlds().iter().map(|w| w.contacts().len()).sum::<usize>();
    }
    assert!(contacts > 100, "{contacts}");
    digest(&worlds)
}

#[test]
fn final_state_is_bit_identical_for_any_thread_count_and_on_a_second_run() {
    let one = run_fleet(1);
    assert_eq!(one, run_fleet(1), "second run differs");
    assert_eq!(one, run_fleet(4), "4 threads differ");
    assert_eq!(one, run_fleet(16), "16 threads differ");
    // And it is not a trivial digest: another seed differs.
    let mut other = Worlds::training(8, 40, 12, Split::Train, 1);
    let mut driver = RandomDriver::new(77, other.robot_count());
    for _ in 0..250 {
        other.step(driver.commands());
    }
    assert_ne!(one, digest(&other));
}

/// Worlds do not influence each other: a world alone gives what it gives in a crowd.
#[test]
fn a_world_is_the_same_alone_and_among_others() {
    let mut crowd = Worlds::training(6, 12, 3, Split::Train, 4);
    let mut driver = RandomDriver::new(1, 6 * 12);
    let mut alone = Worlds::new(vec![crowd.worlds()[4].config().clone()], 1);
    for _ in 0..150 {
        let commands = driver.commands().to_vec();
        crowd.step(&commands);
        alone.step(&commands[4 * 12..5 * 12]);
    }
    assert_eq!(digest_worlds(&crowd.worlds()[4..5]), digest(&alone));
}

// --- 12. one hour ------------------------------------------------------------------

fn hour(seconds: f32) {
    let seed = variety::world_seed(21, Split::Train, 0);
    let mut world = World::new(WorldConfig {
        robots: 40,
        seed,
        split: Split::Train,
        hall: None,
        robot_contacts: true,
        puddles: true,
    });
    let mut driver = RandomDriver::new(9, 40);
    let (hw, hh) = (world.hall().size.0 / 2.0, world.hall().size.1 / 2.0);
    let heaviest = (0..40).map(|i| world.robot(i).params.body.mass).fold(0.0, f32::max);
    let k = ContactParams::default().stiffness;
    let (mut v_peak, mut depth_peak, mut contacts) = (0.0f32, 0.0f32, 0usize);
    let mut outside = 0.0f32;
    for step in 0..(seconds / CONTROL_STEP) as usize {
        world.step(driver.commands());
        contacts += world.contacts().len();
        for c in world.contacts() {
            depth_peak = depth_peak.max(c.depth);
        }
        for r in world.robots() {
            let b = Body2::of_robot(r);
            assert!(
                [r.x, r.y, r.yaw, r.yaw_rate, b.vel.0, b.vel.1, r.battery.voltage]
                    .iter()
                    .all(|v| v.is_finite()),
                "NaN at step {step}"
            );
            v_peak = v_peak.max(b.vel.0.hypot(b.vel.1));
            // Furthest the footprint reaches beyond the wall planes.
            let reach = ROBOT_HALF.0 * r.yaw.cos().abs() + ROBOT_HALF.1 * r.yaw.sin().abs();
            let reach_y = ROBOT_HALF.0 * r.yaw.sin().abs() + ROBOT_HALF.1 * r.yaw.cos().abs();
            outside = outside.max(r.x.abs() + reach - hw).max(r.y.abs() + reach_y - hh);
        }
    }
    // Compression a robot of the heaviest mass can reach at the fastest speed
    // seen, against a wall (undamped bound), or two of them head-on (reduced
    // mass), plus the static push of a few robots' thrust.
    let dynamic = 2.0 * v_peak * (heaviest / 2.0 / k).sqrt() * 2f32.sqrt();
    let allowed = dynamic + 6.0 * 300.0 / k;
    eprintln!(
        "{seconds} s: {contacts} contacts, peak speed {v_peak} m/s, deepest contact {depth_peak} m, \
         beyond the wall {outside} m, allowed {allowed} m"
    );
    assert!(depth_peak <= allowed, "contact depth {depth_peak} > {allowed}");
    assert!(outside <= allowed, "robot {outside} m beyond the wall");
    assert!(contacts > 100);
}

#[test]
fn ten_simulated_minutes_of_forty_robots_stay_finite_and_inside_the_hall() {
    hour(600.0);
}

#[test]
#[ignore = "one simulated hour takes about two minutes; run with --ignored"]
fn one_simulated_hour_of_forty_robots_stays_finite_and_inside_the_hall() {
    hour(3600.0);
}

// --- phase 1 unchanged -------------------------------------------------------------

#[test]
fn step_without_a_wrench_is_bit_identical_to_phase_1() {
    // Recorded with the phase 1 code, before the wrench was added: 300 control
    // steps of changing commands on a random floor (spills included), with a
    // payload.
    let floor = Floor::random(12.0, 8.0, 1);
    let mut robot = Robot::new(RobotParams::fr1().with_payload(20.0, 0.03, -0.02), 0.0, 0.0, 0.3);
    let mut with_zero = robot.clone();
    let mut controller = WheelSpeedController::default();
    let mut controller2 = WheelSpeedController::default();
    for i in 0..300 {
        let command = Command {
            linear: 1.0 - 0.7 * ((i / 40) % 2) as f32,
            angular: 0.8 * (((i / 25) % 3) as f32 - 1.0),
        };
        control_step(&mut robot, &mut controller, command, &floor, i as f32 * CONTROL_STEP);
        for j in 0..SUBSTEPS {
            let currents = controller2.update(&with_zero, command, MAX_STEP);
            let time = i as f32 * CONTROL_STEP + j as f32 * MAX_STEP;
            with_zero.step_with_wrench(
                currents,
                &floor,
                time,
                MAX_STEP,
                gripmap_sim::robot::Wrench::NONE,
            );
        }
    }
    let recorded = [0x40520de0, 0x3fef5ff7, 0x3f50f960, 0x3e7f2ace, 0xc05e7367u32];
    let now = [
        robot.x.to_bits(),
        robot.y.to_bits(),
        robot.yaw.to_bits(),
        robot.velocity().0.to_bits(),
        robot.motors[0].current.to_bits(),
    ];
    assert_eq!(now, recorded, "phase 1 trajectory changed");
    assert_eq!(robot.battery.soc.to_bits(), 0x3feffcaa785cfd0c);
    assert_eq!(robot, with_zero, "step and step_with_wrench(NONE) differ");
}

/// A wrench gives the right acceleration: F = m a, and a moment gives yaw acceleration.
#[test]
fn an_outside_force_accelerates_the_robot_as_newton_says() {
    let floor = Floor::uniform(10.0, 10.0, Surface::Concrete);
    let mut params = RobotParams::fr1();
    params.tyre.wear = 0.0;
    let mass = params.body.mass;
    let inertia = params.body.yaw_inertia;
    let mut robot = Robot::new(params, 0.0, 0.0, 0.0);
    let wrench = gripmap_sim::robot::Wrench { force: (20.0, 0.0), moment: 3.0, height: 0.12 };
    for _ in 0..100 {
        robot.step_with_wrench([0.0; 4], &floor, 0.0, MAX_STEP, wrench);
    }
    let (vx, _) = robot.com_velocity();
    assert!((vx - 20.0 / mass * 0.1).abs() < 1e-3 * vx, "vx {vx}");
    assert!(
        (robot.yaw_rate - 3.0 / inertia * 0.1).abs() < 1e-3 * robot.yaw_rate,
        "{}",
        robot.yaw_rate
    );
    assert!((robot.acceleration().0 - 20.0 / mass).abs() < 0.05, "accelerometer");
}

/// The solver skips `tanh` for arguments of 10 and more because it is exactly 1.
#[test]
fn tanh_is_exactly_one_from_ten_on() {
    let mut z = 10.0f32;
    while z < 1e5 {
        assert_eq!(z.tanh(), 1.0, "tanh({z})");
        z = z * 1.0001 + 0.001;
    }
    assert_eq!(f32::from_bits(10.0f32.to_bits()).tanh(), 1.0);
}

// --- reset, errors, mutations of the defaults --------------------------------------

fn drive_for(world: &mut World, seconds: f32, seed: u64) -> u64 {
    let mut driver = RandomDriver::new(seed, world.robots().len());
    for _ in 0..(seconds / CONTROL_STEP) as usize {
        world.step(driver.commands());
    }
    digest_worlds(std::slice::from_ref(world))
}

#[test]
fn reset_restores_the_start_of_both_constructors_bit_for_bit() {
    let seed = variety::world_seed(2, Split::Train, 3);
    let made = World::new(WorldConfig {
        robots: 6,
        seed,
        split: Split::Train,
        hall: None,
        robot_contacts: true,
        puddles: true,
    });
    let hall = Hall::new((24.0, 16.0), vec![Rect::new(3.0, 1.0, 5.0, 2.0)]);
    let mut floor = Floor::uniform(hall.size.0, hall.size.1, Surface::Concrete);
    floor.fill_rect(0.0, 0.0, 3.0, 2.0, Surface::Tile);
    let specs = (0..4).map(|i| variety::robot_spec(5, i, Split::Train)).collect();
    let poses = vec![(-6.0, -4.0, 0.3), (6.0, -4.0, 1.0), (-6.0, 4.5, 2.0), (6.0, 4.5, -1.0)];
    let given = World::from_parts(hall, floor, specs, Some(poses.clone()), 77);
    for mut world in [made, given] {
        world.contact.stiffness = 150e3;
        world.set_audit(true);
        world.set_profile(true);
        let before: Vec<_> = world.robots().iter().map(|r| (r.x, r.y, r.yaw)).collect();
        let first = drive_for(&mut world, 150.0, 4);
        assert!(!world.spills().is_empty(), "the run must include a spill");
        let spills = world.spills().to_vec();
        // Change things that reset must undo: the floor, the robots, the time.
        world.floor_mut().spill(0.0, 0.0, 2.0, 0.0);
        world.robot_mut(0).x += 1.0;
        world.reset();
        assert_eq!(world.time(), 0.0);
        assert!(world.spills().is_empty());
        assert_eq!(world.floor().wetness(0.0, 0.0, 0.0), 0.0, "the floor is not the initial one");
        let after: Vec<_> = world.robots().iter().map(|r| (r.x, r.y, r.yaw)).collect();
        assert_eq!(before, after);
        // Settings stay as they were set.
        assert_eq!(world.contact.stiffness, 150e3);
        let again = drive_for(&mut world, 150.0, 4);
        assert_eq!(first, again, "a run after reset differs from the first");
        assert_eq!(spills, world.spills());
        assert_eq!(world.missed_contacts(), 0);
        assert!(world.timing().contact_ns > 0, "profiling was switched off");
    }
    // Given poses are what is restored, not a fresh draw.
    let mut w = World::from_parts(
        Hall::empty((12.0, 12.0)),
        Floor::uniform(12.0, 12.0, Surface::Concrete),
        vec![tyreless().clone()],
        Some(vec![(1.0, 2.0, 0.5)]),
        1,
    );
    w.reset();
    assert_eq!((w.robot(0).x, w.robot(0).y, w.robot(0).yaw), (1.0, 2.0, 0.5));
}

#[test]
fn impossible_worlds_are_refused_with_clear_errors() {
    use gripmap_sim::world::{MAX_START_OVERLAP, Other as O, WorldError};
    // Too many robots for a small explicit hall: the error says how many fitted.
    let small = WorldConfig {
        robots: 400,
        seed: 1,
        split: Split::Train,
        hall: Some(Hall::random(1)),
        robot_contacts: true,
        puddles: true,
    };
    let Err(WorldError::CannotPlace { requested, placed }) = World::try_new(small.clone()) else {
        panic!("400 robots cannot fit in 24 x 16 m")
    };
    assert_eq!(requested, 400);
    assert!((20..120).contains(&placed), "placed {placed}");
    let message = WorldError::CannotPlace { requested, placed }.to_string();
    assert!(message.contains("400") && message.contains(&placed.to_string()), "{message}");
    // 60 robots fit in the default hall.
    let fits = WorldConfig {
        robots: 60,
        seed: 3,
        split: Split::Train,
        hall: None,
        robot_contacts: true,
        puddles: true,
    };
    assert_eq!(World::try_new(fits).map(|w| w.robots().len()), Ok(60));

    let hall = || Hall::new((20.0, 20.0), vec![Rect::new(2.0, -2.0, 3.0, 2.0)]);
    let floor = || Floor::uniform(20.0, 20.0, Surface::Concrete);
    let make = |poses: Vec<(f32, f32, f32)>, delay: usize| {
        let mut specs: Vec<_> = poses.iter().map(|_| tyreless()).collect();
        specs[0].delay_steps = delay;
        World::try_from_parts(hall(), floor(), specs, Some(poses), 1).map(|_| ())
    };
    let touching = 2.0 * ROBOT_HALF.0;
    // Robot against robot: 6 cm is refused and says so, 4 cm is accepted.
    let Err(WorldError::Overlap { robot: 0, other: O::Robot(1), depth }) =
        make(vec![(-5.0, 0.0, 0.0), (-5.0 + touching - 0.06, 0.0, 0.0)], 0)
    else {
        panic!("6 cm overlap accepted")
    };
    assert!((depth - 0.06).abs() < 0.005, "{depth}");
    assert_eq!(MAX_START_OVERLAP.to_bits(), 0.05f32.to_bits());
    assert_eq!(make(vec![(-5.0, 0.0, 0.0), (-5.0 + touching - 0.04, 0.0, 0.0)], 0), Ok(()));
    // Robot against a solid and against a wall.
    assert!(matches!(
        make(vec![(2.0 - ROBOT_HALF.0 + 0.08, 0.0, 0.0)], 0),
        Err(WorldError::Overlap { other: O::Solid(0), .. })
    ));
    assert!(matches!(
        make(vec![(10.0 - ROBOT_HALF.0 + 0.07, 5.0, 0.0)], 0),
        Err(WorldError::Overlap { other: O::Wall(1), .. })
    ));
    // Delay beyond the ring.
    assert_eq!(make(vec![(0.0, 0.0, 0.0)], 127), Ok(()));
    assert_eq!(
        make(vec![(0.0, 0.0, 0.0)], 128),
        Err(WorldError::DelayTooLong { robot: 0, steps: 128, max: 127 })
    );
    assert!(matches!(
        World::try_from_parts(hall(), floor(), vec![tyreless()], Some(vec![]), 1).map(|_| ()),
        Err(WorldError::PoseCount { poses: 0, robots: 1 })
    ));
}

#[test]
#[should_panic(expected = "cannot place 400 robots in the hall: only")]
fn new_panics_with_the_message_of_the_error() {
    World::new(WorldConfig {
        robots: 400,
        seed: 1,
        split: Split::Train,
        hall: Some(Hall::random(1)),
        robot_contacts: true,
        puddles: true,
    });
}

/// Two pushes of equal size from opposite sides add up to no force but a moment.
#[test]
fn two_opposite_pushes_that_twist_a_robot_turn_it() {
    let mut world = world_of(
        big_empty(),
        vec![
            (tyreless(), (-0.9, 0.3, 0.0)),
            (tyreless(), (0.0, 0.0, 0.0)),
            (tyreless(), (0.9, -0.3, 0.0)),
        ],
    );
    world.robot_mut(0).set_velocity(1.0, 0.0, 0.0);
    world.robot_mut(2).set_velocity(-1.0, 0.0, 0.0);
    let (_, l0, _) = motion(world.robots());
    for _ in 0..60 {
        world.step(&idle(3));
    }
    let (p, l1, _) = motion(world.robots());
    assert!(world.robot(1).yaw_rate.abs() > 0.05, "the middle robot must turn");
    assert!(p.0.hypot(p.1) < 0.5, "momentum {p:?}");
    assert!((l1 - l0).abs() < 0.01 * l0.abs().max(1.0) + 0.5, "{l0} -> {l1}");
}

#[test]
fn contact_defaults_are_the_documented_table() {
    // docs/FLEET.md, section Contact.
    let d = ContactParams::default();
    assert_eq!(d.stiffness, 200e3);
    assert_eq!(d.damping, 2.0e3);
    assert_eq!(d.friction, 0.5);
    assert_eq!(d.bumper_height, 0.12);
    assert_eq!(ROBOT_HALF, (0.38, 0.30));
}

/// A robot pressed `depth` into a wall at x = 6 and sliding along it at `vt`.
fn pressed(vt: f32, depth: f32) -> (gripmap_sim::contact::Response, f32, f32, f32) {
    let params = ContactParams {
        stiffness: 200e3,
        damping: 2.0e3,
        friction: 0.5,
        bumper_height: 0.12,
        slip_speed: 0.01,
    };
    let mut robot = Robot::new(RobotParams::fr1(), 6.0 - ROBOT_HALF.0 + depth, 0.0, 0.0);
    robot.set_velocity(0.0, vt, 0.0);
    let body = Body2::of_robot(&robot);
    let wall = Rect::new(6.0, -6.0, 7.0, 6.0);
    let r = respond(&body, &Body2::fixed(&wall), &params, MAX_STEP).unwrap();
    (r, robot.params.body.mass, robot.params.body.yaw_inertia, body.com.0)
}

#[test]
fn friction_is_mu_times_the_normal_force_and_never_overshoots() {
    // Sliding fast: friction is 0.5 times the normal force k d = 200e3 * 0.01 N,
    // on the wall along the robot's motion.
    let (r, ..) = pressed(1.0, 0.01);
    assert!((r.normal_force - 2000.0).abs() < 2.0, "{}", r.normal_force);
    assert!((r.force_on_b.1 - 1000.0).abs() < 1.0, "friction {}", r.force_on_b.1);
    // Sliding very slowly at 5 mm/s: the force is held to half of what stops
    // the sliding in one step: 0.5 m_eff v / dt, with m_eff from the lever arm
    // of the contact point (x = 6.005) about the centre of mass.
    let (r, m, inertia, com_x) = pressed(0.005, 0.01);
    let arm = 6.005 - com_x;
    let m_eff = 1.0 / (1.0 / m + arm * arm / inertia);
    let expected = 0.5 * m_eff * 0.005 / MAX_STEP;
    assert!(
        (r.force_on_b.1 - expected).abs() < 0.01 * expected,
        "friction {} vs {expected}",
        r.force_on_b.1
    );
    // That is far below mu F_n, so the cap is what limits it.
    assert!(expected < 0.1 * 1000.0);
}

#[test]
fn the_moment_of_a_contact_enters_the_yaw_acceleration_the_accelerometer_sees() {
    let mut params = RobotParams::fr1().with_payload(40.0, 0.2, 0.0);
    params.tyre.wear = 0.0;
    let inertia = params.body.yaw_inertia;
    let cx = params.body.com.0;
    assert!(cx.abs() > 0.02, "the test needs a centre of mass off the robot centre");
    let mut robot = Robot::new(params, 0.0, 0.0, 0.0);
    let floor = Floor::uniform(10.0, 10.0, Surface::Concrete);
    let wrench = gripmap_sim::robot::Wrench { force: (0.0, 0.0), moment: 5.0, height: 0.12 };
    robot.step_with_wrench([0.0; 4], &floor, 0.0, MAX_STEP, wrench);
    // The accelerometer at the robot centre, `cx` behind the centre of mass,
    // feels the yaw acceleration times that lever arm, sideways.
    let expected = -5.0 / inertia * cx;
    let got = robot.acceleration().1;
    assert!((got - expected).abs() < 0.01 * expected.abs(), "{got} vs {expected}");
}

#[test]
fn command_delay_shows_in_when_the_robot_starts_to_move() {
    let delays = [0usize, 15, 20, 35, 40, 55, 100];
    let hall = Hall::empty((30.0, 30.0));
    let robots = delays
        .iter()
        .enumerate()
        .map(|(i, &d)| {
            let mut s = spec(RobotParams::fr1());
            s.delay_steps = d;
            (s, (-12.0 + 4.0 * i as f32, 0.0, PI / 2.0))
        })
        .collect();
    let mut world = world_of(hall, robots);
    let command = vec![Command { linear: 1.0, angular: 0.0 }; delays.len()];
    let mut first = vec![None; delays.len()];
    for k in 0..8 {
        world.step(&command);
        for (i, seen) in first.iter_mut().enumerate() {
            if seen.is_none() && world.robot(i).motors[0].current.abs() > 0.5 {
                *seen = Some(k);
            }
        }
    }
    // Motor current appears when the command does. A control step k covers 20 k .. 20 (k + 1) ms; the command takes effect after `delay` ms.
    for (i, &d) in delays.iter().enumerate() {
        assert_eq!(first[i], Some(d / 20), "delay {d} ms moved in step {:?}", first[i]);
    }
}

#[test]
fn a_robot_with_worn_wheels_is_slower_than_commanded_by_the_radius_ratio() {
    for ratio in [0.97f32, 1.02] {
        let mut params = RobotParams::fr1();
        params.wheel_radius = params.nominal_wheel_radius * ratio;
        let mut world =
            world_of(Hall::empty((40.0, 40.0)), vec![(spec(params), (-15.0, 0.0, 0.0))]);
        for _ in 0..200 {
            world.step(&[Command { linear: 1.0, angular: 0.0 }]);
        }
        // The controller believes the wheels are 0.10 m: the body moves at
        // commanded speed times the true radius over the believed one.
        let v = world.robot(0).velocity().0;
        assert!((v - ratio).abs() < 0.01, "ratio {ratio}: speed {v}");
    }
}

#[test]
fn spills_come_every_20_to_120_seconds_and_land_on_free_floor() {
    let mut world = World::new(WorldConfig {
        robots: 0,
        seed: variety::world_seed(8, Split::Train, 1),
        split: Split::Train,
        hall: None,
        robot_contacts: true,
        puddles: true,
    });
    for _ in 0..(36_000.0 / CONTROL_STEP) as usize {
        world.step(&[]);
    }
    let spills = world.spills();
    // 36,000 s at 70 s on average: 514 +- 2 % (one sigma).
    assert!((470..560).contains(&spills.len()), "{} spills", spills.len());
    assert!(spills[0].time >= 20.0 - 0.02);
    let mut radius = 0.0;
    for pair in spills.windows(2) {
        let gap = pair[1].time - pair[0].time;
        assert!((19.97..=120.03).contains(&gap), "gap {gap}");
    }
    for s in spills {
        assert!((0.3..=1.2).contains(&s.radius));
        assert!(world.hall().clearance(s.x, s.y) > 0.0, "spill inside a solid");
        radius += s.radius;
    }
    let mean_gap = (spills.last().unwrap().time - spills[0].time) / (spills.len() - 1) as f64;
    assert!((mean_gap - 70.0).abs() < 2.5, "mean gap {mean_gap}");
    assert!((radius / spills.len() as f32 - 0.75).abs() < 0.03);
}

#[test]
fn every_world_dries_and_grips_by_its_own_numbers() {
    let table = [
        (0.80f32, 0.50f32, 0.003f32),
        (0.60, 0.20, 0.002),
        (0.40, 0.10, 0.001),
        (0.90, 0.65, 0.04),
    ];
    let mut dryings = Vec::new();
    for i in 0..8u64 {
        let seed = variety::world_seed(4, Split::Train, i);
        let spec = variety::floor_spec(seed, Split::Train);
        let floor = variety::make_floor((24.0, 16.0), seed, Split::Train);
        // The drying time of the world is the drawn one, and the water leaves with it.
        assert_eq!(floor.drying_time, spec.drying_time);
        dryings.push(spec.drying_time);
        let (nx, ny) = floor.resolution();
        let mut wet_spot = None;
        let mut seen = [false; 4];
        for iy in (0..ny).step_by(7) {
            for ix in (0..nx).step_by(7) {
                let (x, y) = floor.cell_centre(ix, iy);
                if wet_spot.is_none() && floor.wetness(x, y, 0.0) > 0.5 {
                    wet_spot = Some((x, y));
                }
                let c = floor.contact(x, y, 0.0);
                let s = Surface::ALL.iter().position(|&s| s == floor.surface(x, y)).unwrap();
                seen[s] = true;
                // Grip of dry and wet floor scaled by the world's factor, rolling not.
                assert!((c.mu_dry - table[s].0 * spec.grip_scale[s]).abs() < 1e-5);
                assert!((c.mu_wet - table[s].1 * spec.grip_scale[s]).abs() < 1e-5);
                assert_eq!(c.rolling, table[s].2);
            }
        }
        assert!(seen.iter().all(|&s| s), "all four surfaces in the floor");
        let (x, y) = wet_spot.expect("the floor has puddles at the start");
        let ratio = floor.wetness(x, y, spec.drying_time) / floor.wetness(x, y, 0.0);
        assert!((ratio - (-1.0f32).exp()).abs() < 0.002, "after one time constant {ratio}");
    }
    dryings.sort_by(f32::total_cmp);
    assert!(dryings[7] - dryings[0] > 100.0, "drying times should differ between worlds");
}

#[test]
fn the_two_motor_sides_have_their_own_constants() {
    // Left wheels (0, 2) and right wheels (1, 3), trimmed differently, spinning
    // at 10 rad/s with 2 A demanded: terminal voltage = R I + Kt n w.
    let mut params = RobotParams::fr1();
    let left = gripmap_sim::motor::MotorTrim { torque: 1.05, resistance: 1.10 };
    let right = gripmap_sim::motor::MotorTrim { torque: 0.95, resistance: 0.90 };
    params.motor_trim = [left, right, left, right];
    let mut robot = Robot::new(params.clone(), 0.0, 0.0, 0.0);
    robot.set_velocity(1.0, 0.0, 0.0);
    let floor = Floor::uniform(10.0, 10.0, Surface::Concrete);
    robot.step([2.0; 4], &floor, 0.0, MAX_STEP);
    for (i, motor) in robot.motors.iter().enumerate() {
        let trim = if i % 2 == 0 { left } else { right };
        let r = 0.299 * trim.resistance;
        let emf = 0.0302 * trim.torque * 343.0 / 8.0 * motor.speed;
        let expected = r * 2.0 + emf;
        let v = motor.voltage;
        assert!((v - expected).abs() < 1e-3 * expected, "wheel {i}: {v} V vs {expected} V");
    }
    // And they differ from side to side in drawn robots.
    let different = (0..500)
        .filter(|&i| {
            let s = variety::robot_spec(variety::world_seed(1, Split::Train, 0), i, Split::Train);
            s.params.motor_trim[0] != s.params.motor_trim[1]
        })
        .count();
    assert!(different > 490, "{different}");
}

#[test]
fn spills_and_rectangles_cover_exactly_the_cells_they_should() {
    let mut rng = Rng::new(31);
    for _ in 0..300 {
        let mut floor = Floor::uniform(10.0, 6.0, Surface::Concrete);
        floor.drying_time = 100.0;
        let (w, h) = floor.size();
        // Centres anywhere, also beyond the edge, radii from below one cell up.
        let (x, y) = (rng.range(-0.8, 0.8) * w, rng.range(-0.8, 0.8) * h);
        let radius = rng.range(0.03, 2.5);
        floor.spill(x, y, radius, 0.0);
        let (hx, hy) = (rng.range(0.02, 2.0), rng.range(0.02, 2.0));
        let (rx, ry) = (rng.range(-0.6, 0.6) * w, rng.range(-0.6, 0.6) * h);
        floor.fill_rect(rx, ry, hx, hy, Surface::Tile);
        let (nx, ny) = floor.resolution();
        for iy in 0..ny {
            for ix in 0..nx {
                let (cx, cy) = floor.cell_centre(ix, iy);
                let d = (cx - x).hypot(cy - y) / radius;
                let wet = if d < 1.0 { ((1.0 - d) / 0.2).min(1.0) } else { 0.0 };
                assert_eq!(floor.wetness(cx, cy, 0.0), wet, "cell {ix},{iy}");
                let inside = (cx - rx).abs() <= hx && (cy - ry).abs() <= hy;
                assert_eq!(floor.surface(cx, cy) == Surface::Tile, inside, "cell {ix},{iy}");
            }
        }
    }
    // The surface table: scaling the grip scales dry and wet, not rolling.
    let mut floor = Floor::uniform(2.0, 2.0, Surface::Concrete);
    floor.set_grip_scale(Surface::Concrete, 0.8);
    let c = floor.contact(0.0, 0.0, 0.0);
    assert!((c.mu_dry - 0.64).abs() < 1e-6 && (c.mu_wet - 0.40).abs() < 1e-6);
    assert_eq!(c.rolling, 0.003);
}

/// Separating-axis overlaps along the four axes, worked out here independently.
fn overlaps(a: &Body2, b: &Body2) -> [(f32, (f32, f32)); 4] {
    let axes = [(a.cos, a.sin), (-a.sin, a.cos), (b.cos, b.sin), (-b.sin, b.cos)];
    let d = (b.x - a.x, b.y - a.y);
    let reach = |p: &Body2, ax: (f32, f32)| {
        p.half.0 * (ax.0 * p.cos + ax.1 * p.sin).abs()
            + p.half.1 * (-ax.0 * p.sin + ax.1 * p.cos).abs()
    };
    axes.map(|ax| {
        let dist = d.0 * ax.0 + d.1 * ax.1;
        let sign = if dist < 0.0 { -1.0 } else { 1.0 };
        (reach(a, ax) + reach(b, ax) - dist.abs(), (ax.0 * sign, ax.1 * sign))
    })
}

#[test]
fn the_contact_normal_is_the_axis_of_least_overlap() {
    let mut rng = Rng::new(77);
    let (mut checked, mut b_axis) = (0, 0);
    while checked < 3000 {
        let a = Body2::of_robot(&Robot::new(RobotParams::fr1(), 0.0, 0.0, rng.range(-PI, PI)));
        let bearing = rng.range(-PI, PI);
        let dist = rng.range(0.45, 0.9);
        let b = Body2::of_robot(&Robot::new(
            RobotParams::fr1(),
            dist * bearing.cos(),
            dist * bearing.sin(),
            rng.range(-PI, PI),
        ));
        let o = overlaps(&a, &b);
        if o.iter().any(|(v, _)| *v <= 0.0) {
            continue;
        }
        let best_a = o[0].0.min(o[1].0);
        let best_b = o[2].0.min(o[3].0);
        // Only clear-cut cases: the best axis wins by 5 % or more.
        let (winner, is_b) = if best_b < 0.95 * best_a {
            (if o[2].0 < o[3].0 { o[2] } else { o[3] }, true)
        } else if best_a < 0.95 * best_b {
            (if o[0].0 < o[1].0 { o[0] } else { o[1] }, false)
        } else {
            continue;
        };
        let m = manifold(&a, &b).unwrap();
        let cos = m.normal.0 * winner.1.0 + m.normal.1 * winner.1.1;
        assert!(
            cos > 0.999,
            "normal {:?} is not the axis {:?} of least overlap",
            m.normal,
            winner.1
        );
        checked += 1;
        b_axis += is_b as usize;
    }
    assert!(b_axis > 500, "{b_axis} cases decided by the second box");
}

/// A hard hit throws a robot at rest towards a third one, corner to corner, within
/// a single control step: the broad phase must already have listed the pair. The
/// margin of the broad phase covers speed gained inside the step (2 m/s).
#[test]
fn broad_phase_covers_a_robot_thrown_by_a_hit_inside_one_control_step() {
    let corner = (ROBOT_HALF.1 / ROBOT_HALF.0).atan();
    let (mut hits, mut thrown) = (0, 0.0f32);
    for speed in [3.0f32, 4.5, 6.0] {
        for step in 0..70 {
            // Distance between the centres of the middle and the last robot:
            // corners touch at 0.968 m.
            let d = 0.97 + 0.002 * step as f32;
            let mut world = world_of(
                big_empty(),
                vec![
                    (tyreless(), (-0.845, 0.0, 0.0)),
                    (tyreless(), (0.0, 0.0, -corner)),
                    (tyreless(), (d, 0.0, PI - corner)),
                ],
            );
            world.set_audit(true);
            world.robot_mut(0).set_velocity(speed, 0.0, 0.0);
            world.step(&idle(3));
            assert_eq!(world.missed_contacts(), 0, "speed {speed}, distance {d}");
            hits += world.contacts().len();
            thrown = thrown.max(Body2::of_robot(world.robot(1)).vel.0);
        }
    }
    eprintln!("{hits} contacts, fastest thrown robot {thrown} m/s");
    assert!(thrown > 3.0 && hits > 200);
}

/// With `robot_contacts: false` robots pass through each other but still hit the
/// walls; each moves exactly as it would alone in that world.
#[test]
fn without_robot_contacts_robots_cross_the_same_point_undisturbed() {
    let make = |contacts: bool| {
        let mut world = World::new(WorldConfig {
            robots: 2,
            seed: 5,
            split: Split::Train,
            hall: Some(Hall::empty((20.0, 20.0))),
            robot_contacts: contacts,
            puddles: true,
        });
        world.robot_mut(0).x = -3.0;
        world.robot_mut(0).y = 0.0;
        world.robot_mut(0).yaw = 0.0;
        world.robot_mut(1).x = 3.0;
        world.robot_mut(1).y = 0.0;
        world.robot_mut(1).yaw = PI;
        world
    };
    let commands = [Command { linear: 1.0, angular: 0.0 }; 2];
    let mut through = make(false);
    let mut meeting = make(true);
    let mut closest = f32::MAX;
    let (mut touches, mut touches_with) = (0, 0);
    for _ in 0..300 {
        through.step(&commands);
        meeting.step(&commands);
        touches += through.contacts().len();
        touches_with += meeting.contacts().len();
        let (a, b) = (through.robot(0), through.robot(1));
        closest = closest.min((a.x - b.x).hypot(a.y - b.y));
    }
    assert!(closest < 0.2, "the robots must really cross: closest {closest}");
    assert_eq!(touches, 0);
    assert!(touches_with > 0, "with contacts they do collide");
    // Each robot alone in the same world: bit-identical.
    for i in 0..2 {
        let spec = through.spec(i).clone();
        let pose = {
            let start = make(false);
            let r = start.robot(i);
            (r.x, r.y, r.yaw)
        };
        let mut alone = World::from_parts(
            Hall::empty((20.0, 20.0)),
            through.floor().clone(),
            vec![spec],
            Some(vec![pose]),
            5,
        );
        for _ in 0..300 {
            alone.step(&commands[..1]);
        }
        let (a, b) = (alone.robot(0), through.robot(i));
        assert_eq!(a, b, "robot {i} differs from driving alone");
        assert_eq!(a.x.to_bits(), b.x.to_bits());
    }
    // Walls still count: drive on until the wall stops the robots.
    for _ in 0..600 {
        through.step(&commands);
    }
    assert!(through.robot(0).x < 10.0 - ROBOT_HALF.0 + 0.01);
    assert!(through.robot(1).x > -10.0 + ROBOT_HALF.0 - 0.01);
    assert!(
        through.contacts().iter().all(|c| matches!(c.other, gripmap_sim::world::Other::Wall(_)))
    );
}

/// Without puddles the floor is dry at the start and stays dry: no puddles at time zero and
/// no spills during the run, while everything else about the world is the same.
#[test]
fn a_world_without_puddles_has_a_dry_floor_and_no_spills() {
    let make = |puddles| {
        World::new(WorldConfig {
            robots: 2,
            seed: 6,
            split: Split::Test,
            hall: None,
            robot_contacts: false,
            puddles,
        })
    };
    let (mut wet, mut dry) = (make(true), make(false));
    let wetness = |w: &World| {
        let (nx, ny) = w.floor().resolution();
        let mut total = 0.0;
        for iy in 0..ny {
            for ix in 0..nx {
                let (x, y) = w.floor().cell_centre(ix, iy);
                total += w.floor().wetness(x, y, w.time() as f32);
            }
        }
        total
    };
    assert!(wetness(&wet) > 1.0, "the default floor has puddles");
    assert_eq!(wetness(&dry), 0.0);
    // The surfaces and the robots are the same.
    assert_eq!(wet.floor().surface(1.0, 1.0), dry.floor().surface(1.0, 1.0));
    assert_eq!(wet.robot(0).x, dry.robot(0).x);
    let idle = vec![Command::default(); 2];
    for _ in 0..(300.0 / CONTROL_STEP) as usize {
        dry.step(&idle);
    }
    wet.step(&idle);
    assert!(dry.spills().is_empty(), "spills in a dry world");
    assert_eq!(wetness(&dry), 0.0);
    dry.reset();
    assert_eq!(wetness(&dry), 0.0);
}
