//! Checks the simulator against results that can be worked out by hand.

use gripmap_sim::battery::{BatteryParams, BatteryState};
use gripmap_sim::motor::MotorState;
use gripmap_sim::rng::Rng;
use gripmap_sim::robot::{GRAVITY, MAX_ITERATIONS, REAR_LEFT};
use gripmap_sim::sensors::{Imu, counts_per_wheel_turn, encoder_counts};
use gripmap_sim::tyre::{Patch, REFERENCE_LOAD};
use gripmap_sim::*;

const OFF: [f32; 4] = [0.0; 4];

fn floor(surface: Surface) -> Floor {
    Floor::uniform(40.0, 40.0, surface)
}

fn wet(surface: Surface) -> Floor {
    let mut f = floor(surface);
    f.drying_time = 1e9;
    f.spill(0.0, 0.0, 1000.0, 0.0);
    f
}

fn fr1() -> RobotParams {
    RobotParams::fr1()
}

/// A tyre without load sensitivity or Stribeck peak, for hand formulas.
fn ideal(mut p: RobotParams) -> RobotParams {
    p.tyre.static_ratio = 1.0;
    p.tyre.load_exponent = 0.0;
    p
}

/// Friction coefficient of the tyre on the floor at the origin, worked out from
/// the table in docs/ROBOT.md rather than by the code under test.
fn grip(f: &Floor, p: &RobotParams) -> f32 {
    let c = f.contact(0.0, 0.0, 0.0);
    let (dry, wet) = (c.mu_dry * p.tyre.dry, c.mu_wet * p.tyre.wet);
    (dry * (1.0 - c.wetness) + wet * c.wetness) * p.tyre.wear
}

fn run(robot: &mut Robot, currents: [f32; 4], floor: &Floor, seconds: f32) {
    for _ in 0..(seconds / MAX_STEP).round() as usize {
        robot.step(currents, floor, 0.0, MAX_STEP);
    }
}

fn drive(params: RobotParams, command: Command, floor: &Floor, seconds: f32) -> Robot {
    let mut robot = Robot::new(params, 0.0, 0.0, 0.0);
    let mut controller = WheelSpeedController::default();
    for i in 0..(seconds / CONTROL_STEP).round() as usize {
        control_step(&mut robot, &mut controller, command, floor, i as f32 * CONTROL_STEP);
    }
    robot
}

fn assert_close(actual: f32, expected: f32, relative: f32, what: &str) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "{what}: got {actual}, expected {expected} +-{}%",
        relative * 100.0
    );
}

/// Distance a robot sliding sideways at `speed` with its motors off travels
/// before it stops.
fn slide_distance(params: RobotParams, f: &Floor, speed: f32) -> f32 {
    let mut robot = Robot::new(params, 0.0, 0.0, 0.0);
    robot.set_velocity(0.0, speed, 0.0);
    run(&mut robot, OFF, f, 8.0);
    assert!(robot.velocity().1.abs() < 1e-3);
    robot.y
}

// ---------------------------------------------------------------- the parts

/// (mass, size, centre) of every part in the table of docs/ROBOT.md, written
/// out again here so the sums in `Body` are checked against separate arithmetic.
fn parts_table(payload: (f64, f64, f64)) -> Vec<(f64, [f64; 3], [f64; 3])> {
    let mut parts = vec![
        (12.0, [0.60, 0.40, 0.18], [0.0, 0.0, 0.17]),
        (5.80, [0.197, 0.166, 0.176], [-0.05, 0.0, 0.16]),
        (2.5, [0.20, 0.20, 0.08], [0.12, 0.0, 0.22]),
        (1.2, [0.10, 0.10, 0.20], [0.20, 0.0, 0.40]),
        (4.0, [0.62, 0.46, 0.01], [0.0, 0.0, 0.30]),
        (3.0, [0.72, 0.54, 0.15], [0.0, 0.0, 0.15]),
        (payload.0, [0.40, 0.40, 0.30], [payload.1, payload.2, 0.455]),
    ];
    for x in [-0.20, 0.20] {
        for (y_drive, y_wheel) in [(-0.15, -0.25), (0.15, 0.25)] {
            parts.push((0.48 + 0.46 + 0.06, [0.042, 0.162, 0.042], [x, y_drive, 0.10]));
            parts.push((1.5, [0.20, 0.05, 0.20], [x, y_wheel, 0.10]));
        }
    }
    parts
}

#[test]
fn parts_table_gives_mass_centre_of_mass_and_yaw_inertia() {
    for payload in [(0.0, 0.0, 0.0), (40.0, 0.10, -0.05)] {
        let parts = parts_table(payload);
        let mass: f64 = parts.iter().map(|p| p.0).sum();
        let com = |k: usize| parts.iter().map(|p| p.0 * p.2[k]).sum::<f64>() / mass;
        let (cx, cy, cz) = (com(0), com(1), com(2));
        let inertia: f64 = parts
            .iter()
            .map(|(m, s, c)| {
                m / 12.0 * (s[0] * s[0] + s[1] * s[1])
                    + m * ((c[0] - cx).powi(2) + (c[1] - cy).powi(2))
            })
            .sum();

        let p = fr1().with_payload(payload.0 as f32, payload.1 as f32, payload.2 as f32);
        assert_close(p.body.mass, mass as f32, 1e-6, "mass");
        assert_close(p.body.com.0, cx as f32, 1e-4, "com x");
        assert_close(p.body.com_height, cz as f32, 1e-5, "com height");
        assert_close(p.body.yaw_inertia, inertia as f32, 1e-5, "yaw inertia");
        assert!((p.body.com.1 - cy as f32).abs() < 1e-6, "com y {} vs {cy}", p.body.com.1);
        if payload.0 == 0.0 {
            assert_close(p.body.mass, 38.5, 1e-6, "empty mass");
        }
    }
    // The empty robot: x moments -0.29 + 0.30 + 0.24 over 38.5 kg.
    assert_close(fr1().body.com.0, 0.25 / 38.5, 1e-4, "empty com x");
    // Pneumatic wheels weigh 0.2 kg less each.
    assert_close(fr1().with_tyre(TyreType::Pneumatic).body.mass, 38.5 - 0.8, 1e-6, "mass");
}

// -------------------------------------------------------------- the tyre

/// Sliding sideways, the only force is mu*m*g, so distance = v^2 / (2 mu g).
#[test]
fn sideways_slide_matches_coulomb_stopping_distance() {
    for f in [floor(Surface::Concrete), floor(Surface::Polished), wet(Surface::Polished)] {
        let p = ideal(fr1());
        let v = 1.5;
        let expected = v * v / (2.0 * grip(&f, &p) * GRAVITY);
        assert_close(slide_distance(p, &f, v), expected, 0.02, "slide distance");
    }
}

/// With far more torque than grip, acceleration is limited to mu*g.
#[test]
fn acceleration_is_limited_by_grip() {
    let f = wet(Surface::Polished);
    let p = ideal(fr1());
    let mu = grip(&f, &p);
    let mut robot = Robot::new(p, 0.0, 0.0, 0.0);
    let t = 0.5;
    run(&mut robot, [15.0; 4], &f, t);
    assert_close(robot.velocity().0, mu * GRAVITY * t, 0.03, "wheelspin launch speed");
    assert!(robot.wheels.iter().all(|w| w.slip_speed() > 0.3), "wheels should be spinning");
}

#[test]
fn tyre_force_stays_within_friction_limit() {
    let f = Floor::random(12.0, 8.0, 3);
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    let mut rng = Rng::new(1);
    let (mut steps, mut capped, mut worst) = (0, 0, 0.0f32);
    for _ in 0..400 {
        let currents = std::array::from_fn(|_| rng.range(-15.0, 15.0));
        for _ in 0..20 {
            robot.step(currents, &f, 0.0, MAX_STEP);
            steps += 1;
            capped += !robot.settled as usize;
            for w in &robot.wheels {
                let used = w.force.0.hypot(w.force.1);
                assert!(
                    used <= w.peak_limit * 1.005 + 0.001,
                    "force {used} over limit {}",
                    w.peak_limit
                );
                assert!(w.peak_limit <= w.sliding_limit * robot.params.tyre.static_ratio * 1.0001);
                if w.peak_limit > 1.0 {
                    worst = worst.max(used / w.peak_limit);
                }
            }
        }
    }
    println!(
        "{capped} of {steps} steps hit the iteration cap {MAX_ITERATIONS}; worst force/limit {worst}"
    );
    assert!(capped * 1000 < steps, "solver hit its cap in {capped} of {steps} steps");
}

#[test]
fn wheel_loads_sum_to_weight() {
    let p = fr1().with_payload(25.0, 0.12, -0.08);
    let weight = p.body.mass * GRAVITY;
    let f = floor(Surface::Concrete);
    let mut robot = Robot::new(p, 0.0, 0.0, 0.0);
    for _ in 0..300 {
        robot.step([10.0, 4.0, 10.0, 4.0], &f, 0.0, MAX_STEP);
        let total: f32 = robot.wheels.iter().map(|w| w.load).sum();
        assert_close(total, weight, 1e-4, "total load");
    }
}

/// Deceleration of a robot sliding sideways with its motors off, from the
/// moment balance of docs/ROBOT.md: the friction pushes weight toward the
/// leading side, and the tyres grip as (N / 94 N)^-exponent.
fn sliding_deceleration(p: &RobotParams, f: &Floor) -> f32 {
    let b = &p.body;
    let lean = b.com_height / GRAVITY;
    let quarter = b.mass * GRAVITY / 4.0;
    let mut a = grip(f, p) * GRAVITY;
    for _ in 0..100 {
        let fx = b.com.0 / p.half_wheelbase;
        let fy = ((b.com.1 + lean * a) / p.half_track).clamp(-1.0, 1.0);
        let mut force = 0.0;
        for sx in [1.0f32, -1.0] {
            for sy in [1.0f32, -1.0] {
                let n = quarter * (1.0 + sx * fx) * (1.0 + sy * fy);
                force += grip(f, p) * (n / REFERENCE_LOAD).powf(-p.tyre.load_exponent) * n;
            }
        }
        a = force / b.mass;
    }
    a
}

/// Grip falls with load as (N / 94 N)^-exponent: a heavier robot slides further
/// than constant-mu friction would give.
#[test]
fn grip_falls_with_load() {
    let t = fr1().tyre;
    assert_close(
        t.sliding_mu(0.7, 2.0 * 94.0),
        0.7 * 2.0f32.powf(-0.1),
        1e-5,
        "mu at twice the load",
    );
    assert_close(t.sliding_mu(0.7, 94.0), 0.7, 1e-6, "mu at the reference load");

    let f = floor(Surface::Concrete);
    let v = 1.5;
    let mut mus = vec![];
    for payload in [0.0, 40.0] {
        let p = fr1().with_payload(payload, 0.0, 0.0);
        // The Stribeck peak shortens the stop by well under 1%.
        let a = sliding_deceleration(&p, &f);
        let d = slide_distance(p, &f, v);
        assert_close(d, v * v / (2.0 * a), 0.015, &format!("slide distance with {payload} kg"));
        mus.push(a / GRAVITY);
    }
    // Twice the weight, and a taller centre of mass: less grip per newton.
    assert!(mus[1] < 0.95 * mus[0], "{mus:?}");
}

/// Held at a small slip speed until the bristles settle, the tyre pulls with
/// g(s) N: static grip above sliding grip by the table's ratio.
#[test]
fn stribeck_peak_lifts_grip_at_low_slip() {
    let t = fr1().tyre;
    let (mu, load, dt) = (0.68f32, 94.4f32, MAX_STEP);
    assert_close(t.friction(mu, 0.0), mu * 1.15, 1e-6, "static grip");
    assert_close(t.friction(mu, 2.0), mu, 1e-4, "sliding grip");
    let pull = |speed: f32| {
        let (mut z, mut force) = ([0.0f32; 3], 0.0);
        for _ in 0..5000 {
            let slip = [speed, 0.0, 0.0];
            let lin = t.linearise(&Patch { grip: mu, load, slip, roll_speed: 0.0, bristle: z }, dt);
            force = lin.force(slip)[0];
            z = lin.bristle_after(z, slip, dt);
        }
        force / (mu * load)
    };
    for speed in [0.005f32, 0.05, 0.1, 0.3, 1.0] {
        assert_close(
            pull(speed),
            1.0 + 0.15 * (-speed / 0.1).exp(),
            0.005,
            &format!("pull at {speed} m/s"),
        );
    }
    assert_close(pull(0.005) / pull(1.0), 1.15 * 0.9937, 0.005, "static over sliding");

    // A sliding robot loses the peak: the bristles lag the fast change of slip
    // speed as it stops, so it only partly shows (about 5%).
    let f = floor(Surface::Concrete);
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    robot.set_velocity(0.0, 0.5, 0.0);
    let (mut peak, mut early) = (0.0f32, 0.0f32);
    for i in 0..1500 {
        robot.step(OFF, &f, 0.0, MAX_STEP);
        let pull: f32 = robot.wheels.iter().map(|w| w.force.1.abs()).sum();
        let sliding: f32 = robot.wheels.iter().map(|w| w.sliding_limit).sum();
        peak = peak.max(pull / sliding);
        if i == 20 {
            early = pull / sliding;
        }
    }
    assert!(early < 1.01, "fast sliding pulls with the sliding grip, got {early}");
    assert!(peak > 1.03 && peak < 1.15 * 1.01, "peak pull is {peak} of sliding grip");
}

/// On a wet floor soft rubber grips best, then 75A, then 92A, in the ratio of
/// the table's wet factors.
#[test]
fn tyres_rank_on_wet_floor() {
    let f = wet(Surface::Tile);
    let d = |kind| slide_distance(fr1().with_tyre(kind), &f, 1.5);
    let (soft, pu75, pu92, air) = (
        d(TyreType::SoftRubber),
        d(TyreType::Polyurethane75A),
        d(TyreType::Polyurethane92A),
        d(TyreType::Pneumatic),
    );
    assert!(air < soft && soft < pu75 && pu75 < pu92, "{air} {soft} {pu75} {pu92}");
    assert_close(pu75 / soft, 1.0 / 0.75, 0.03, "75A against soft");
    assert_close(pu92 / soft, 1.0 / 0.55, 0.03, "92A against soft");
    assert_close(soft / air, 1.05, 0.03, "soft against pneumatic");
}

/// A tyre rolling at 1 m/s with a small slip angle: the side force builds up
/// over about 1/kappa of travel, and settles at sigma0/kappa * angle * N.
#[test]
fn side_force_builds_up_with_slip_angle() {
    let tyre = fr1().tyre;
    let (n, speed, dt) = (94.4f32, 1.0f32, MAX_STEP);
    let kappa = 7.0 / (6.0 * 0.028);
    assert_close(tyre.rolling_rate(), kappa, 1e-5, "kappa");
    for angle in [0.001f32, 0.002, 0.003, 0.005] {
        let slip = [0.0, -angle * speed, 0.0];
        let (mut z, mut force) = ([0.0f32; 3], vec![]);
        for _ in 0..500 {
            let patch = Patch { grip: 0.68, load: n, slip, roll_speed: speed, bristle: z };
            let lin = tyre.linearise(&patch, dt);
            force.push(-lin.force(slip)[1]);
            z = lin.bristle_after(z, slip, dt);
        }
        let steady = tyre.sigma0 / kappa * angle * n;
        let (first, last) = (force[0], force[499]);
        let tol = if angle <= 0.001 { 0.03 } else { 0.10 };
        assert_close(last, steady, tol, &format!("side force at {angle} rad"));
        // After one relaxation length (1/kappa of travel) it is about 63% there.
        let one_length = force[(1.0 / kappa / speed / dt) as usize];
        assert!(first < 0.5 * steady, "force must not jump to its final value, {first}");
        assert!(one_length > 0.55 * steady && one_length < 0.85 * steady, "{one_length}");
    }
}

/// Parked on the floor after braking, the bristles hold the robot still.
#[test]
fn braked_robot_stays_put() {
    let f = floor(Surface::Concrete);
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    robot.set_velocity(0.5, 0.0, 0.0);
    let mut controller = WheelSpeedController::default();
    let hold = Command::default();
    let mut t = 0.0;
    let mut go = |robot: &mut Robot, seconds: f32| {
        for _ in 0..(seconds / CONTROL_STEP).round() as usize {
            control_step(robot, &mut controller, hold, &f, t);
            t += CONTROL_STEP;
        }
    };
    go(&mut robot, 2.0);
    let (x, y, yaw) = (robot.x, robot.y, robot.yaw);
    assert!(x > 0.005 && x < 0.04, "braking distance {x}");
    go(&mut robot, 10.0);
    let moved = (robot.x - x).hypot(robot.y - y);
    let (vx, vy) = robot.velocity();
    assert!(moved < 1e-3, "creeps {moved} m in 10 s");
    assert!(vx.hypot(vy) < 1e-4 && robot.yaw_rate.abs() < 1e-4, "velocity {vx} {vy}");
    assert!((robot.yaw - yaw).abs() < 1e-3);
    println!("braked stop: slid {x} m, then crept {moved} m in 10 s, v {}", vx.hypot(vy));
}

// ---------------------------------------------------------------- the motor

/// Winding and housing temperature of a motor held at constant current, solved
/// by hand: steady state P = I^2 R25 (1 + alpha (Tw - 25)),
/// Th = 25 + P Rha, Tw = Th + P Rwh.
fn thermal_steady_state(current: f64) -> (f64, f64) {
    let mut tw = 25.0;
    for _ in 0..200 {
        let power = current * current * 0.299 * (1.0 + 0.0039 * (tw - 25.0));
        tw = 25.0 + power * (4.7 + 1.9);
    }
    let power = current * current * 0.299 * (1.0 + 0.0039 * (tw - 25.0));
    (tw, 25.0 + power * 4.7)
}

#[test]
fn six_amps_settle_at_the_hand_solved_winding_temperature() {
    let motor = fr1().motor;
    let (tw, th) = thermal_steady_state(6.0);
    assert!(tw < 155.0 && tw > 120.0 && tw < 125.0, "hand solution {tw}");

    let mut state = MotorState::cold(&motor);
    // Start-up rate: all of I^2 R25 goes into the winding, 1.9 K/s... = P / Cw.
    state.heat(&motor, 6.0, 0.1);
    assert_close(
        (state.winding_temp - 25.0) as f32,
        36.0 * 0.299 / (41.5 / 1.9) * 0.1,
        1e-3,
        "warm-up",
    );

    let mut state = MotorState::cold(&motor);
    for _ in 0..200_000 {
        state.heat(&motor, 6.0, 0.05);
    }
    assert!((state.winding_temp - tw).abs() < 0.05, "{} vs {tw}", state.winding_temp);
    assert!((state.housing_temp - th).abs() < 0.05, "{} vs {th}", state.housing_temp);
    assert!(state.winding_temp < motor.max_winding_temp as f64);
    println!(
        "6 A: winding {} C (hand {tw}), housing {} C (hand {th})",
        state.winding_temp, state.housing_temp
    );
}

/// With the tyres off the floor's grip the wheels spin freely. The driver is out
/// of voltage: 0.95 V = R I + Kt n wm, with I the current that carries the
/// no-load losses of the motor, gearbox and tyre rolling resistance.
#[test]
fn no_load_speed_is_set_by_battery_voltage() {
    let mut p = fr1();
    p.tyre.wear = 0.0;
    let f = floor(Surface::Concrete);
    let mut robot = Robot::new(p, 0.0, 0.0, 0.0);
    run(&mut robot, [15.0; 4], &f, 3.0);
    let (kt, n, r25) = (0.0302f32, 42.875f32, 0.299f32);
    let kn = kt * n;
    let v = robot.battery.voltage;
    assert!(v > 26.0 && v < 27.4, "battery voltage {v}");
    let m = &robot.motors[0];
    let r = r25 * (1.0 + 0.0039 * (m.winding_temp as f32 - 25.0));
    let rolling = (0.012 + 0.003) * robot.wheels[0].load * 0.10;
    // kn I = kn I0 + drag + 0.28 kn I + rolling
    let current = (kn * 0.137 + 0.15 + rolling) / (0.72 * kn);
    assert_close(m.current, current, 0.01, "no-load current");
    let expected = (0.95 * v - r * current) / kn;
    assert_close(m.speed, expected, 0.003, "no-load speed");
    assert!(m.speed < 0.95 * v / kn, "drag must lower the speed");
    assert_close(robot.wheel_speed[0], m.speed, 1e-3, "wheel follows motor");
    println!(
        "no load: {} rad/s (hand {expected}), ideal {}, current {} A (hand {current})",
        m.speed,
        0.95 * v / kn,
        m.current
    );
}

#[test]
fn stall_current_is_clamped_and_falls_with_temperature() {
    let f = floor(Surface::Concrete);
    for (temp, limit) in [(25.0, 15.0), (130.0, 15.0), (142.5, 7.5), (155.0, 0.0), (170.0, 0.0)] {
        let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
        for m in &mut robot.motors {
            m.winding_temp = temp;
        }
        // One step from rest: the wheels cannot have moved yet.
        robot.step([30.0, -30.0, 30.0, -30.0], &f, 0.0, MAX_STEP);
        for (i, m) in robot.motors.iter().enumerate() {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            assert!(
                (m.current - sign * limit).abs() < 0.02,
                "{temp} C: current {} want {limit}",
                m.current
            );
        }
    }
    // A weaker demand passes unchanged.
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    robot.step([4.0; 4], &f, 0.0, MAX_STEP);
    assert!((robot.motors[0].current - 4.0).abs() < 0.01);
}

/// At 15 A the shaft delivers n Kt I eta minus the no-load losses, about 14 Nm.
/// What the motor makes beyond what it spends on its own rotor is what the
/// wheel gets, so torque plus rotor inertia times acceleration is the figure.
#[test]
fn gripping_wheels_get_about_14_nm_at_15_amps() {
    // Heavy, on carpet, and a rear wheel (acceleration loads it): it rolls
    // rather than spins.
    let f = floor(Surface::Carpet);
    let mut robot = Robot::new(fr1().with_payload(40.0, 0.0, 0.0), 0.0, 0.0, 0.0);
    robot.set_velocity(0.5, 0.0, 0.0);
    let jm = robot.params.motor_inertia();
    let wheel = REAR_LEFT;
    run(&mut robot, [15.0; 4], &f, 0.05);
    let (mut torque, mut worst_slip, steps) = (0.0, 0.0f32, 30);
    let speed0 = robot.motors[wheel].speed;
    for _ in 0..steps {
        robot.step([15.0; 4], &f, 0.0, MAX_STEP);
        torque += robot.motors[wheel].torque;
        worst_slip = worst_slip.max(robot.wheels[wheel].slip_speed());
    }
    let spin_up = jm * (robot.motors[wheel].speed - speed0) / (steps as f32 * MAX_STEP);
    let available = torque / steps as f32 + spin_up;
    let kn = 0.0302 * 42.875;
    let expected = 0.72 * kn * 15.0 - (kn * 0.137 + 0.15);
    assert_close(available, expected, 0.01, "torque from 15 A");
    assert!((available - 14.0).abs() < 0.5, "about 14 Nm, got {available}");
    assert!(worst_slip < 0.15, "wheel must be gripping: slip {worst_slip}");
    println!(
        "15 A: shaft {} Nm + rotor {spin_up} Nm = {available} Nm (hand {expected})",
        torque / steps as f32
    );
}

/// Reversing a loaded motor: the wheel feels no torque while the gear teeth
/// cross the 1 degree backlash.
#[test]
fn reversing_the_motor_crosses_the_backlash_first() {
    let f = floor(Surface::Concrete);
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    run(&mut robot, [2.0; 4], &f, 0.2);
    let push = robot.motors[0].torque;
    let twist = robot.motors[0].twist;
    let b = 0.5f64.to_radians();
    assert!(push > 1.0, "teeth must be in contact, torque {push}");
    assert!(((twist as f64 - b) - push as f64 / 3000.0).abs() < 1e-5, "twist {twist}");
    let wheel_before = robot.wheel_speed[0];

    // Fine steps, so that one step moves the teeth by about 0.01 degree.
    let dt = MAX_STEP / 10.0;
    let (motor0, mut wheel_angle) = (robot.motor_angle[0], 0.0f64);
    let (mut before, mut after) = (0.0f64, 0.0f64);
    let (mut torque_in_gap, mut steps_in_gap, mut wheel_in_gap) = (0.0f32, 0, 0.0f32);
    for _ in 0..3000 {
        robot.step([-2.0; 4], &f, 0.0, dt);
        wheel_angle += (robot.wheel_speed[0] * dt) as f64;
        let relative = (robot.motor_angle[0] - motor0) - wheel_angle;
        let m = &robot.motors[0];
        if (m.twist as f64) < -b {
            after = relative;
            break;
        }
        before = relative;
        wheel_in_gap = robot.wheel_speed[0];
        if (m.twist as f64).abs() < b {
            steps_in_gap += 1;
            torque_in_gap = torque_in_gap.max(m.torque.abs());
        }
    }
    // The other tooth is reached once the twist has gone from `twist` to -b.
    let expected = twist as f64 + b;
    println!(
        "backlash: relative angle {before} .. {after} when crossed, expected {expected}; {steps_in_gap} steps in the gap, torque there {torque_in_gap}"
    );
    assert!(after != 0.0, "the other tooth was never reached");
    assert!(before.abs() <= expected && expected <= after.abs(), "{before} {after} vs {expected}");
    assert!((after.abs() - before.abs()) < 0.012 * expected, "step too coarse");
    assert!(steps_in_gap > 100, "only {steps_in_gap} steps in the gap");
    assert!(torque_in_gap < 1e-4, "the wheel feels {torque_in_gap} Nm inside the backlash");
    // The wheel rolls on while the teeth cross, slowed only by rolling resistance.
    println!("wheel speed {wheel_before} -> {wheel_in_gap}");
    assert!((wheel_in_gap - wheel_before).abs() < 0.05 * wheel_before.abs());
}

// ------------------------------------------------------------- the battery

#[test]
fn battery_counts_coulombs_and_sags_under_load() {
    let b = BatteryParams::lf_20_24();
    // OCV by hand from the table: 0.5 is halfway between 26.8 and 26.85 at 0.4/0.6.
    assert_close(b.ocv(0.5), 26.825, 1e-5, "ocv");
    assert_close(b.ocv(0.0), 17.0, 1e-6, "ocv at empty");
    assert_close(b.ocv(1.0), 27.4, 1e-6, "ocv at full");
    assert_close(b.ocv(0.075), 25.45, 1e-5, "ocv between 5 and 10 percent");
    let (v, i) = b.load(0.5, (26.825 - 0.035 * 20.0) * 20.0);
    assert_close(i, 20.0, 1e-4, "current");
    assert_close(v, 26.825 - 0.7, 1e-4, "voltage sag at 20 A");

    // Constant 10 A for half an hour takes 10 * 1800 / 3600 = 5 Ah of 20.
    let mut state = BatteryState::new(&b, 1.0);
    for _ in 0..3600 {
        let power = (b.ocv(state.soc) - 0.035 * 10.0) * 10.0 - b.electronics_power;
        state.step(&b, power, 0.5);
    }
    assert_close(state.soc as f32, 0.75, 1e-3, "state of charge");
    assert_close(state.current, 10.0, 1e-3, "current");
    assert_close(state.voltage, b.ocv(state.soc) - 0.35, 1e-4, "voltage");
}

#[test]
fn bms_opens_below_20_volts_and_stops_the_motors() {
    let f = floor(Surface::Concrete);
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    robot.battery.soc = 0.0062; // open-circuit 20.22 V
    robot.step(OFF, &f, 0.0, MAX_STEP);
    assert!(!robot.battery.cut_off && robot.battery.voltage > 20.0, "{:?}", robot.battery);
    for _ in 0..5 {
        robot.step([15.0; 4], &f, 0.0, MAX_STEP);
    }
    assert!(robot.battery.cut_off, "15 A each must pull the pack below 20 V: {:?}", robot.battery);
    let v = robot.velocity().0;
    for _ in 0..500 {
        robot.step([15.0; 4], &f, 0.0, MAX_STEP);
        assert!(robot.motors.iter().all(|m| m.current == 0.0));
    }
    assert!(robot.velocity().0 < v + 1e-3, "no push once open");
    assert_eq!(robot.battery.current, 0.0);
}

#[test]
fn robot_battery_current_matches_charge_drawn() {
    let f = floor(Surface::Concrete);
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    let mut controller = WheelSpeedController::default();
    let mut drawn = 0.0f64;
    for i in 0..250 {
        let command = Command { linear: 0.8, angular: 0.5 };
        for k in 0..SUBSTEPS {
            let c = controller.update(&robot, command, MAX_STEP);
            robot.step(c, &f, (i * SUBSTEPS + k) as f32 * MAX_STEP, MAX_STEP);
            drawn += (robot.battery.current * MAX_STEP) as f64;
        }
    }
    let used = (1.0 - robot.battery.soc) * 20.0 * 3600.0;
    assert!((used - drawn).abs() < 1e-3 * drawn, "soc says {used} C, current says {drawn} C");
    assert!(robot.battery.current > 40.0 / 27.4 * 0.9);
}

// ------------------------------------------------------------ the whole robot

/// With the motors off there is nothing to add energy.
#[test]
fn unpowered_robot_only_loses_energy() {
    let f = Floor::random(12.0, 8.0, 5);
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.3);
    robot.set_velocity(1.0, 0.8, 3.0);
    let total = |r: &Robot| r.kinetic_energy() + r.stored_energy();
    let mut energy = total(&robot);
    for _ in 0..4000 {
        robot.step(OFF, &f, 0.0, MAX_STEP);
        let now = total(&robot);
        assert!(now <= energy * 1.0001 + 1e-6, "energy rose from {energy} to {now}");
        energy = now;
    }
    println!("unpowered: energy left {energy} J");
    assert!(energy < 1e-4, "energy left {energy}");
}

/// Equal currents drive straight; opposite currents spin the robot in place.
/// The payload puts the centre of mass over the robot centre, so the spin has
/// no sideways push.
#[test]
fn equal_currents_drive_straight_and_opposite_currents_spin_in_place() {
    let f = floor(Surface::Concrete);
    let p = fr1().with_payload(10.0, -0.025, 0.0);
    assert!(p.body.com.0.abs() < 1e-6 && p.body.com.1.abs() < 1e-6);

    let mut straight = Robot::new(p.clone(), 0.0, 0.0, 0.0);
    run(&mut straight, [3.0; 4], &f, 3.0);
    assert!(straight.x > 0.5 && straight.y.abs() < 1e-3 && straight.yaw.abs() < 1e-3);

    let mut spin = Robot::new(p, 0.0, 0.0, 0.0);
    run(&mut spin, [-9.0, 9.0, -9.0, 9.0], &f, 3.0);
    assert!(spin.yaw_rate > 0.1, "yaw rate {}", spin.yaw_rate);
    assert!(spin.x.hypot(spin.y) < 1e-3, "drifts to {} {}", spin.x, spin.y);
}

/// Mirroring the command must mirror the motion.
#[test]
fn left_and_right_are_symmetric() {
    let f = floor(Surface::Tile);
    let mut a = Robot::new(fr1(), 0.0, 0.0, 0.0);
    let mut b = a.clone();
    run(&mut a, [2.0, 6.0, 2.0, 6.0], &f, 2.0);
    run(&mut b, [6.0, 2.0, 6.0, 2.0], &f, 2.0);
    assert!((a.x - b.x).abs() < 1e-3 && (a.y + b.y).abs() < 1e-3 && (a.yaw + b.yaw).abs() < 1e-3);
}

/// What was seen on a real skid-steer: a current that drives it forward easily is
/// not enough to turn it on the spot, because all four tyres must scrub sideways.
#[test]
fn turning_in_place_needs_more_current_than_driving() {
    let f = floor(Surface::Concrete);
    let least_current = |turn: f32| {
        (1..=300)
            .map(|i| i as f32 * 0.05)
            .find(|&u| {
                let mut r = Robot::new(fr1(), 0.0, 0.0, 0.0);
                run(&mut r, [u * turn, u, u * turn, u], &f, 1.0);
                // 0.05 m/s measured at the wheels in both cases.
                r.velocity().0.abs().max(r.yaw_rate.abs() * r.params.half_track) > 0.05
            })
            .expect("robot never moved")
    };
    let (forward, spin) = (least_current(1.0), least_current(-1.0));
    println!("least current: forward {forward} A, spin {spin} A");
    assert!(spin > 2.0 * forward, "forward {forward}, spin {spin}");
}

/// The wheelbase is shorter than the track so the robot can turn on the spot
/// without overloading the motors: empty it needs under the 6 A rating per
/// motor, with 40 kg on top more.
#[test]
fn turning_on_the_spot_loads_the_motors_by_payload() {
    let f = floor(Surface::Concrete);
    let command = Command { linear: 0.0, angular: 2.0 };
    let mut currents = vec![];
    for payload in [0.0, 40.0] {
        let mut robot = Robot::new(fr1().with_payload(payload, 0.0, 0.0), 0.0, 0.0, 0.0);
        let mut controller = WheelSpeedController::default();
        let (mut sum, mut count) = (0.0f32, 0);
        for i in 0..250 {
            control_step(&mut robot, &mut controller, command, &f, 0.0);
            if i >= 150 {
                sum += robot.motors.iter().map(|m| m.current.abs()).sum::<f32>();
                count += 4;
            }
        }
        let mean = sum / count as f32;
        println!("turning in place, {payload} kg: {mean} A per motor, yaw rate {}", robot.yaw_rate);
        assert!(robot.yaw_rate > 0.3, "robot must be turning, yaw rate {}", robot.yaw_rate);
        currents.push(mean);
    }
    assert!(currents[0] < 6.0, "empty robot needs {} A per motor", currents[0]);
    assert!(currents[1] > 6.0, "loaded robot needs only {} A per motor", currents[1]);
}

/// Left wheels on dry floor and right wheels on wet: braking pulls it left.
#[test]
fn split_grip_yaws_the_robot() {
    let mut f = floor(Surface::Polished);
    f.drying_time = 1e9;
    f.fill_rect(0.0, 10.0, 20.0, 10.0, Surface::Concrete);
    for i in 0..60 {
        f.spill(-1.0 + i as f32 * 0.1, -0.65, 0.6, 0.0);
    }
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    robot.set_velocity(1.8, 0.0, 0.0);
    run(&mut robot, [-6.0; 4], &f, 0.25);
    assert!(robot.yaw > 0.05, "yaw {}", robot.yaw);
}

/// The trajectory must not depend on the step: halving and dividing by ten
/// give nearly the same path, with the speed loop running at the physics rate.
#[test]
fn step_size_is_converged() {
    let f = floor(Surface::Tile);
    let simulate = |dt: f32| {
        let mut r = Robot::new(fr1(), 0.0, 0.0, 0.0);
        let mut c = WheelSpeedController::default();
        for i in 0..(3.0 / dt).round() as usize {
            let t = i as f32 * dt;
            let command = if t < 1.5 {
                Command { linear: 0.6, angular: 0.8 }
            } else {
                Command { linear: 0.9, angular: -0.5 }
            };
            let currents = c.update(&r, command, dt);
            r.step(currents, &f, t, dt);
        }
        r
    };
    let reference = simulate(MAX_STEP / 10.0);
    for dt in [MAX_STEP, MAX_STEP / 2.0] {
        let r = simulate(dt);
        let gap = (r.x - reference.x).hypot(r.y - reference.y);
        println!("dt {dt}: position {gap} m, yaw {} rad from dt/10", (r.yaw - reference.yaw).abs());
        assert!(gap < 0.002, "dt {dt}: position differs by {gap} m");
        assert!((r.yaw - reference.yaw).abs() < 0.001, "{} vs {}", r.yaw, reference.yaw);
    }
}

#[test]
fn robot_at_rest_stays_at_rest() {
    let r = drive(fr1(), Command::default(), &floor(Surface::Carpet), 5.0);
    assert_eq!((r.x, r.y, r.yaw), (0.0, 0.0, 0.0));
}

#[test]
fn controller_reaches_commanded_speed() {
    let r = drive(fr1(), Command { linear: 0.3, angular: 0.0 }, &floor(Surface::Concrete), 3.0);
    println!("controller: {} m/s for 0.3", r.velocity().0);
    assert_close(r.velocity().0, 0.3, 0.01, "speed");
}

/// The phase 1 goal: on a wet floor the robot visibly misses the dry path.
#[test]
fn robot_slides_wide_on_wet_floor() {
    let go = |f: &Floor| {
        let mut r = Robot::new(fr1(), 0.0, 0.0, 0.0);
        r.set_velocity(1.5, 0.0, 0.0);
        let mut c = WheelSpeedController::default();
        for _ in 0..75 {
            control_step(&mut r, &mut c, Command { linear: 1.5, angular: 1.5 }, f, 0.0);
        }
        r
    };
    let (dry, wet) = (go(&floor(Surface::Concrete)), go(&wet(Surface::Polished)));
    let gap = (dry.x - wet.x).hypot(dry.y - wet.y);
    assert!(gap > 0.2, "dry and wet paths only differ by {gap} m");
}

#[test]
fn spills_lower_grip_and_dry_out() {
    let mut f = floor(Surface::Tile);
    let dry = f.contact(0.0, 0.0, 0.0).mu();
    f.spill(0.0, 0.0, 1.0, 10.0);
    let fresh = f.contact(0.0, 0.0, 10.0).mu();
    let later = f.contact(0.0, 0.0, 10.0 + f.drying_time).mu();
    let dried = f.contact(0.0, 0.0, 10.0 + 10.0 * f.drying_time).mu();
    assert!(fresh < later && later < dried);
    assert_close(dried, dry, 0.01, "dried mu");
    assert_eq!(f.contact(5.0, 0.0, 10.0).mu(), dry, "spill must stay local");
}

/// The floors add rolling resistance of their own on top of the tyre's.
#[test]
fn floors_add_the_specified_rolling_resistance() {
    for (surface, expected) in [
        (Surface::Concrete, 0.003),
        (Surface::Tile, 0.002),
        (Surface::Polished, 0.001),
        (Surface::Carpet, 0.04),
    ] {
        assert_eq!(floor(surface).contact(0.0, 0.0, 0.0).rolling, expected);
    }
    // Rolling on carpet costs more than on concrete: coasting from 1 m/s.
    let coast = |s| {
        let mut r = Robot::new(fr1(), 0.0, 0.0, 0.0);
        r.set_velocity(1.0, 0.0, 0.0);
        run(&mut r, OFF, &floor(s), 2.0);
        r.x
    };
    assert!(coast(Surface::Carpet) < 0.8 * coast(Surface::Concrete));
}

#[test]
fn worlds_are_reproducible() {
    let go = |seed| {
        drive(fr1(), Command { linear: 1.0, angular: 0.8 }, &Floor::random(12.0, 8.0, seed), 5.0)
    };
    assert_eq!(go(42), go(42));
    assert_ne!(go(42), go(43));
}

/// Light wheels that lose grip must not make the speed controller oscillate.
#[test]
fn wheel_controller_does_not_chatter_on_slippery_floor() {
    let f = wet(Surface::Polished);
    for kind in TyreType::ALL {
        let command = Command { linear: 0.4, angular: 0.6 };
        let mut robot = Robot::new(fr1().with_tyre(kind), 0.0, 0.0, 0.0);
        let mut controller = WheelSpeedController::default();
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        for i in 0..200 {
            control_step(&mut robot, &mut controller, command, &f, 0.0);
            if i >= 150 {
                low = low.min(robot.wheel_speed[0]);
                high = high.max(robot.wheel_speed[0]);
            }
        }
        assert!(high - low < 0.2, "{kind:?}: left wheel swings between {low} and {high} rad/s");
    }
}

/// Load on the front pair minus the rear pair, or on the left pair minus the right.
fn load_difference(robot: &Robot, along_x: bool) -> f32 {
    let w = &robot.wheels;
    if along_x {
        w[0].load + w[1].load - w[2].load - w[3].load
    } else {
        w[0].load + w[2].load - w[1].load - w[3].load
    }
}

/// Accelerating forward loads the rear wheels. Taking moments about the centre
/// of mass, (N_front - N_rear) * half_wheelbase = m g x_com - m a h.
#[test]
fn forward_acceleration_loads_the_rear_wheels() {
    let f = floor(Surface::Concrete);
    let params = fr1();
    let mut robot = Robot::new(params.clone(), 0.0, 0.0, 0.0);
    run(&mut robot, [15.0; 4], &f, 0.2);
    // Wheelspin gives a steady acceleration, so last step's value is this step's.
    let before = robot.velocity().0;
    robot.step([15.0; 4], &f, 0.0, MAX_STEP);
    let a = (robot.velocity().0 - before) / MAX_STEP;
    assert!(a > 5.0, "should be wheelspinning at about mu g, got {a}");
    let b = &params.body;
    let expected = b.mass * (GRAVITY * b.com.0 - a * b.com_height) / params.half_wheelbase;
    let got = load_difference(&robot, true);
    assert!(got < 0.0, "front must be lighter, difference {got}");
    assert_close(got, expected, 0.03, "front minus rear load");
}

/// Sliding to the right with the motors off, friction accelerates the robot left
/// and loads the right wheels: (N_left - N_right) * half_track = m g y_com - m a h.
#[test]
fn leftward_acceleration_loads_the_right_wheels() {
    let f = floor(Surface::Concrete);
    let params = fr1().with_payload(10.0, 0.0, 0.1);
    let mut robot = Robot::new(params.clone(), 0.0, 0.0, 0.0);
    robot.set_velocity(0.0, -1.5, 0.0);
    run(&mut robot, OFF, &f, 0.05);
    let before = robot.velocity().1;
    robot.step(OFF, &f, 0.0, MAX_STEP);
    let a = (robot.velocity().1 - before) / MAX_STEP;
    assert!(a > 5.0, "friction should push left at about mu g, got {a}");
    let b = &params.body;
    let expected = b.mass * (GRAVITY * b.com.1 - a * b.com_height) / params.half_track;
    let got = load_difference(&robot, false);
    assert_close(got, expected, 0.03, "left minus right load");
}

/// World position of the centre of mass, given the robot centre pose.
fn com_world(robot: &Robot) -> (f32, f32) {
    let (s, c) = robot.yaw.sin_cos();
    let (cx, cy) = robot.params.body.com;
    (robot.x + c * cx - s * cy, robot.y + s * cx + c * cy)
}

/// With no tyre force the centre of mass moves in a straight line at constant
/// velocity while the robot spins at a constant rate.
#[test]
fn free_flight_is_a_straight_line_at_constant_speed() {
    let mut params = fr1();
    params.body.com = (0.06, -0.04);
    params.tyre.wear = 0.0;
    let (yaw0, vx, vy, wz) = (0.7f32, 1.0f32, 0.5f32, 2.0f32);
    let (cx, cy) = params.body.com;
    let mut robot = Robot::new(params, 0.3, -0.2, yaw0);
    robot.set_velocity(vx, vy, wz);

    // Velocity of the centre of mass: centre velocity + wz x com, rotated to world.
    let (bx, by) = (vx - wz * cy, vy + wz * cx);
    let (s, c) = yaw0.sin_cos();
    let (ux, uy) = (c * bx - s * by, s * bx + c * by);
    let speed = ux.hypot(uy);
    let (dx, dy) = (ux / speed, uy / speed);
    let (px, py) = com_world(&robot);
    assert_close(px, 0.3 + c * cx - s * cy, 1e-5, "initial com x");

    let f = floor(Surface::Concrete);
    // Speed over 250 ms windows: positions are f32, so a single 1 ms step is
    // only known to about 1e-4 of itself.
    let (mut cross, mut slow, mut fast) = (0.0f32, speed, speed);
    let mut window_start = com_world(&robot);
    for i in 1..=1000 {
        robot.step(OFF, &f, 0.0, MAX_STEP);
        let now = com_world(&robot);
        let t = i as f32 * MAX_STEP;
        cross = cross.max(((now.0 - px - ux * t) * dy - (now.1 - py - uy * t) * dx).abs());
        if i % 250 == 0 {
            let v = (now.0 - window_start.0).hypot(now.1 - window_start.1) / (250.0 * MAX_STEP);
            slow = slow.min(v);
            fast = fast.max(v);
            window_start = now;
        }
    }
    assert_eq!(robot.yaw_rate, wz);
    println!("free flight: cross-track {cross} m, speed {slow}..{fast} of {speed}");
    assert!(cross < 2e-4, "centre of mass strays {cross} m from its line");
    // The mean of the old and new velocity is shorter than either by
    // (wz dt)^2 / 8 = 5e-7. The rest is rounding of the f32 position: 250 steps
    // of half an ulp (6e-8) over 0.31 m is at most 5e-5.
    assert!(
        slow > speed * (1.0 - 5e-5) && fast < speed * (1.0 + 5e-5),
        "speed {slow}..{fast}, expected {speed}"
    );
}

/// `velocity()` returns what `set_velocity` was given, and the stored body
/// motion has the right energy: centre velocity + wz x com is the velocity of
/// the centre of mass.
#[test]
fn set_velocity_round_trips_with_offset_com() {
    let mut params = fr1();
    params.body.com = (0.06, -0.04);
    let (vx, vy, wz) = (1.0f32, 0.5f32, 2.0f32);
    let mut robot = Robot::new(params.clone(), 0.0, 0.0, 0.0);
    robot.set_velocity(vx, vy, wz);
    let v = robot.velocity();
    assert!((v.0 - vx).abs() < 1e-6 && (v.1 - vy).abs() < 1e-6, "got {v:?}");
    let (bx, by) = (vx + wz * 0.04, vy + wz * 0.06);
    // Wheels and motor rotors roll with the ground: speed = (v - wz y_wheel) / r.
    let mut spin = 0.0;
    for y in [0.25f32, -0.25, 0.25, -0.25] {
        let w = (vx - wz * y) / 0.10;
        spin += (0.5 * 1.5 * 0.01) * w * w + (1.42e-5 + 1.5e-6) * 42.875f32.powi(2) * w * w;
    }
    let expected = 0.5
        * (params.body.mass * (bx * bx + by * by) + params.body.yaw_inertia * wz * wz)
        + 0.5 * spin;
    assert_close(robot.kinetic_energy(), expected, 1e-5, "kinetic energy");
}

/// Sliding left, the rear tyres grip harder than the front, so they brake more:
/// a force toward -y behind the centre of mass turns the robot counter-clockwise.
#[test]
fn braking_harder_at_the_rear_yaws_counter_clockwise() {
    // Front axle (x > 0) slippery, rear axle (x < 0) grippy.
    let mut f = floor(Surface::Concrete);
    f.fill_rect(10.0, 0.0, 10.0, 20.0, Surface::Polished);
    let params = ideal(fr1());
    let c = |x| f.contact(x, 0.0, 0.0);
    let (mu_front, mu_rear) = (c(1.0).mu_dry * 0.85, c(-1.0).mu_dry * 0.85);
    assert!(mu_front < mu_rear);
    for dir in [1.0f32, -1.0] {
        let mut robot = Robot::new(params.clone(), 0.0, 0.0, 0.0);
        robot.set_velocity(0.0, dir * 1.0, 0.0);
        robot.step(OFF, &f, 0.0, MAX_STEP);
        // Torque about the centre of mass from F = -dir mu N per axle, with the
        // static split of the weight (centre of mass 6.5 mm forward).
        let b = &params.body;
        let half = b.mass * GRAVITY / 2.0;
        let (n_front, n_rear) = (half * (1.0 + b.com.0 / 0.2), half * (1.0 - b.com.0 / 0.2));
        let torque =
            dir * ((0.2 - b.com.0) * mu_front * n_front - (0.2 + b.com.0) * mu_rear * n_rear);
        // Friction -dir*mu*N at x gives torque x * F_y = -dir x mu N.
        let expected = -torque / b.yaw_inertia * MAX_STEP;
        assert!(dir * robot.yaw_rate > 0.0, "yaw rate {} sliding {dir}", robot.yaw_rate);
        assert_close(robot.yaw_rate, expected, 0.02, "yaw rate after one step");
    }
}

// ----------------------------------------------------------------- sensors

#[test]
fn encoder_counts_85750_per_wheel_turn() {
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    assert_eq!(counts_per_wheel_turn(&robot), 500.0 * 4.0 * 343.0 / 8.0);
    assert_eq!(counts_per_wheel_turn(&robot), 85750.0);
    robot.motor_angle = [std::f64::consts::TAU, std::f64::consts::PI, 0.0, -std::f64::consts::TAU];
    let counts = encoder_counts(&robot);
    assert!((counts[0] - 85750).abs() <= 1, "{counts:?}");
    assert!((counts[1] - 42875).abs() <= 1, "{counts:?}");
    assert_eq!(counts[2], 0);
    assert!((counts[3] + 85750).abs() <= 1, "{counts:?}");

    // Driving a metre turns the 0.1 m wheel 1/(2 pi 0.1) times.
    let f = floor(Surface::Concrete);
    let r = drive(fr1(), Command { linear: 0.5, angular: 0.0 }, &f, 4.0);
    let expected = r.x / (std::f32::consts::TAU * 0.10) * 85750.0;
    for c in encoder_counts(&r) {
        assert_close(c as f32, expected, 0.01, "counts after driving");
    }
}

#[test]
fn imu_noise_and_offsets_match_the_datasheet() {
    let mut rng = Rng::new(7);
    let rate = 50.0;
    let imu = Imu::new(rate, &mut rng);
    let robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    let sigma_gyro = 0.014f32.to_radians() * (rate / 2.0).sqrt();
    let sigma_accel = 190e-6 * 9.81 * (rate / 2.0).sqrt();
    assert_close(imu.gyro_sigma, sigma_gyro, 1e-5, "gyro sigma");
    assert_close(imu.accel_sigma, sigma_accel, 1e-5, "accel sigma");
    assert!(imu.gyro_bias.abs() <= 1.0f32.to_radians());
    assert!(imu.accel_bias.0.abs() <= 0.02 * 9.81 && imu.accel_bias.1.abs() <= 0.02 * 9.81);

    let n = 200_000;
    let samples: Vec<_> = (0..n).map(|_| imu.read(&robot, &mut rng)).collect();
    let stats = |f: fn(&gripmap_sim::sensors::ImuReading) -> f32| {
        let mean = samples.iter().map(|s| f(s) as f64).sum::<f64>() / n as f64;
        let var = samples.iter().map(|s| (f(s) as f64 - mean).powi(2)).sum::<f64>() / n as f64;
        (mean as f32, var.sqrt() as f32)
    };
    let (mean, std) = stats(|s| s.gyro_z);
    println!("gyro: mean {mean} (bias {}), std {std} (spec {sigma_gyro}) rad/s", imu.gyro_bias);
    assert!((mean - imu.gyro_bias).abs() < 5.0 * sigma_gyro / (n as f32).sqrt());
    assert_close(std, sigma_gyro, 0.01, "gyro noise");
    let (mean, std) = stats(|s| s.accel_x);
    assert!((mean - imu.accel_bias.0).abs() < 5.0 * sigma_accel / (n as f32).sqrt());
    assert_close(std, sigma_accel, 0.01, "accel noise");
}

#[test]
fn gaussian_is_standard_normal() {
    let mut rng = Rng::new(3);
    let n = 200_000;
    let xs: Vec<f64> = (0..n).map(|_| rng.gaussian() as f64).collect();
    let mean = xs.iter().sum::<f64>() / n as f64;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    assert!(mean.abs() < 0.01 && (var - 1.0).abs() < 0.02, "mean {mean} variance {var}");
}

// ------------------------------------------------- twisting of the contact patch

/// A robot whose wheels sit within 0.1 mm of the centre of mass, so that only
/// the twisting of the four contact patches acts on its yaw.
fn pivot_robot(yaw_inertia: f32) -> Robot {
    let mut p = ideal(fr1());
    p.half_wheelbase = 1e-4;
    p.half_track = 1e-4;
    p.body.com = (0.0, 0.0);
    p.body.yaw_inertia = yaw_inertia;
    Robot::new(p, 0.0, 0.0, 0.0)
}

/// One backward Euler step of the twisting patches of the four wheels, worked
/// out from the table: `(wz, z) -> (wz', z')`, `z` being the twist bristle.
fn twist_step(wz0: f32, z0: f32, inertia: f32, rp: f32, mu: f32, load: f32) -> (f32, f32) {
    let (sigma0, sigma1, dt) = (450.0f32, 4.0f32, MAX_STEP);
    let a = sigma0 + sigma1 / dt;
    let mut wz = wz0;
    let mut d = 1.0;
    for _ in 0..30 {
        let s = rp * wz;
        d = 1.0 + dt * sigma0 * s.abs() / mu;
        let c = load * a * dt / d;
        let f0 = load * (a / d - sigma1 / dt) * z0;
        wz = (inertia / dt * wz0 + 4.0 * rp * f0) / (inertia / dt + 4.0 * c * rp * rp);
    }
    (wz, (z0 - dt * rp * wz) / d)
}

/// Spinning on the spot only the patches' twisting resists: the implicit
/// damping term and the restoring force of the wound-up bristles, step by step.
#[test]
fn patch_twist_damps_and_springs_back() {
    let inertia = 0.01;
    let f = floor(Surface::Concrete);
    let mut robot = pivot_robot(inertia);
    let rp = (0.028 + 0.05) / 6.0;
    let mu = grip(&f, &robot.params);
    let load = 38.5 * GRAVITY / 4.0;
    robot.set_velocity(0.0, 0.0, 0.1);
    let (mut wz, mut z) = (0.1f32, 0.0f32);
    for i in 0..40 {
        robot.step(OFF, &f, 0.0, MAX_STEP);
        (wz, z) = twist_step(wz, z, inertia, rp, mu, load);
        // The yaw rate rings through zero, so compare against the initial 0.1.
        assert!(
            (robot.yaw_rate - wz).abs() < 5e-4,
            "yaw rate after step {i}: {} vs {wz}",
            robot.yaw_rate
        );
    }
    println!("patch twist: yaw rate {} (hand {wz}) after 40 ms from 0.1", robot.yaw_rate);
    // Stop dead with the bristles wound up: they push back.
    robot.set_velocity(0.0, 0.0, 0.0);
    robot.step(OFF, &f, 0.0, MAX_STEP);
    let (back, _) = twist_step(0.0, z, inertia, rp, mu, load);
    println!("spring-back: yaw rate {} (hand {back})", robot.yaw_rate);
    assert!(back < 0.0 && robot.yaw_rate < 0.0, "must spring back, got {}", robot.yaw_rate);
    assert_close(robot.yaw_rate, back, 0.02, "spring-back yaw rate");
}

/// Sliding fast in yaw, the four patches pull with mu N each at radius Rp:
/// yaw deceleration = 4 mu N Rp / I = mu m g Rp / I.
#[test]
fn patch_twist_torque_decelerates_a_fast_spin() {
    let inertia = 0.05;
    let f = floor(Surface::Concrete);
    let mut robot = pivot_robot(inertia);
    let mu = grip(&f, &robot.params);
    robot.set_velocity(0.0, 0.0, 20.0);
    run(&mut robot, OFF, &f, 0.02);
    let before = robot.yaw_rate;
    run(&mut robot, OFF, &f, 0.05);
    let measured = (before - robot.yaw_rate) / 0.05;
    let expected = mu * 38.5 * GRAVITY * (0.078 / 6.0) / inertia;
    println!("patch twist: spin decelerates at {measured} rad/s^2, hand {expected}");
    assert_close(measured, expected, 0.02, "yaw deceleration");
}

// ------------------------------------------------------ the accelerometer

/// The acceleration of the robot centre, against a finite difference of its
/// world-frame velocity rotated into the body frame, with the centre of mass
/// well off the centre and the robot yawing hard.
#[test]
fn acceleration_matches_finite_difference_of_velocity() {
    let f = floor(Surface::Concrete);
    let p = fr1().with_payload(40.0, 0.20, 0.15);
    let (cx, cy) = p.body.com;
    assert!(cx > 0.08 && cy > 0.05);
    let mut robot = Robot::new(p, 0.0, 0.0, 0.4);
    robot.set_velocity(0.6, 0.2, 3.0);
    let world = |r: &Robot| {
        let (s, c) = r.yaw.sin_cos();
        let (vx, vy) = r.velocity();
        (c * vx - s * vy, s * vx + c * vy)
    };
    let (mut worst, mut biggest) = (0.0f32, [0.0f32; 4]);
    for i in 0..400 {
        let currents = [-8.0, 12.0, -8.0, 12.0];
        let (v0, yaw0, wz0) = (world(&robot), robot.yaw, robot.yaw_rate);
        robot.step(currents, &f, 0.0, MAX_STEP);
        let v1 = world(&robot);
        let (ax, ay) = ((v1.0 - v0.0) / MAX_STEP, (v1.1 - v0.1) / MAX_STEP);
        // Into the body frame at the middle of the step.
        let (s, c) = (0.5 * (yaw0 + robot.yaw)).sin_cos();
        let expected = (c * ax + s * ay, -s * ax + c * ay);
        if i > 100 {
            let got = robot.acceleration();
            worst = worst.max((got.0 - expected.0).abs()).max((got.1 - expected.1).abs());
            let alpha = (robot.yaw_rate - wz0) / MAX_STEP;
            let w2 = robot.yaw_rate * robot.yaw_rate;
            biggest[0] = biggest[0].max((w2 * cx).abs());
            biggest[1] = biggest[1].max((w2 * cy).abs());
            biggest[2] = biggest[2].max((alpha * cx).abs());
            biggest[3] = biggest[3].max((alpha * cy).abs());
        }
    }
    println!(
        "acceleration: worst error {worst} m/s^2; terms w2 cx, w2 cy, alpha cx, alpha cy up to {biggest:?}"
    );
    assert!(biggest.iter().all(|&t| t > 0.2), "each term must matter: {biggest:?}");
    assert!(worst < 0.05, "accelerometer differs from the velocity by {worst} m/s^2");
}

// ------------------------------------------------- shaft damping, heat, power

/// Step the current of a free-spinning motor: the gear shaft is a two-inertia
/// spring-damper, whose twist overshoots its new level by exp(-pi z / sqrt(1-z^2)),
/// z = c / (2 sqrt(k Jred)).
#[test]
fn shaft_twist_overshoots_as_a_damped_two_inertia_system() {
    let f = floor(Surface::Concrete);
    let mut p = fr1();
    p.tyre.wear = 0.0;
    let (jm, jw) = ((1.42e-5 + 1.5e-6) * 42.875f32 * 42.875, 0.5 * 1.5 * 0.1 * 0.1);
    let (k, c) = (3000.0f32, 2.5f32);
    let zeta = c / (2.0 * (k * jm * jw / (jm + jw)).sqrt());
    let expected = (-std::f32::consts::PI * zeta / (1.0 - zeta * zeta).sqrt()).exp();

    let mut robot = Robot::new(p, 0.0, 0.0, 0.0);
    // Backward Euler damps the 110 Hz shaft mode by about omega dt / 2 in zeta:
    // 12% at 0.1 ms, 1% at 10 us.
    let dt = MAX_STEP / 100.0;
    for _ in 0..20_000 {
        robot.step([2.0; 4], &f, 0.0, dt);
    }
    let before = (0..2000).map(|_| {
        robot.step([2.0; 4], &f, 0.0, dt);
        robot.motors[0].twist
    });
    let before = before.sum::<f32>() / 2000.0;
    let (mut peak, mut tail) = (0.0f32, 0.0f32);
    for i in 0..7000 {
        robot.step([6.0; 4], &f, 0.0, dt);
        peak = peak.max(robot.motors[0].twist);
        if i >= 5000 {
            tail += robot.motors[0].twist / 2000.0;
        }
    }
    let measured = (peak - tail) / (tail - before);
    println!("shaft: damping ratio {zeta}, overshoot {measured} (hand {expected})");
    assert_close(measured, expected, 0.05, "overshoot of the shaft twist");
}

/// Housing warm-up rate with a hot winding: the housing's heat capacity is what
/// the 809 s motor time constant leaves after the winding's, 809/4.7 - 41.5/1.9.
#[test]
fn housing_warms_at_the_rate_its_heat_capacity_gives() {
    let motor = fr1().motor;
    let mut state = MotorState::cold(&motor);
    state.winding_temp = 125.0;
    state.heat(&motor, 0.0, 0.01);
    let c_housing = 809.0 / 4.7 - 41.5 / 1.9;
    let rate = (100.0 / 1.9) / c_housing;
    println!("housing warms {} K/s, hand {rate}", (state.housing_temp - 25.0) / 0.01);
    assert_close(
        ((state.housing_temp - 25.0) / 0.01) as f32,
        rate as f32,
        0.005,
        "housing warm-up rate",
    );
}

/// The electronics draw 40 W whatever the motors do: 300 s of an idle robot
/// takes 40 W / V of charge, with V the terminal voltage at about 99% charge.
#[test]
fn idle_robot_uses_the_electronics_current() {
    let f = floor(Surface::Concrete);
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    run(&mut robot, OFF, &f, 300.0);
    let used = (1.0 - robot.battery.soc) * 20.0 * 3600.0;
    // Open-circuit voltage halfway down the 0.3 V per 5% slope of the table.
    let ocv = 27.4 - 0.3 * (1.0 - robot.battery.soc) as f32 / 0.05 / 2.0;
    let current = (ocv - (ocv * ocv - 4.0 * 0.035 * 40.0).sqrt()) / (2.0 * 0.035);
    println!("idle: {used} C in 300 s, hand {}", current * 300.0);
    assert_close(used as f32, current * 300.0, 0.005, "charge used");
    assert!(robot.motors.iter().all(|m| m.current == 0.0));
}

/// Braking from speed turns the motors into generators. Their power flows
/// into the pack, so the battery current reverses when it exceeds the
/// electronics' 40 W, and obeys the power balance V I = sum(V_k I_k) + 40.
#[test]
fn braking_pushes_current_back_into_the_battery() {
    let f = floor(Surface::Concrete);
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    robot.set_velocity(1.5, 0.0, 0.0);
    robot.step([-15.0; 4], &f, 0.0, MAX_STEP);
    let power: f32 = robot.motors.iter().map(|m| m.voltage * m.current).sum();
    assert!(power < -500.0, "motors must be generating, {power} W");
    let total = power + 40.0;
    let ocv = robot.params.battery.ocv(robot.battery.soc);
    let current = (ocv - (ocv * ocv - 4.0 * 0.035 * total).sqrt()) / 0.07;
    println!(
        "regeneration: motors {power} W, battery {} A (hand {current})",
        robot.battery.current
    );
    assert!(robot.battery.current < -20.0);
    assert_close(robot.battery.current, current, 0.005, "battery current");
    assert_close(robot.battery.voltage * robot.battery.current, total, 0.005, "power balance");
}

/// A wheel driven faster than the battery allows is not held back by the
/// driver: the current is (V_max - Kt n w) / R, even far beyond the limit.
#[test]
fn forced_regeneration_current_is_set_by_the_voltage() {
    use gripmap_sim::motor::Drivetrain;
    let p = fr1();
    let train = Drivetrain { motor: &p.motor, gear: &p.gear };
    let (r, v_max, speed) = (0.299f32, 25.9f32, 30.0f32);
    let k = 0.0302 * 42.875;
    let expected = (v_max - k * speed) / r;
    assert!(expected < -40.0);
    for demand in [5.0f32, -5.0, 30.0] {
        let d = train.drive(demand, 15.0, r, v_max, speed);
        assert_close(d.current, expected, 1e-5, "forced current");
        assert_close(d.u0 + d.u1 * speed, k * expected, 1e-4, "torque");
    }
    // The same in the robot: wheels at 3 m/s, driver asked for +5 A.
    let f = floor(Surface::Concrete);
    let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
    robot.set_velocity(3.0, 0.0, 0.0);
    let v_max = 0.95 * robot.battery.voltage;
    robot.step([5.0; 4], &f, 0.0, MAX_STEP);
    let m = &robot.motors[0];
    let expected = (v_max - k * m.speed) / r;
    println!("forced regeneration: {} A, hand {expected}", m.current);
    assert!(m.current < -15.0);
    assert_close(m.current, expected, 0.002, "current in the robot");
}

// ------------------------------------------------------------- standing still

/// After a turn and a zero command the drives release: no current is held
/// against the wound-up tyres and gears, and the robot stays where it is.
#[test]
fn idle_motors_release_and_the_robot_stays_put() {
    for surface in Surface::ALL {
        for wetness in [false, true] {
            let f = if wetness { wet(surface) } else { floor(surface) };
            let mut robot = Robot::new(fr1(), 0.0, 0.0, 0.0);
            let mut controller = WheelSpeedController::default();
            let turn = Command { linear: 0.6, angular: 1.0 };
            let mut t = 0.0;
            for _ in 0..150 {
                control_step(&mut robot, &mut controller, turn, &f, t);
                t += CONTROL_STEP;
            }
            let mut start = (0.0, 0.0, 0.0);
            let (mut moved, mut turned, mut current) = (0.0f32, 0.0f32, 0.0f32);
            for i in 0..500 {
                control_step(&mut robot, &mut controller, Command::default(), &f, t);
                t += CONTROL_STEP;
                if i == 49 {
                    start = (robot.x, robot.y, robot.yaw);
                }
                if i >= 50 {
                    moved = moved.max((robot.x - start.0).hypot(robot.y - start.1));
                    turned = turned.max((robot.yaw - start.2).abs());
                }
                if i >= 250 {
                    current = current
                        .max(robot.motors.iter().map(|m| m.current.abs()).fold(0.0, f32::max));
                }
            }
            println!(
                "{wetness} {surface:?}: after 1 s moved {moved} m, turned {} deg, current {current} A",
                turned.to_degrees()
            );
            assert!(current < 0.05, "{surface:?} wet {wetness}: motors hold {current} A");
            assert!(moved < 0.005, "{surface:?} wet {wetness}: creeps {moved} m");
            assert!(
                turned.to_degrees() < 0.5,
                "{surface:?} wet {wetness}: turns {} deg",
                turned.to_degrees()
            );
        }
    }
}
