//! Planar dynamics of the four-wheel skid-steer robot FR-1 (docs/ROBOT.md).
//!
//! Every wheel has a motor behind a gearbox with backlash, and a tyre whose
//! bristles deflect. All of them are written as `force = c (speed difference) +
//! f0` over one backward Euler step, which makes the system linear in the
//! unknown velocities. Motor speed and wheel speed are eliminated wheel by
//! wheel, leaving a symmetric positive-definite 3x3 system for the body. The
//! coefficients depend on the solution (slip speed, whether the gear teeth
//! touch, how far the friction limit is exceeded), so the solve repeats until
//! they stop changing.

use crate::battery::{BatteryParams, BatteryState};
use crate::body::{Body, Payload};
use crate::floor::{Contact, Floor};
use crate::motor::{DriverParams, Drivetrain, GearParams, MotorParams, MotorState, MotorTrim};
use crate::tyre::{Linear, Patch, TyreParams, TyreType};

pub const GRAVITY: f32 = 9.81;

/// Wheel order used by every `[_; 4]` in this crate.
pub const FRONT_LEFT: usize = 0;
pub const FRONT_RIGHT: usize = 1;
pub const REAR_LEFT: usize = 2;
pub const REAR_RIGHT: usize = 3;

/// Speed below which friction that opposes a spin is smoothed, rad/s.
const SPIN_SCALE: f32 = 0.05;

/// Physical parameters. SI units.
#[derive(Clone, Debug, PartialEq)]
pub struct RobotParams {
    pub body: Body,
    pub payload: Payload,
    /// Distance from the robot centre to the front and rear axles.
    pub half_wheelbase: f32,
    /// Distance from the robot centre to the left and right wheels.
    pub half_track: f32,
    pub wheel_radius: f32,
    /// The radius the wheel-speed controller believes the wheels have. A robot
    /// whose real `wheel_radius` differs drives a little faster or slower than
    /// commanded.
    pub nominal_wheel_radius: f32,
    pub tyre: TyreParams,
    pub motor: MotorParams,
    /// Per-wheel deviation of the motor constants from `motor`.
    pub motor_trim: [MotorTrim; 4],
    pub gear: GearParams,
    pub driver: DriverParams,
    pub battery: BatteryParams,
}

impl RobotParams {
    /// FR-1 without payload, on PU 75A tyres.
    pub fn fr1() -> Self {
        let tyre = TyreParams::new(TyreType::Polyurethane75A);
        let payload = Payload::default();
        Self {
            body: Body::fr1(tyre.mass, payload),
            payload,
            half_wheelbase: 0.20,
            half_track: 0.25,
            wheel_radius: 0.10,
            nominal_wheel_radius: 0.10,
            tyre,
            motor: MotorParams::re40(),
            motor_trim: [MotorTrim::NONE; 4],
            gear: GearParams::gp42c(),
            driver: DriverParams::escon(),
            battery: BatteryParams::lf_20_24(),
        }
    }

    /// With a payload of `mass` kg centred `x` forward and `y` left of the robot
    /// centre. Mass, centre of mass and inertia are recomputed.
    pub fn with_payload(mut self, mass: f32, x: f32, y: f32) -> Self {
        self.payload = Payload { mass, x, y };
        self.body = Body::fr1(self.tyre.mass, self.payload);
        self
    }

    /// With another tyre type (new and unworn).
    pub fn with_tyre(mut self, kind: TyreType) -> Self {
        self.tyre = TyreParams::new(kind);
        self.body = Body::fr1(self.tyre.mass, self.payload);
        self
    }

    /// Spin inertia of one wheel (a solid disc).
    pub fn wheel_inertia(&self) -> f32 {
        0.5 * self.tyre.mass * self.wheel_radius * self.wheel_radius
    }

    /// Motor rotor plus gearbox input, seen at the output shaft.
    pub fn motor_inertia(&self) -> f32 {
        (self.motor.rotor_inertia + self.gear.inertia) * self.gear.ratio * self.gear.ratio
    }

    /// The motor of one wheel: `motor` with that wheel's trim applied.
    pub fn wheel_motor(&self, wheel: usize) -> MotorParams {
        self.motor.trimmed(self.motor_trim[wheel])
    }

    /// Wheel position relative to the centre of mass.
    fn wheel_offset(&self, wheel: usize) -> (f32, f32) {
        let (x, y) = self.wheel_position(wheel);
        (x - self.body.com.0, y - self.body.com.1)
    }

    /// Wheel position relative to the robot centre.
    pub fn wheel_position(&self, wheel: usize) -> (f32, f32) {
        let x = if wheel < 2 { self.half_wheelbase } else { -self.half_wheelbase };
        let y = if wheel.is_multiple_of(2) { self.half_track } else { -self.half_track };
        (x, y)
    }
}

/// What happened at one wheel's tyre during the last step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelTelemetry {
    /// Slip velocity in the body frame (along, across), m/s.
    pub slip: (f32, f32),
    /// Tyre force on the robot in the body frame, N.
    pub force: (f32, f32),
    /// Weight carried, N.
    pub load: f32,
    /// Sliding friction coefficient of this tyre on this floor at this load.
    pub mu: f32,
    /// Sliding friction limit `mu N`, N.
    pub sliding_limit: f32,
    /// The limit the force was held to, `mu N` plus the Stribeck peak, N.
    pub peak_limit: f32,
}

impl WheelTelemetry {
    pub fn slip_speed(&self) -> f32 {
        self.slip.0.hypot(self.slip.1)
    }
}

/// A force from outside on the robot (a bumper contact), in the body frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Wrench {
    /// Force on the centre of mass, N (forward, left).
    pub force: (f32, f32),
    /// Moment about the centre of mass, N m, counter-clockwise.
    pub moment: f32,
    /// Height above the floor at which the force acts, m. It sets the weight
    /// transfer: the lever arm is the centre-of-mass height minus this.
    pub height: f32,
}

impl Wrench {
    pub const NONE: Wrench = Wrench { force: (0.0, 0.0), moment: 0.0, height: 0.0 };

    /// A force `force` (body frame) applied at `point` (body frame, relative to
    /// the robot centre) at `height`, for a robot whose centre of mass is `com`.
    pub fn at_point(force: (f32, f32), point: (f32, f32), com: (f32, f32), height: f32) -> Self {
        let (rx, ry) = (point.0 - com.0, point.1 - com.1);
        Self { force, moment: rx * force.1 - ry * force.0, height }
    }

    fn is_zero(&self) -> bool {
        self.force == (0.0, 0.0) && self.moment == 0.0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Robot {
    pub params: RobotParams,
    /// World position of the robot centre.
    pub x: f32,
    pub y: f32,
    pub yaw: f32,
    /// Velocity of the centre of mass in the body frame (forward, left).
    vx: f32,
    vy: f32,
    pub yaw_rate: f32,
    /// Wheel spin, rad/s; positive drives forward.
    pub wheel_speed: [f32; 4],
    pub wheels: [WheelTelemetry; 4],
    pub motors: [MotorState; 4],
    pub battery: BatteryState,
    /// Motor angle at the output shaft, rad. The encoder counts this.
    pub motor_angle: [f64; 4],
    /// Bristle deflection of each tyre (along, across, twist), m.
    bristle: [[f32; 3]; 4],
    /// Inertial acceleration of the centre of mass in the body frame, used for
    /// weight transfer, and the yaw acceleration.
    accel: (f32, f32),
    yaw_accel: f32,
    /// `accel` as weight transfer sees it: an outside force acts at a different
    /// height from the tyre forces.
    lean_accel: (f32, f32),
    /// Passes the last step's solver needed, and whether its coefficients
    /// settled before the cap [`MAX_ITERATIONS`].
    pub iterations: usize,
    pub settled: bool,
}

/// Per-wheel result of one pass of the solver.
#[derive(Clone, Copy, Default)]
struct WheelPass {
    tyre: Linear,
    /// Gear contact: +1 or -1 when a tooth presses, 0 inside the backlash.
    contact: i8,
    /// Gear torque `t0 + k (wm - w)`.
    t0: f32,
    k: f32,
    /// Motor speed from the wheel speed: `wm = (rhs_m + k w - t0) / (mm + k)`.
    rhs_m: f32,
    mm: f32,
    /// Wheel speed from the body: `w = (rhs_w + c r v_long) / mass_w`.
    rhs_w: f32,
    mass_w: f32,
    /// The slip the tyre was linearised at.
    slip: [f32; 3],
}

impl Robot {
    pub fn new(params: RobotParams, x: f32, y: f32, yaw: f32) -> Self {
        let motors = [MotorState::cold(&params.motor); 4];
        let battery = BatteryState::new(&params.battery, 1.0);
        Self {
            params,
            x,
            y,
            yaw,
            vx: 0.0,
            vy: 0.0,
            yaw_rate: 0.0,
            wheel_speed: [0.0; 4],
            wheels: [WheelTelemetry::default(); 4],
            motors,
            battery,
            motor_angle: [0.0; 4],
            bristle: [[0.0; 3]; 4],
            accel: (0.0, 0.0),
            yaw_accel: 0.0,
            lean_accel: (0.0, 0.0),
            iterations: 0,
            settled: true,
        }
    }

    /// Velocity of the robot centre in the body frame (forward, left).
    pub fn velocity(&self) -> (f32, f32) {
        let (cx, cy) = self.params.body.com;
        (self.vx + self.yaw_rate * cy, self.vy - self.yaw_rate * cx)
    }

    /// Velocity of the centre of mass in the body frame (forward, left).
    pub fn com_velocity(&self) -> (f32, f32) {
        (self.vx, self.vy)
    }

    /// World position of the centre of mass.
    pub fn com_world(&self) -> (f32, f32) {
        let (s, c) = self.yaw.sin_cos();
        let (cx, cy) = self.params.body.com;
        (self.x + c * cx - s * cy, self.y + s * cx + c * cy)
    }

    /// Acceleration of the robot centre in the body frame, m/s^2 (what an
    /// accelerometer there measures, since the floor is flat).
    pub fn acceleration(&self) -> (f32, f32) {
        let (cx, cy) = self.params.body.com;
        let w2 = self.yaw_rate * self.yaw_rate;
        (self.accel.0 + self.yaw_accel * cy + w2 * cx, self.accel.1 - self.yaw_accel * cx + w2 * cy)
    }

    /// Give the robot a velocity, with its wheels and motors rolling to match.
    pub fn set_velocity(&mut self, vx: f32, vy: f32, yaw_rate: f32) {
        let (cx, cy) = self.params.body.com;
        self.vx = vx - yaw_rate * cy;
        self.vy = vy + yaw_rate * cx;
        self.yaw_rate = yaw_rate;
        for i in 0..4 {
            let (_, wy) = self.params.wheel_position(i);
            self.wheel_speed[i] = (vx - yaw_rate * wy) / self.params.wheel_radius;
            self.motors[i].speed = self.wheel_speed[i];
            self.motors[i].twist = 0.0;
        }
    }

    /// Wheel position relative to the robot centre.
    pub fn wheel_position(&self, wheel: usize) -> (f32, f32) {
        self.params.wheel_position(wheel)
    }

    /// World position of a wheel's contact point.
    pub fn wheel_world(&self, wheel: usize) -> (f32, f32) {
        let (wx, wy) = self.params.wheel_position(wheel);
        let (s, c) = self.yaw.sin_cos();
        (self.x + c * wx - s * wy, self.y + s * wx + c * wy)
    }

    /// Kinetic energy of the body, wheels and motor rotors, J.
    pub fn kinetic_energy(&self) -> f32 {
        let p = &self.params;
        let wheels: f32 = self.wheel_speed.iter().map(|w| w * w).sum();
        let motors: f32 = self.motors.iter().map(|m| m.speed * m.speed).sum();
        0.5 * (p.body.mass * (self.vx * self.vx + self.vy * self.vy)
            + p.body.yaw_inertia * self.yaw_rate * self.yaw_rate
            + p.wheel_inertia() * wheels
            + p.motor_inertia() * motors)
    }

    /// Energy stored in the tyre bristles and the gearbox shafts, J.
    pub fn stored_energy(&self) -> f32 {
        let p = &self.params;
        let slack = p.gear.backlash / 2.0;
        (0..4)
            .map(|i| {
                let z = self.bristle[i];
                let bristles = 0.5
                    * self.wheels[i].load
                    * p.tyre.sigma0
                    * (z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
                let twist = (self.motors[i].twist.abs() - slack).max(0.0);
                bristles + 0.5 * p.gear.stiffness * twist * twist
            })
            .sum()
    }

    /// Weight on each wheel: static split, shifted by the centre of mass and by
    /// the last step's acceleration. Always sums to `mass * g`.
    fn wheel_loads(&self) -> [f32; 4] {
        let p = &self.params;
        // Where the resultant weight meets the floor, as a fraction of the
        // wheelbase and track. Beyond +-1 the robot would be tipping.
        let lean = p.body.com_height / GRAVITY;
        let fx = ((p.body.com.0 - lean * self.lean_accel.0) / p.half_wheelbase).clamp(-1.0, 1.0);
        let fy = ((p.body.com.1 - lean * self.lean_accel.1) / p.half_track).clamp(-1.0, 1.0);
        let quarter = p.body.mass * GRAVITY / 4.0;
        std::array::from_fn(|i| {
            let sx = if i < 2 { 1.0 } else { -1.0 };
            let sy = if i % 2 == 0 { 1.0 } else { -1.0 };
            quarter * (1.0 + sx * fx) * (1.0 + sy * fy)
        })
    }

    /// Advance by `dt` seconds with `currents` demanded from the four motor
    /// drivers, A. Keep `dt` at or below [`crate::MAX_STEP`].
    pub fn step(&mut self, currents: [f32; 4], floor: &Floor, time: f32, dt: f32) {
        self.step_with_wrench(currents, floor, time, dt, Wrench::NONE);
    }

    /// [`Robot::step`] with a force from outside, held for the step. With
    /// [`Wrench::NONE`] the result is bit-identical to `step`.
    pub fn step_with_wrench(
        &mut self,
        currents: [f32; 4],
        floor: &Floor,
        time: f32,
        dt: f32,
        wrench: Wrench,
    ) {
        let contacts = self.floor_contacts(floor, time);
        self.step_with_contacts(currents, contacts, dt, wrench);
    }

    /// What the four wheels stand on at `time`.
    pub fn floor_contacts(&self, floor: &Floor, time: f32) -> [Contact; 4] {
        let (s, c) = self.yaw.sin_cos();
        std::array::from_fn(|i| {
            let (wx, wy) = self.params.wheel_position(i);
            floor.contact(self.x + c * wx - s * wy, self.y + s * wx + c * wy, time)
        })
    }

    /// [`Robot::step_with_wrench`] with the floor already looked up.
    pub fn step_with_contacts(
        &mut self,
        currents: [f32; 4],
        contacts: [Contact; 4],
        dt: f32,
        wrench: Wrench,
    ) {
        self.step_on(currents, contacts, dt, wrench);
    }

    fn step_on(&mut self, demand: [f32; 4], contacts: [Contact; 4], dt: f32, wrench: Wrench) {
        let p = &self.params;
        let r = p.wheel_radius;
        let (mass, inertia) = (p.body.mass, p.body.yaw_inertia);
        let (jw, jm) = (p.wheel_inertia(), p.motor_inertia());
        let rp = p.tyre.patch_radius();
        let wheel_motors: [MotorParams; 4] = std::array::from_fn(|i| p.wheel_motor(i));
        let trains: [Drivetrain; 4] =
            std::array::from_fn(|i| Drivetrain { motor: &wheel_motors[i], gear: &p.gear });
        let gear = &p.gear;
        let slack = gear.backlash / 2.0;
        let loads = self.wheel_loads();
        let offsets: [(f32, f32); 4] = std::array::from_fn(|i| p.wheel_offset(i));
        let grips: [f32; 4] = std::array::from_fn(|i| p.tyre.grip(&contacts[i]));
        let mus: [f32; 4] = std::array::from_fn(|i| p.tyre.sliding_mu(grips[i], loads[i].max(0.0)));
        let resistance: [f32; 4] =
            std::array::from_fn(|i| wheel_motors[i].resistance(self.motors[i].winding_temp as f32));
        let limits: [f32; 4] =
            std::array::from_fn(|i| p.driver.limit(&p.motor, self.motors[i].winding_temp as f32));
        let v_max = p.driver.voltage_fraction * self.battery.voltage;
        let rolling: [f32; 4] =
            std::array::from_fn(|i| (p.tyre.rolling + contacts[i].rolling) * loads[i] * r);
        let motor_drive = |i: usize, wm: f32| {
            if self.battery.cut_off {
                // The BMS is open: no current, but the losses remain.
                return trains[i].drive(0.0, 0.0, resistance[i], 1e6, wm);
            }
            trains[i].drive(demand[i], limits[i], resistance[i], v_max, wm)
        };

        let (vx0, vy0, wz0) = (self.vx, self.vy, self.yaw_rate);
        let (w0, wm0) = (self.wheel_speed, self.motors.map(|m| m.speed));
        // Rotating the body-frame velocity by the yaw rate keeps free flight exact.
        let (sin, cos) = (wz0 * dt).sin_cos();
        let (vx_rot, vy_rot) = (vx0 * cos + vy0 * sin, vy0 * cos - vx0 * sin);

        let mut v = (vx0, vy0, wz0);
        let mut w = w0;
        let mut wm = wm0;
        let mut pass = [WheelPass::default(); 4];
        let mut previous: Option<[i8; 4]> = None;
        // A gear can sit exactly on the edge of its backlash, where the two
        // contact states each give a twist that belongs to the other. After the
        // contact state of a wheel has flipped twice, it is fixed to the state
        // the twist had at the start of the step.
        let mut flips = [0u8; 4];
        let mut last_contact = [0i8; 4];
        let mut settled = false;
        let mut iterations = 0;

        while iterations < MAX_ITERATIONS && !settled {
            iterations += 1;
            let m = mass / dt;
            let mut a = [m, 0.0, 0.0, m, 0.0, inertia / dt]; // xx xy xw yy yw ww
            let mut b = [m * vx_rot, m * vy_rot, inertia / dt * wz0];
            if !wrench.is_zero() {
                b[0] += wrench.force.0;
                b[1] += wrench.force.1;
                b[2] += wrench.moment;
            }

            for i in 0..4 {
                let (lx, ly) = offsets[i];
                let slip = [r * w[i] - (v.0 - v.2 * ly), -(v.1 + v.2 * lx), -rp * v.2];
                let tyre = p.tyre.linearise_with(
                    &Patch {
                        grip: grips[i],
                        load: loads[i],
                        slip,
                        roll_speed: r * w[i].abs(),
                        bristle: self.bristle[i],
                    },
                    mus[i],
                    dt,
                );
                let c = tyre.c;

                // Gearbox: teeth touch when the twist leaves the backlash.
                let twist = self.motors[i].twist + dt * (wm[i] - w[i]);
                let contact_of = |twist: f32| {
                    if twist > slack {
                        1
                    } else if twist < -slack {
                        -1
                    } else {
                        0
                    }
                };
                let contact = if flips[i] >= 2 {
                    contact_of(self.motors[i].twist)
                } else {
                    contact_of(twist)
                };
                if iterations > 1 && contact != last_contact[i] {
                    flips[i] += 1;
                }
                last_contact[i] = contact;
                let (k, t0) = if contact == 0 {
                    (0.0, 0.0)
                } else {
                    let s = contact as f32;
                    (
                        gear.stiffness * dt + gear.damping,
                        gear.stiffness * (self.motors[i].twist - s * slack),
                    )
                };

                // Motor side: its losses are damping, implicit in `wm`.
                let drive = motor_drive(i, wm[i]);
                let damping = drive.friction * saturation(wm[i].abs(), SPIN_SCALE);
                let mm = jm / dt + damping - drive.u1;
                let rhs_m = jm / dt * wm0[i] + drive.u0;
                // With wm eliminated the gear torque is t_eq - k_eq w.
                let t_eq = (t0 * mm + k * rhs_m) / (mm + k);
                let k_eq = k * mm / (mm + k);

                let damping_w = rolling[i] * saturation(w[i].abs(), SPIN_SCALE);
                let mass_w = jw / dt + damping_w + k_eq + c * r * r;
                let rhs_w = jw / dt * w0[i] + t_eq - r * tyre.f0[0];
                pass[i] = WheelPass { tyre, contact, t0, k, rhs_m, mm, rhs_w, mass_w, slip };

                // Longitudinal force on the body with the wheel eliminated.
                let kl = c * (1.0 - c * r * r / mass_w);
                let f0x = c * r * rhs_w / mass_w + tyre.f0[0];
                a[0] += kl;
                a[2] -= kl * ly;
                a[5] += kl * ly * ly;
                b[0] += f0x;
                b[2] -= f0x * ly;
                // Lateral force and twisting moment of the patch.
                a[3] += c;
                a[4] += c * lx;
                a[5] += c * lx * lx + c * rp * rp;
                b[1] += tyre.f0[1];
                b[2] += lx * tyre.f0[1] + rp * tyre.f0[2];
            }

            v = solve_spd3(a, b);
            for i in 0..4 {
                let q = &pass[i];
                let vlong = v.0 - v.2 * offsets[i].1;
                w[i] = (q.rhs_w + q.tyre.c * r * vlong) / q.mass_w;
                wm[i] = (q.rhs_m + q.k * w[i] - q.t0) / (q.mm + q.k);
            }

            // Settled when no gear changed state and no tyre force would change by
            // more than a fraction of its limit if linearised again.
            let now: [i8; 4] = std::array::from_fn(|i| pass[i].contact);
            settled = previous == Some(now)
                && (0..4).all(|i| {
                    let (lx, ly) = offsets[i];
                    let slip = [r * w[i] - (v.0 - v.2 * ly), -(v.1 + v.2 * lx), -rp * v.2];
                    let moved: f32 =
                        (0..3).map(|k| (slip[k] - pass[i].slip[k]).powi(2)).sum::<f32>().sqrt();
                    pass[i].tyre.c * moved <= TOLERANCE * pass[i].tyre.limit.max(1.0)
                });
            previous = Some(now);
        }
        (self.iterations, self.settled) = (iterations, settled);

        // Forces, telemetry and the states that need the final speeds.
        let (mut fx, mut fy, mut torque) = (0.0, 0.0, 0.0);
        let mut motor_power = 0.0;
        for i in 0..4 {
            let (lx, ly) = offsets[i];
            let q = &pass[i];
            let slip = [r * w[i] - (v.0 - v.2 * ly), -(v.1 + v.2 * lx), -rp * v.2];
            let f = q.tyre.force(slip);
            fx += f[0];
            fy += f[1];
            torque += lx * f[1] - ly * f[0] + rp * f[2];
            self.bristle[i] = q.tyre.bristle_after(self.bristle[i], slip, dt);
            self.wheels[i] = WheelTelemetry {
                slip: (slip[0], slip[1]),
                force: (f[0], f[1]),
                load: loads[i],
                mu: q.tyre.mu,
                sliding_limit: q.tyre.mu * loads[i],
                peak_limit: q.tyre.limit,
            };

            let drive = motor_drive(i, wm[i]);
            let state = &mut self.motors[i];
            state.twist += dt * (wm[i] - w[i]);
            state.torque = if q.contact == 0 { 0.0 } else { q.t0 + q.k * (wm[i] - w[i]) };
            state.speed = wm[i];
            state.current = drive.current;
            state.voltage = resistance[i] * drive.current + trains[i].gain() * wm[i];
            state.load = drive.current.abs() / p.motor.continuous_current;
            state.heat(&wheel_motors[i], drive.current, dt);
            motor_power += state.voltage * drive.current;
            self.motor_angle[i] += (wm[i] * dt) as f64;
        }
        self.battery.step(&p.battery, motor_power, dt);
        self.wheel_speed = w;
        if wrench.is_zero() {
            self.accel = (fx / mass, fy / mass);
            self.yaw_accel = torque / inertia;
            self.lean_accel = self.accel;
        } else {
            self.accel = ((fx + wrench.force.0) / mass, (fy + wrench.force.1) / mass);
            self.yaw_accel = (torque + wrench.moment) / inertia;
            let h = p.body.com_height;
            let k = (h - wrench.height) / (mass * h);
            self.lean_accel = (fx / mass + wrench.force.0 * k, fy / mass + wrench.force.1 * k);
        }

        let old = self.velocity();
        (self.vx, self.vy, self.yaw_rate) = v;
        let new = self.velocity();
        // Mean velocity at the midpoint heading is second-order accurate for
        // both rolling and sliding.
        let (s, c) = (self.yaw + 0.5 * self.yaw_rate * dt).sin_cos();
        let (mx, my) = (0.5 * (old.0 + new.0), 0.5 * (old.1 + new.1));
        self.x += (c * mx - s * my) * dt;
        self.y += (s * mx + c * my) * dt;
        self.yaw = wrap_angle(self.yaw + self.yaw_rate * dt);
    }
}

/// The solver stops when relinearising would change every tyre force by less
/// than this fraction of its friction limit.
const TOLERANCE: f32 = 0.002;
pub const MAX_ITERATIONS: usize = 24;

/// `tanh(x / scale) / x`, finite at zero.
fn saturation(x: f32, scale: f32) -> f32 {
    let z = x / scale;
    if z < 1e-3 {
        1.0 / scale
    } else if z >= 10.0 {
        // tanh is exactly 1.0 in f32 from about 9.01 on: skip the call.
        1.0 / x
    } else {
        z.tanh() / x
    }
}

pub fn wrap_angle(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (a + PI).rem_euclid(TAU) - PI
}

/// Solve a symmetric positive-definite 3x3 system by LDL^T.
/// `a` holds `[xx, xy, xw, yy, yw, ww]`.
fn solve_spd3(a: [f32; 6], b: [f32; 3]) -> (f32, f32, f32) {
    let [a00, a01, a02, a11, a12, a22] = a;
    let l10 = a01 / a00;
    let l20 = a02 / a00;
    let d1 = a11 - l10 * a01;
    let l21 = (a12 - l20 * a01) / d1;
    let d2 = a22 - l20 * a02 - l21 * l21 * d1;
    let y1 = b[1] - l10 * b[0];
    let y2 = b[2] - l20 * b[0] - l21 * y1;
    let x2 = y2 / d2;
    let x1 = y1 / d1 - l21 * x2;
    let x0 = b[0] / a00 - l10 * x1 - l20 * x2;
    (x0, x1, x2)
}
