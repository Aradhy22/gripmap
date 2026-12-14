//! Wheel-speed control: turns a velocity command into a current demand for each
//! motor driver.
//!
//! This is only enough to drive the robot around. The tuned PID + gyro baseline
//! that RL has to beat comes in phase 3.

use crate::robot::{Robot, RobotParams};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Command {
    /// Forward speed, m/s.
    pub linear: f32,
    /// Turn rate, rad/s; positive is left.
    pub angular: f32,
}

/// PI on each wheel's motor-side encoder speed. The encoder does not see
/// backlash, twist or tyre slip, so the controller cannot tell whether the
/// tyres are slipping.
#[derive(Clone, Debug, Default)]
pub struct WheelSpeedController {
    integral: [f32; 4],
}

impl WheelSpeedController {
    /// Amps per rad/s of wheel speed error.
    pub const KP: f32 = 4.3;
    pub const KI: f32 = 8.0 * Self::KP;
    /// A wheel with a zero target and a motor slower than this is at rest.
    const REST_SPEED: f32 = 0.05;
    /// Time constant with which the integral is released at rest, s. Real drives
    /// do not keep pushing against wound-up tyres and gears.
    const RELEASE_TIME: f32 = 0.5;

    /// Wheel speeds `[left, right]` that would give `command` without slip.
    pub fn targets(params: &RobotParams, command: Command) -> [f32; 2] {
        let turn = command.angular * params.half_track;
        [
            (command.linear - turn) / params.nominal_wheel_radius,
            (command.linear + turn) / params.nominal_wheel_radius,
        ]
    }

    /// Current demand per wheel, A. Call every physics step.
    pub fn update(&mut self, robot: &Robot, command: Command, dt: f32) -> [f32; 4] {
        let targets = Self::targets(&robot.params, command);
        let limit = robot.params.driver.current_limit;
        std::array::from_fn(|i| {
            let error = targets[i % 2] - robot.motors[i].speed;
            if targets[i % 2] == 0.0 && robot.motors[i].speed.abs() < Self::REST_SPEED {
                self.integral[i] *= (-dt / Self::RELEASE_TIME).exp();
                return (Self::KP * error + self.integral[i]).clamp(-limit, limit);
            }
            let integral = self.integral[i] + Self::KI * error * dt;
            let raw = Self::KP * error + integral;
            let demand = raw.clamp(-limit, limit);
            // Anti-windup: hold the integral while the driver is saturated.
            if raw == demand {
                self.integral[i] = integral;
            }
            demand
        })
    }
}
