//! What the robot can measure: wheel encoders and an IMU.

use crate::rng::Rng;
use crate::robot::Robot;

/// Bosch BMI088.
const GYRO_NOISE_DENSITY: f32 = 0.014; // deg/s/sqrt(Hz)
const GYRO_OFFSET: f32 = 1.0; // deg/s
const ACCEL_NOISE_DENSITY: f32 = 190e-6; // g/sqrt(Hz)
const ACCEL_OFFSET: f32 = 20e-3; // g

const G: f32 = 9.81;

/// Quadrature counts of each motor encoder, as the controller would read them.
pub fn encoder_counts(robot: &Robot) -> [i64; 4] {
    let per_rad = counts_per_wheel_turn(robot) / std::f64::consts::TAU;
    robot.motor_angle.map(|a| (a * per_rad).floor() as i64)
}

/// Counts per turn of the wheel: lines x 4 x gear ratio.
pub fn counts_per_wheel_turn(robot: &Robot) -> f64 {
    robot.params.motor.encoder_lines as f64 * 4.0 * robot.params.gear.ratio as f64
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImuReading {
    /// Yaw rate, rad/s.
    pub gyro_z: f32,
    /// Acceleration along and across the robot, m/s^2.
    pub accel_x: f32,
    pub accel_y: f32,
}

/// An IMU at the robot centre. Each unit has its own constant offsets.
#[derive(Clone, Debug, PartialEq)]
pub struct Imu {
    pub gyro_bias: f32,
    pub accel_bias: (f32, f32),
    pub gyro_sigma: f32,
    pub accel_sigma: f32,
}

impl Imu {
    /// An IMU sampled at `rate` Hz. White noise of density `d` sampled at
    /// `rate` has sigma = d sqrt(rate / 2).
    pub fn new(rate: f32, rng: &mut Rng) -> Self {
        let bandwidth = (rate / 2.0).sqrt();
        let gyro_limit = GYRO_OFFSET.to_radians();
        let accel_limit = ACCEL_OFFSET * G;
        Self {
            gyro_bias: rng.range(-gyro_limit, gyro_limit),
            accel_bias: (
                rng.range(-accel_limit, accel_limit),
                rng.range(-accel_limit, accel_limit),
            ),
            gyro_sigma: GYRO_NOISE_DENSITY.to_radians() * bandwidth,
            accel_sigma: ACCEL_NOISE_DENSITY * G * bandwidth,
        }
    }

    pub fn read(&self, robot: &Robot, rng: &mut Rng) -> ImuReading {
        let (ax, ay) = robot.acceleration();
        ImuReading {
            gyro_z: robot.yaw_rate + self.gyro_bias + self.gyro_sigma * rng.gaussian(),
            accel_x: ax + self.accel_bias.0 + self.accel_sigma * rng.gaussian(),
            accel_y: ay + self.accel_bias.1 + self.accel_sigma * rng.gaussian(),
        }
    }
}
