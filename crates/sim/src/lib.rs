//! Skid-steer robots on floors whose grip varies from place to place.
//!
//! The robot is FR-1, specified in docs/ROBOT.md.
//! Conventions: SI units, x forward, y left, yaw counter-clockwise.

pub mod battery;
pub mod body;
pub mod contact;
pub mod drive;
pub mod floor;
pub mod hall;
pub mod motor;
pub mod rng;
pub mod robot;
pub mod sensors;
pub mod traffic;
pub mod tyre;
pub mod variety;
pub mod world;

pub use drive::{Command, WheelSpeedController};
pub use floor::{Contact, Floor, Surface};
pub use hall::{Hall, Rect};
pub use robot::{Robot, RobotParams};
pub use traffic::{Blocker, FleetStats, Planner, Traffic, plan};
pub use tyre::{TyreParams, TyreType};
pub use variety::Split;
pub use world::{World, WorldConfig, Worlds};

/// Largest physics step, seconds. `tests/physics.rs` checks that halving or
/// dividing it by ten changes the trajectory very little.
pub const MAX_STEP: f32 = 0.001;

/// Control period, seconds (50 Hz).
pub const CONTROL_STEP: f32 = 0.02;

/// Physics steps per control step.
pub const SUBSTEPS: usize = (CONTROL_STEP / MAX_STEP + 0.5) as usize;

/// Drive for one control period. The command is held for the whole period, while
/// the wheel-speed loop runs at the physics rate, as it would on a motor driver.
pub fn control_step(
    robot: &mut Robot,
    controller: &mut WheelSpeedController,
    command: Command,
    floor: &Floor,
    time: f32,
) {
    for i in 0..SUBSTEPS {
        let currents = controller.update(robot, command, MAX_STEP);
        robot.step(currents, floor, time + i as f32 * MAX_STEP, MAX_STEP);
    }
}
