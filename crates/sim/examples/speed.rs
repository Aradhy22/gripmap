//! How fast is the simulator on one core?
//!
//! `cargo run --release -p gripmap-sim --example speed`

use gripmap_sim::*;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let floor = Floor::random(12.0, 8.0, 1);
    let command = Command { linear: 1.0, angular: 0.8 };

    // Raw physics steps, with the wheel-speed loop in between as in real use.
    let mut robot = Robot::new(RobotParams::fr1(), 0.0, 0.0, 0.0);
    let mut controller = WheelSpeedController::default();
    let steps = 400_000;
    let start = Instant::now();
    for i in 0..steps {
        let currents = controller.update(&robot, command, MAX_STEP);
        robot.step(currents, &floor, i as f32 * MAX_STEP, MAX_STEP);
        if robot.x.abs() > 5.0 || robot.y.abs() > 3.0 {
            robot = Robot::new(RobotParams::fr1(), 0.0, 0.0, 0.0);
        }
    }
    let ns = start.elapsed().as_secs_f64() * 1e9 / steps as f64;
    black_box(&robot);
    println!("robot physics step (with speed loop): {ns:.0} ns");

    let mut robot = Robot::new(RobotParams::fr1(), 0.0, 0.0, 0.0);
    let mut controller = WheelSpeedController::default();
    let control_steps = 20_000;
    let start = Instant::now();
    for i in 0..control_steps {
        control_step(&mut robot, &mut controller, command, &floor, i as f32 * CONTROL_STEP);
        if robot.x.abs() > 5.0 || robot.y.abs() > 3.0 {
            robot = Robot::new(RobotParams::fr1(), 0.0, 0.0, 0.0);
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    black_box(&robot);
    println!(
        "robot control steps (50 Hz, {SUBSTEPS} physics steps each): {:.0} per second ({:.0}x real time)",
        control_steps as f64 / seconds,
        control_steps as f64 * CONTROL_STEP as f64 / seconds
    );
}
