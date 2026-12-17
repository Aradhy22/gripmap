//! When does floor grip matter? Drives the same commands on floors of different
//! grip and reports how far each robot ends up from the one on dry concrete,
//! the mean motor current (the signal a robot could use to sense the floor) and
//! the hottest winding.
//!
//! `cargo run --release -p gripmap-sim --example friction_sweep`

use gripmap_sim::*;

const SECONDS: f32 = 4.0;

struct Outcome {
    robot: Robot,
    /// Mean of |current| over all motors and steps, A.
    current: f32,
    /// Hottest winding at any time, C.
    peak_temp: f32,
}

fn run(params: &RobotParams, command: Command, floor: &Floor) -> Outcome {
    let mut robot = Robot::new(params.clone(), 0.0, 0.0, 0.0);
    let mut controller = WheelSpeedController::default();
    let steps = (SECONDS / CONTROL_STEP) as usize;
    let (mut current, mut peak_temp) = (0.0, 0.0f32);
    for i in 0..steps {
        let time = i as f32 * CONTROL_STEP;
        // Turn left, then right, as when weaving between obstacles.
        let sign = if time < SECONDS / 2.0 { 1.0 } else { -1.0 };
        let command = Command { angular: sign * command.angular, ..command };
        for k in 0..SUBSTEPS {
            let demand = controller.update(&robot, command, MAX_STEP);
            robot.step(demand, floor, time + k as f32 * MAX_STEP, MAX_STEP);
            current += robot.motors.iter().map(|m| m.current.abs()).sum::<f32>() / 4.0;
            peak_temp = robot.motors.iter().fold(peak_temp, |p, m| p.max(m.winding_temp as f32));
        }
    }
    Outcome { robot, current: current / (steps * SUBSTEPS) as f32, peak_temp }
}

fn main() {
    println!(
        "{:<9}{:>7}{:>16}{:>6}{:>14}{:>14}{:>12}",
        "payload", "speed", "floor", "mu", "off path (m)", "motor A", "peak C"
    );
    for payload in [0.0, 40.0] {
        let params = RobotParams::fr1().with_payload(payload, 0.0, 0.0);
        for linear in [0.3, 0.6, 1.0, 1.5] {
            let command = Command { linear, angular: 1.0 };
            let reference = run(&params, command, &Floor::uniform(40.0, 40.0, Surface::Concrete));
            for (surface, wet) in [
                (Surface::Concrete, false),
                (Surface::Tile, false),
                (Surface::Polished, false),
                (Surface::Tile, true),
                (Surface::Polished, true),
            ] {
                let mut floor = Floor::uniform(40.0, 40.0, surface);
                if wet {
                    floor.drying_time = 1e9;
                    floor.spill(0.0, 0.0, 1000.0, 0.0);
                }
                let out = run(&params, command, &floor);
                let (r, c) = (&out.robot, &reference.robot);
                let gap = (r.x - c.x).hypot(r.y - c.y);
                let label = format!("{}{surface:?}", if wet { "wet " } else { "" });
                let mu = params.tyre.grip(&floor.contact(0.0, 0.0, 0.0));
                println!(
                    "{:<9}{linear:>7.1}{label:>16}{mu:>6.2}{gap:>14.2}{:>14.2}{:>12.1}",
                    format!("{payload} kg"),
                    out.current,
                    out.peak_temp
                );
            }
            println!();
        }
    }
}
