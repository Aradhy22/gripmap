//! Everything simulated: the floor, both drivers, the demo script, trails, keys and options.

use std::collections::VecDeque;
use std::path::PathBuf;

use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
};
use fleet_sim::{
    CONTROL_STEP, Command, Floor, Robot, RobotParams, TyreType, WheelSpeedController, control_step,
};

use crate::layout::{self, HALL, Layout, START};
use crate::look::{CameraMode, Quality};

pub const DEMO_SECONDS: f32 = 8.5;
/// Slip speed above which a wheel leaves a skid mark, m/s.
pub const SKID: f32 = 0.15;
pub const TRAIL_LENGTH: usize = 1500;

/// Demo and keyboard speeds: m/s and rad/s.
pub const TOP_SPEED: (f32, f32) = (1.5, 1.5);
pub const PAYLOADS: [f32; 3] = [0.0, 20.0, 40.0];

pub fn tyre_name(kind: TyreType) -> &'static str {
    match kind {
        TyreType::SoftRubber => "soft rubber",
        TyreType::Polyurethane75A => "PU 75A",
        TyreType::Polyurethane92A => "PU 92A",
        TyreType::Pneumatic => "pneumatic",
    }
}

pub struct Options {
    pub demo: bool,
    pub camera: CameraMode,
    pub quality: Quality,
    pub payload: f32,
    pub tyre: TyreType,
    /// Print the average frame rate when a screenshot run ends.
    pub fps: bool,
    /// Start with the full key list open.
    pub keys: bool,
    /// Window size in logical pixels.
    pub size: (u32, u32),
    /// True when --size was given (the window is then fixed at that size).
    pub sized: bool,
    /// Save a screenshot after this many simulated seconds, then quit.
    pub shot: Option<(PathBuf, f32)>,
}

const USAGE: &str = "usage: fleet-viewer [--demo] [--chase] [--camera chase|orbit|plan|cinematic] \
[--quality low|medium|high] [--payload KG] [--keys] [--size WIDTH HEIGHT] [--tyre soft|pu75|pu92|pneumatic] [--fps] \
[--screenshot FILE.png SECONDS]";

pub fn parse_args() -> Result<Options, String> {
    let mut options = Options {
        demo: false,
        camera: CameraMode::Orbit,
        quality: Quality::High,
        payload: 0.0,
        tyre: TyreType::Polyurethane75A,
        fps: false,
        keys: false,
        size: (1280, 760),
        sized: false,
        shot: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--demo" => options.demo = true,
            "--chase" => options.camera = CameraMode::Chase,
            "--fps" => options.fps = true,
            "--keys" => options.keys = true,
            "--size" => {
                let usage = "--size needs WIDTH HEIGHT in pixels";
                let mut next = || args.next().and_then(|s| s.parse::<u32>().ok()).ok_or(usage);
                options.size = (next()?, next()?);
                options.sized = true;
            }
            "--camera" => {
                options.camera = args
                    .next()
                    .and_then(|s| CameraMode::parse(&s))
                    .ok_or("--camera needs one of: chase, orbit, plan, cinematic")?;
            }
            "--quality" => {
                options.quality = args
                    .next()
                    .and_then(|s| Quality::parse(&s))
                    .ok_or("--quality needs one of: low, medium, high")?;
            }
            "--screenshot" => {
                let usage = "usage: --screenshot FILE.png SECONDS";
                let path = args.next().ok_or(usage)?;
                let seconds = args.next().and_then(|s| s.parse().ok()).ok_or(usage)?;
                options.shot = Some((path.into(), seconds));
            }
            "--payload" => {
                let kg = args.next().and_then(|s| s.parse::<f32>().ok());
                options.payload = kg
                    .filter(|kg| (0.0..=40.0).contains(kg))
                    .ok_or("--payload needs a number of kg from 0 to 40")?;
            }
            "--tyre" => {
                options.tyre = match args.next().as_deref() {
                    Some("soft") => TyreType::SoftRubber,
                    Some("pu75") => TyreType::Polyurethane75A,
                    Some("pu92") => TyreType::Polyurethane92A,
                    Some("pneumatic") => TyreType::Pneumatic,
                    _ => return Err("--tyre needs one of: soft, pu75, pu92, pneumatic".into()),
                };
            }
            other => return Err(format!("unknown option {other}\n{USAGE}")),
        }
    }
    Ok(options)
}

/// True once every asset is loaded and the scene has been drawn for a while.
/// Simulated time does not start before.
#[derive(Resource, Default)]
pub struct Ready(pub bool);

/// Handles that must be loaded before the scene counts as ready.
#[derive(Resource, Default)]
pub struct Loading(pub Vec<UntypedHandle>);

pub fn is_ready(ready: Res<Ready>) -> bool {
    ready.0
}

/// One robot, its controller and the pose it had one step ago (for smooth drawing).
pub struct Driver {
    pub robot: Robot,
    pub controller: WheelSpeedController,
    pub previous: (f32, f32, f32),
    pub wheel_angle: [f32; 4],
}

impl Driver {
    pub fn new(params: RobotParams, pose: (f32, f32, f32)) -> Self {
        Self {
            robot: Robot::new(params, pose.0, pose.1, pose.2),
            controller: WheelSpeedController::default(),
            previous: pose,
            wheel_angle: [0.0; 4],
        }
    }

    pub fn step(&mut self, command: Command, floor: &Floor, time: f32) {
        self.previous = (self.robot.x, self.robot.y, self.robot.yaw);
        control_step(&mut self.robot, &mut self.controller, command, floor, time);
        for (angle, speed) in self.wheel_angle.iter_mut().zip(self.robot.wheel_speed) {
            *angle = (*angle + speed * CONTROL_STEP) % std::f32::consts::TAU;
        }
    }

    /// Pose between the last two physics steps.
    pub fn transform(&self, alpha: f32) -> Transform {
        let (x0, y0, yaw0) = self.previous;
        let turn = fleet_sim::robot::wrap_angle(self.robot.yaw - yaw0);
        Transform::from_translation(on_floor(
            x0 + (self.robot.x - x0) * alpha,
            y0 + (self.robot.y - y0) * alpha,
            0.0,
        ))
        .with_rotation(Quat::from_rotation_y(yaw0 + turn * alpha))
    }
}

pub fn on_floor(x: f32, y: f32, height: f32) -> Vec3 {
    Vec3::new(x, height, -y)
}

/// Why the robot was last put back at the start.
#[derive(Clone, Debug)]
pub struct ResetReason {
    pub text: String,
    /// Simulated time of the reset.
    pub time: f32,
}

/// Everything simulated.
#[derive(Resource)]
pub struct Sim {
    pub floor: Floor,
    pub dry: Floor,
    pub driver: Driver,
    pub ghost: Driver,
    pub tyre: TyreType,
    pub payload: f32,
    pub command: Command,
    pub demo: bool,
    pub time: f32,
    pub lap_start: f32,
    /// Set when the floor grid changed; the floor material repaints and clears this.
    pub floor_changed: bool,
    pub seed: u64,
    pub path: VecDeque<Vec3>,
    pub ghost_path: VecDeque<Vec3>,
    /// Short segments of rubber left by sliding wheels.
    pub skids: VecDeque<(Vec3, Vec3)>,
    /// Counts every skid segment ever made, so the floor can stamp the new ones.
    pub skid_serial: u64,
    /// Counts resets and floor changes; rubber marks are cleared when it changes.
    pub epoch: u32,
    pub reset: Option<ResetReason>,
    pub resets: u32,
    pub show_trails: bool,
}

impl Sim {
    pub fn new(demo: bool, payload: f32, tyre: TyreType, layout: &Layout) -> Self {
        let params = Self::params(tyre, payload);
        Self {
            floor: layout::showcase_floor(layout, 0.0),
            dry: Floor::uniform(HALL.0, HALL.1, fleet_sim::Surface::Concrete),
            driver: Driver::new(params.clone(), START),
            ghost: Driver::new(params, START),
            tyre,
            payload,
            command: Command::default(),
            demo,
            time: 0.0,
            lap_start: 0.0,
            floor_changed: true,
            seed: 0,
            path: VecDeque::new(),
            ghost_path: VecDeque::new(),
            skids: VecDeque::new(),
            skid_serial: 0,
            epoch: 0,
            reset: None,
            resets: 0,
            show_trails: false,
        }
    }

    /// FR-1 with this tyre and a payload centred on the deck.
    pub fn params(tyre: TyreType, payload: f32) -> RobotParams {
        RobotParams::fr1().with_tyre(tyre).with_payload(payload, 0.0, 0.0)
    }

    pub fn reset_robots(&mut self) {
        let params = Self::params(self.tyre, self.payload);
        self.driver = Driver::new(params.clone(), START);
        self.ghost = Driver::new(params, START);
        self.lap_start = self.time;
        self.path.clear();
        self.ghost_path.clear();
        self.skids.clear();
        self.epoch += 1;
    }

    pub fn ghost_gap(&self) -> f32 {
        let (a, b) = (&self.driver.robot, &self.ghost.robot);
        (a.x - b.x).hypot(a.y - b.y)
    }
}

/// The command the demo gives at this time into the lap.
pub fn demo_command(t: f32) -> Command {
    let (linear, angular) = TOP_SPEED;
    // Straight up to the puddle, turn left on it, carry on, then stop.
    match t {
        t if t < 4.2 => Command { linear, angular: 0.0 },
        t if t < 5.2 => Command { linear, angular },
        t if t < 6.8 => Command { linear, angular: 0.0 },
        _ => Command::default(),
    }
}

pub fn simulate(mut world: ResMut<Sim>, layout: Res<Layout>) {
    let world = &mut *world;
    if world.demo {
        let t = world.time - world.lap_start;
        if t > DEMO_SECONDS {
            world.floor = layout::showcase_floor(&layout, world.time);
            world.floor_changed = true;
            world.reset_robots();
        }
        world.command = demo_command(world.time - world.lap_start);
    }

    world.driver.step(world.command, &world.floor, world.time);
    world.ghost.step(world.command, &world.dry, world.time);
    world.time += CONTROL_STEP;

    let robot = &world.driver.robot;
    for i in 0..4 {
        if robot.wheels[i].slip_speed() > SKID {
            let (x, y) = robot.wheel_world(i);
            let (s, c) = robot.yaw.sin_cos();
            let (vx, vy) = robot.velocity();
            // Wheel velocity over the floor during this step.
            let (wx, wy) = robot.params.wheel_position(i);
            let (bx, by) = (vx - robot.yaw_rate * wy, vy + robot.yaw_rate * wx);
            let (dx, dy) = ((c * bx - s * by) * CONTROL_STEP, (s * bx + c * by) * CONTROL_STEP);
            push(&mut world.skids, (on_floor(x - dx, y - dy, 0.006), on_floor(x, y, 0.006)));
            world.skid_serial += 1;
        }
    }
    push(&mut world.path, on_floor(robot.x, robot.y, 0.010));
    push(&mut world.ghost_path, on_floor(world.ghost.robot.x, world.ghost.robot.y, 0.008));

    if let Some(what) = layout.collision(robot.x, robot.y, robot.yaw) {
        let text = format!("Hit {what}: put back at the start");
        world.reset = Some(ResetReason { text, time: world.time });
        world.resets += 1;
        world.reset_robots();
    }
}

fn push<T>(trail: &mut VecDeque<T>, item: T) {
    if trail.len() == TRAIL_LENGTH {
        trail.pop_front();
    }
    trail.push_back(item);
}

pub fn keyboard(
    keys: Res<ButtonInput<KeyCode>>,
    mut world: ResMut<Sim>,
    mut exit: MessageWriter<AppExit>,
) {
    let world = &mut *world;
    let axis = |plus: [KeyCode; 2], minus: [KeyCode; 2]| {
        keys.any_pressed(plus) as i8 as f32 - keys.any_pressed(minus) as i8 as f32
    };
    let drive = axis([KeyCode::KeyW, KeyCode::ArrowUp], [KeyCode::KeyS, KeyCode::ArrowDown]);
    let turn = axis([KeyCode::KeyA, KeyCode::ArrowLeft], [KeyCode::KeyD, KeyCode::ArrowRight]);

    if keys.just_pressed(KeyCode::KeyM) {
        world.demo = !world.demo;
        world.reset_robots();
    } else if drive != 0.0 || turn != 0.0 {
        world.demo = false;
    }
    if !world.demo {
        let (linear, angular) = TOP_SPEED;
        world.command = Command { linear: drive * linear, angular: turn * angular };
    }
    if keys.just_pressed(KeyCode::Space) {
        let robot = &world.driver.robot;
        let (s, c) = robot.yaw.sin_cos();
        world.floor.spill(robot.x + 1.5 * c, robot.y + 1.5 * s, 0.9, world.time);
        world.floor_changed = true;
    }
    if keys.just_pressed(KeyCode::KeyG) {
        world.ghost.robot = world.driver.robot.clone();
        world.ghost.controller = world.driver.controller.clone();
        world.ghost.previous = world.driver.previous;
        world.ghost_path.clear();
    }
    if keys.just_pressed(KeyCode::Tab) {
        let all = TyreType::ALL;
        let at = all.iter().position(|&k| k == world.tyre).unwrap_or(0);
        world.tyre = all[(at + 1) % all.len()];
        world.reset_robots();
    }
    if keys.just_pressed(KeyCode::KeyP) {
        world.payload = PAYLOADS.into_iter().find(|&kg| kg > world.payload).unwrap_or(PAYLOADS[0]);
        world.reset_robots();
    }
    if keys.just_pressed(KeyCode::KeyN) {
        world.seed += 1;
        world.demo = false;
        world.floor = layout::random_floor(world.seed);
        // Puddles are laid at time zero; restart the clock so they are fresh.
        world.time = 0.0;
        world.floor_changed = true;
        world.reset_robots();
    }
    if keys.just_pressed(KeyCode::KeyR) {
        world.reset_robots();
    }
    if keys.just_pressed(KeyCode::KeyT) {
        world.show_trails = !world.show_trails;
    }
    if keys.just_pressed(KeyCode::Escape) {
        exit.write(AppExit::Success);
    }
}

pub fn draw_trails(world: Res<Sim>, mut gizmos: Gizmos) {
    if !world.show_trails {
        return;
    }
    gizmos.linestrip(world.ghost_path.iter().copied(), Color::WHITE);
    gizmos.linestrip(world.path.iter().copied(), Color::srgb(1.0, 0.55, 0.1));
}

#[derive(Resource)]
pub struct Shot {
    pub target: Option<(PathBuf, f32)>,
    pub fps: bool,
    /// Frames and real seconds counted since simulated time started.
    pub frames: u32,
    pub seconds: f32,
}

/// Takes the screenshot once simulated time reaches the requested second, prints the
/// average frame rate if asked, and quits.
pub fn take_shot(
    mut commands: Commands,
    world: Res<Sim>,
    mut shot: ResMut<Shot>,
    diagnostics: Res<DiagnosticsStore>,
    real: Res<Time<Real>>,
) {
    if world.time > 0.0 {
        shot.frames += 1;
        shot.seconds += real.delta_secs();
    }
    if shot.target.as_ref().is_some_and(|(_, at)| world.time >= *at)
        && let Some((path, _)) = shot.target.take()
    {
        if shot.fps && shot.frames > 0 {
            let ms = 1000.0 * shot.seconds / shot.frames as f32;
            let recent = diagnostics
                .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
                .and_then(|d| d.average())
                .unwrap_or(0.0);
            println!(
                "average frame time {ms:.2} ms ({:.1} fps) over {} frames; last 120 frames {recent:.2} ms",
                1000.0 / ms,
                shot.frames
            );
        }
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path)).observe(
            |_: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
                exit.write(AppExit::Success);
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The demo drives the aisle, turns on the wet patch and stops without touching anything.
    #[test]
    fn demo_route_is_clear() {
        let layout = Layout::hall();
        let mut sim = Sim::new(true, 0.0, TyreType::Polyurethane75A, &layout);
        let mut furthest = (0.0f32, 0.0f32);
        let mut worst_slip = 0.0f32;
        while sim.time < DEMO_SECONDS {
            sim.command = demo_command(sim.time);
            sim.driver.step(sim.command, &sim.floor, sim.time);
            sim.time += CONTROL_STEP;
            let r = &sim.driver.robot;
            assert_eq!(
                layout.collision(r.x, r.y, r.yaw),
                None,
                "hit at t={} ({}, {})",
                sim.time,
                r.x,
                r.y
            );
            furthest = (furthest.0.max(r.x.abs()), furthest.1.max(r.y.abs()));
            worst_slip =
                worst_slip.max(r.wheels.iter().map(|w| w.slip_speed()).fold(0.0, f32::max));
        }
        let r = &sim.driver.robot;
        let speed = r.velocity().0.hypot(r.velocity().1);
        assert!(speed < 0.02, "the robot has not stopped: {speed} m/s");
        assert!(r.yaw_rate.abs() < 0.02, "still turning: {} rad/s", r.yaw_rate);
        assert!(worst_slip > 2.0 * SKID, "no real slide on the wet patch: slip {worst_slip} m/s");
        let margin = 1.0;
        assert!(
            furthest.0 < HALL.0 / 2.0 - margin,
            "came within {margin} m of the x walls: {}",
            furthest.0
        );
        assert!(
            furthest.1 < HALL.1 / 2.0 - margin,
            "came within {margin} m of the y walls: {}",
            furthest.1
        );
    }
}
