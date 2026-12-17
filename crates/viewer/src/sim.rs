//! Everything simulated: one `gripmap_sim::World` (one robot with a ghost, or a fleet driven by
//! `Traffic`), the selection, trails, contact and slip events, keys and options.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::Instant;

use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
};
use gripmap_sim::{
    CONTROL_STEP, Command, Floor, Hall, Robot, RobotParams, Split, Surface, Traffic, TyreType,
    WheelSpeedController, World, control_step,
    rng::Rng,
    sensors::Imu,
    variety::{self, RobotSpec},
    world::Other,
};

use crate::layout::{self, Layout, START};
use crate::look::{CameraMode, Quality};
use crate::robot_model::Status;

pub const DEMO_SECONDS: f32 = 8.5;
/// Slip speed above which a wheel leaves a skid mark, m/s.
pub const SKID: f32 = 0.15;
pub const TRAIL_LENGTH: usize = 1500;
/// Rubber segments kept for stamping; the floor stamps the new ones every frame.
const SKID_SEGMENTS: usize = 4000;

/// Demo and keyboard speeds: m/s and rad/s.
pub const TOP_SPEED: (f32, f32) = (1.5, 1.5);
pub const PAYLOADS: [f32; 3] = [0.0, 20.0, 40.0];

/// Robots in `--fleet` mode: default and largest number.
pub const FLEET_DEFAULT: usize = 12;
pub const FLEET_MAX: usize = 20;
/// Seconds after the last key press before traffic gets the selected robot back.
pub const MANUAL_HOLD: f32 = 3.0;
/// How long slip and contact events count for the fleet card.
pub const EVENT_WINDOW: f32 = 60.0;
/// How long a slip mark stays on the map, and a contact flash.
pub const SLIP_MARK_SECONDS: f32 = 20.0;
pub const FLASH_SECONDS: f32 = 3.0;
/// Alert for a collision stays this long, s.
pub const HIT_ALERT_SECONDS: f32 = 3.0;
/// Charge below which the fleet card counts a battery as low.
pub const LOW_CHARGE: f64 = 0.15;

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
    /// `None` takes the usual view of the mode (orbit, or the overview with a fleet).
    pub camera: Option<CameraMode>,
    pub quality: Quality,
    pub payload: f32,
    pub tyre: TyreType,
    /// Number of robots with `--fleet`.
    pub fleet: Option<usize>,
    pub seed: u64,
    /// Robot selected at the start, from 1 (`--select`, fleet only).
    pub select: usize,
    /// Print the average frame rate when a screenshot run ends.
    pub fps: bool,
    /// Start with the full key list open.
    pub keys: bool,
    /// Window size in logical pixels.
    pub size: (u32, u32),
    /// True when --size was given (the window is then fixed at that size).
    pub sized: bool,
    /// `--stage D|E|E-own`: two robots on the film's stage with this driver (shot 12 live).
    pub stage: Option<String>,
    /// Save a screenshot after this many simulated seconds, then quit.
    pub shot: Option<(PathBuf, f32)>,
}

const USAGE: &str = "usage: gripmap-viewer [--demo] [--fleet [N]] [--seed S] [--select NO] [--chase] \
[--camera chase|orbit|plan|cinematic|overview] [--quality low|medium|high] [--payload KG] [--keys] \
[--size WIDTH HEIGHT] [--tyre soft|pu75|pu92|pneumatic] [--stage d|e|e-own] [--fps] [--screenshot FILE.png SECONDS]";

pub fn parse_args() -> Result<Options, String> {
    parse_from(std::env::args().skip(1))
}

pub fn parse_from(args: impl IntoIterator<Item = String>) -> Result<Options, String> {
    let mut options = Options {
        demo: false,
        camera: None,
        quality: Quality::High,
        payload: 0.0,
        tyre: TyreType::Polyurethane75A,
        fleet: None,
        seed: 1,
        select: 1,
        fps: false,
        keys: false,
        size: (1280, 760),
        sized: false,
        stage: None,
        shot: None,
    };
    let (mut tyre_given, mut payload_given) = (false, false);
    let mut args = args.into_iter().peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--demo" => options.demo = true,
            "--stage" => {
                options.stage = Some(
                    args.next()
                        .filter(|s| matches!(s.as_str(), "d" | "e" | "e-own"))
                        .ok_or("--stage needs one of: d, e, e-own")?,
                );
            }
            "--chase" => options.camera = Some(CameraMode::Chase),
            "--fps" => options.fps = true,
            "--keys" => options.keys = true,
            "--fleet" => {
                let usage = format!("--fleet needs a whole number of robots from 1 to {FLEET_MAX}");
                // The number is optional: FLEET_DEFAULT robots without it.
                let n = match args.next_if(|a| !a.starts_with("--")) {
                    Some(text) => text.parse::<usize>().map_err(|_| usage.clone())?,
                    None => FLEET_DEFAULT,
                };
                if !(1..=FLEET_MAX).contains(&n) {
                    return Err(usage);
                }
                options.fleet = Some(n);
            }
            "--select" => {
                options.select = args
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|n| *n >= 1)
                    .ok_or("--select needs a robot number from 1 (with --fleet)")?;
            }
            "--seed" => {
                options.seed = args
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .ok_or("--seed needs a whole number, 0 or more")?;
            }
            "--size" => {
                let usage = "--size needs WIDTH HEIGHT in pixels, each from 320 to 8192";
                let mut next = || {
                    args.next()
                        .and_then(|s| s.parse::<u32>().ok())
                        .filter(|v| (320..=8192).contains(v))
                        .ok_or(usage)
                };
                options.size = (next()?, next()?);
                options.sized = true;
            }
            "--camera" => {
                options.camera = Some(
                    args.next()
                        .and_then(|s| CameraMode::parse(&s))
                        .ok_or("--camera needs one of: chase, orbit, plan, cinematic, overview")?,
                );
            }
            "--quality" => {
                options.quality = args
                    .next()
                    .and_then(|s| Quality::parse(&s))
                    .ok_or("--quality needs one of: low, medium, high")?;
            }
            "--screenshot" => {
                let usage = "usage: --screenshot FILE.png SECONDS (a positive number)";
                let path = args.next().ok_or(usage)?;
                let seconds = args.next().and_then(|s| s.parse::<f32>().ok()).filter(|s| *s >= 0.0);
                options.shot = Some((path.into(), seconds.ok_or(usage)?));
            }
            "--payload" => {
                let kg = args.next().and_then(|s| s.parse::<f32>().ok());
                options.payload = kg
                    .filter(|kg| (0.0..=40.0).contains(kg))
                    .ok_or("--payload needs a number of kg from 0 to 40")?;
                payload_given = true;
            }
            "--tyre" => {
                options.tyre = match args.next().as_deref() {
                    Some("soft") => TyreType::SoftRubber,
                    Some("pu75") => TyreType::Polyurethane75A,
                    Some("pu92") => TyreType::Polyurethane92A,
                    Some("pneumatic") => TyreType::Pneumatic,
                    _ => return Err("--tyre needs one of: soft, pu75, pu92, pneumatic".into()),
                };
                tyre_given = true;
            }
            other => return Err(format!("unknown option {other}\n{USAGE}")),
        }
    }
    if options.stage.is_some() && (options.fleet.is_some() || options.demo) {
        return Err("--stage is its own scene: not with --fleet or --demo".into());
    }
    if options.fleet.is_some() {
        if options.demo {
            return Err("--demo is the single-robot script and cannot be used with --fleet".into());
        }
        if tyre_given || payload_given {
            return Err(
                "--tyre and --payload choose the single robot; with --fleet every robot draws \
                 its own tyre and payload from --seed"
                    .into(),
            );
        }
        if options.select > options.fleet.unwrap_or(0) {
            return Err(format!(
                "--select {} but there are only {} robots",
                options.select,
                options.fleet.unwrap_or(0)
            ));
        }
    } else if options.camera == Some(CameraMode::Overview) {
        return Err("--camera overview needs --fleet".into());
    } else if options.select != 1 {
        return Err("--select needs --fleet".into());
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

/// The ghost: a robot on the dry floor that gets the same commands. It is not in the world,
/// so it never touches the real robot.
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
        advance_wheels(&mut self.wheel_angle, &self.robot);
    }

    /// Pose between the last two physics steps.
    pub fn transform(&self, alpha: f32) -> Transform {
        blend(self.previous, &self.robot, alpha)
    }
}

fn advance_wheels(angle: &mut [f32; 4], robot: &Robot) {
    for (angle, speed) in angle.iter_mut().zip(robot.wheel_speed) {
        *angle = (*angle + speed * CONTROL_STEP) % std::f32::consts::TAU;
    }
}

fn blend(previous: (f32, f32, f32), robot: &Robot, alpha: f32) -> Transform {
    let (x0, y0, yaw0) = previous;
    let turn = gripmap_sim::robot::wrap_angle(robot.yaw - yaw0);
    Transform::from_translation(on_floor(
        x0 + (robot.x - x0) * alpha,
        y0 + (robot.y - y0) * alpha,
        0.0,
    ))
    .with_rotation(Quat::from_rotation_y(yaw0 + turn * alpha))
}

pub fn on_floor(x: f32, y: f32, height: f32) -> Vec3 {
    Vec3::new(x, height, -y)
}

/// What the light strip, the map and the cards call a robot's state.
pub fn robot_status(robot: &Robot, commanded: bool) -> Status {
    if robot.motors.iter().any(|m| m.load > 1.0) {
        Status::Overload
    } else if robot.wheels.iter().any(|w| w.slip_speed() > SKID) {
        Status::Slipping
    } else if commanded || robot.velocity().0.abs() > 0.02 {
        Status::Driving
    } else {
        Status::Idle
    }
}

/// A contact that began: where, how hard, and who was in it.
#[derive(Clone, Debug)]
pub struct HitEvent {
    pub time: f32,
    pub x: f32,
    pub y: f32,
}

/// The latest collision of one robot, for the alert.
#[derive(Clone, Debug)]
pub struct Hit {
    pub time: f32,
    pub peak: f32,
    pub other: Other,
}

/// A robot begins to slip: when and where (map and fleet card).
#[derive(Clone, Copy, Debug)]
pub struct SlipMark {
    pub time: f32,
    pub x: f32,
    pub y: f32,
    /// True for the first mark of a slide (counted as one slip event).
    pub start: bool,
}

#[derive(Clone, Copy, Default)]
struct SlipState {
    active: bool,
    quiet: f32,
    last_mark: f32,
}

/// Everything simulated.
#[derive(Resource)]
pub struct Sim {
    pub world: World,
    pub traffic: Option<Traffic>,
    /// Single mode: same commands on dry floor.
    pub ghost: Option<Driver>,
    pub dry: Floor,
    hall: Hall,
    /// The floor that a rebuilt world starts from.
    base_floor: Floor,
    pub tyre: TyreType,
    pub payload: f32,
    pub seed: u64,
    pub selected: usize,
    /// Command of the selected robot in the last step.
    pub command: Command,
    commands: Vec<Command>,
    pub demo: bool,
    /// Simulated seconds since the start (does not go back when the demo lap restarts).
    pub time: f32,
    /// Traffic is switched off for the selected robot until this time.
    pub manual_until: f32,
    manual_was: bool,
    /// Set when the floor grid changed; the floor material repaints and clears this.
    pub floor_changed: bool,
    spills_seen: usize,
    pub previous: Vec<(f32, f32, f32)>,
    pub wheel_angle: Vec<[f32; 4]>,
    pub path: VecDeque<Vec3>,
    pub ghost_path: VecDeque<Vec3>,
    /// Short segments of rubber left by sliding wheels (all robots).
    pub skids: VecDeque<(Vec3, Vec3)>,
    /// Counts every skid segment ever made, so the floor can stamp the new ones.
    pub skid_serial: u64,
    /// Counts resets and floor changes; rubber marks are cleared when it changes.
    pub epoch: u32,
    pub show_trails: bool,
    pub hits: Vec<Option<Hit>>,
    pub hit_events: VecDeque<HitEvent>,
    prev_contacts: Vec<(usize, Other)>,
    pub slip_marks: VecDeque<SlipMark>,
    slip: Vec<SlipState>,
    /// Cost of one world step in milliseconds: last and largest.
    pub step_ms: f32,
    pub step_ms_max: f32,
    pub step_ms_sum: f64,
    pub steps: u64,
    /// Film mode: the task's stage drives the robot; `world` then only mirrors its state.
    pub film: Option<Box<FilmFeed>>,
}

/// One control step of the stage, kept until the viewer's fixed step asks for it.
pub struct FilmSnap {
    pub robots: Vec<Robot>,
    pub infos: Vec<gripmap_task::SubInfo>,
}

/// Film mode: the stage run and the control steps it has made but the viewer has not yet used
/// (the task steps in blocks of five).
pub struct FilmFeed {
    pub run: crate::film::stage::Run,
    pub queue: VecDeque<FilmSnap>,
    /// What the last control step did.
    pub info: Option<gripmap_task::SubInfo>,
    /// Sensor probability of slick floor at the last task step.
    pub p_slippery: Option<f32>,
    /// What the last control step did to every robot, and every robot's sensor probability.
    pub infos: Vec<gripmap_task::SubInfo>,
    pub p_slips: Vec<Option<f32>>,
}

impl Sim {
    /// The stage of the film, driven by `run`: the world here only receives the robot's state
    /// after every control step.
    pub fn film(layout: &Layout, run: crate::film::stage::Run) -> Self {
        let hall = layout.sim_hall();
        let st = crate::film::stage::stage(layout, run.plan);
        let spec = st.spec.clone();
        let mut specs = vec![spec.clone()];
        let mut poses = vec![st.start];
        for o in &st.others {
            specs.push(o.spec.clone());
            poses.push(o.start);
        }
        let world = World::from_parts(hall.clone(), st.floor.clone(), specs, Some(poses), st.seed);
        let mut sim = Self::assemble(world, None, hall, st.floor, st.seed);
        sim.tyre = spec.params.tyre.kind;
        sim.payload = spec.params.payload.mass;
        sim.film = Some(Box::new(FilmFeed {
            run,
            queue: VecDeque::new(),
            info: None,
            p_slippery: None,
            infos: Vec::new(),
            p_slips: Vec::new(),
        }));
        sim
    }

    /// One robot (with its ghost) on the demo floor.
    pub fn single(demo: bool, payload: f32, tyre: TyreType, layout: &Layout, seed: u64) -> Self {
        let hall = layout.sim_hall();
        let floor = layout::showcase_floor(layout, 0.0);
        let world = Self::single_world(&hall, &floor, tyre, payload, seed);
        let mut sim = Self::assemble(world, None, hall, floor, seed);
        sim.tyre = tyre;
        sim.payload = payload;
        sim.demo = demo;
        sim.ghost = Some(Driver::new(Self::params(tyre, payload), START));
        sim
    }

    /// `n` robots with their own random parameters, driven by traffic.
    pub fn fleet(n: usize, seed: u64, layout: &Layout) -> Result<Self, String> {
        let hall = layout.sim_hall();
        let ws = variety::world_seed(seed, Split::Train, 0);
        let mut floor = layout::showcase_floor(layout, 0.0);
        let spec = variety::floor_spec(ws, Split::Train);
        for (surface, scale) in Surface::ALL.into_iter().zip(spec.grip_scale) {
            floor.set_grip_scale(surface, scale);
        }
        floor.drying_time = spec.drying_time;
        let specs: Vec<RobotSpec> =
            (0..n).map(|i| variety::robot_spec(ws, i, Split::Train)).collect();
        let world = World::try_from_parts(hall.clone(), floor.clone(), specs, None, ws)
            .map_err(|e| e.to_string())?;
        let traffic = Traffic::new(&world, ws);
        let mut sim = Self::assemble(world, Some(traffic), hall, floor, ws);
        sim.tyre = sim.world.robot(0).params.tyre.kind;
        sim.payload = sim.world.robot(0).params.payload.mass;
        Ok(sim)
    }

    fn assemble(
        world: World,
        traffic: Option<Traffic>,
        hall: Hall,
        floor: Floor,
        seed: u64,
    ) -> Self {
        let n = world.robots().len();
        let previous = world.robots().iter().map(|r| (r.x, r.y, r.yaw)).collect();
        let (w, h) = floor.size();
        Self {
            spills_seen: world.spills().len(),
            world,
            traffic,
            ghost: None,
            dry: Floor::uniform(w, h, Surface::Concrete),
            hall,
            base_floor: floor,
            tyre: TyreType::Polyurethane75A,
            payload: 0.0,
            seed,
            selected: 0,
            command: Command::default(),
            commands: vec![Command::default(); n],
            demo: false,
            time: 0.0,
            manual_until: -1.0,
            manual_was: false,
            floor_changed: true,
            previous,
            wheel_angle: vec![[0.0; 4]; n],
            path: VecDeque::new(),
            ghost_path: VecDeque::new(),
            skids: VecDeque::new(),
            skid_serial: 0,
            epoch: 0,
            show_trails: false,
            hits: vec![None; n],
            hit_events: VecDeque::new(),
            prev_contacts: Vec::new(),
            slip_marks: VecDeque::new(),
            slip: vec![SlipState::default(); n],
            step_ms: 0.0,
            step_ms_max: 0.0,
            step_ms_sum: 0.0,
            steps: 0,
            film: None,
        }
    }

    /// FR-1 with this tyre and a payload centred on the deck.
    pub fn params(tyre: TyreType, payload: f32) -> RobotParams {
        RobotParams::fr1().with_tyre(tyre).with_payload(payload, 0.0, 0.0)
    }

    fn single_world(hall: &Hall, floor: &Floor, tyre: TyreType, payload: f32, seed: u64) -> World {
        let spec = RobotSpec {
            params: Self::params(tyre, payload),
            delay_steps: 0,
            charge: 1.0,
            imu: Imu::new(1.0 / CONTROL_STEP, &mut Rng::new(1)),
        };
        World::from_parts(hall.clone(), floor.clone(), vec![spec], Some(vec![START]), seed)
    }

    pub fn is_fleet(&self) -> bool {
        self.traffic.is_some()
    }

    pub fn robot_count(&self) -> usize {
        self.world.robots().len()
    }

    /// The selected robot.
    pub fn robot(&self) -> &Robot {
        self.world.robot(self.selected)
    }

    pub fn floor(&self) -> &Floor {
        self.world.floor()
    }

    /// The time the floor's puddles are dated in: the world's own clock.
    pub fn floor_time(&self) -> f32 {
        // The mirror world of a film does not step: its own clock is the stage's.
        if self.film.is_some() { self.time } else { self.world.time() as f32 }
    }

    pub fn name(&self, i: usize) -> String {
        format!("FR-1 no. {}", i + 1)
    }

    pub fn manual(&self) -> bool {
        self.time < self.manual_until
    }

    pub fn ghost_gap(&self) -> f32 {
        self.ghost.as_ref().map_or(0.0, |g| {
            let a = self.robot();
            (a.x - g.robot.x).hypot(a.y - g.robot.y)
        })
    }

    pub fn status(&self, i: usize) -> Status {
        let manual_command = i == self.selected && self.command != Command::default();
        robot_status(self.world.robot(i), manual_command)
    }

    pub fn transform(&self, i: usize, alpha: f32) -> Transform {
        blend(self.previous[i], self.world.robot(i), alpha)
    }

    /// Distance of the selected robot to its goal, and the route still ahead, m.
    pub fn goal(&self) -> Option<(f32, f32)> {
        let t = self.traffic.as_ref()?;
        let g = t.goal(self.selected);
        Some(g)
    }

    pub fn distance_to_goal(&self) -> Option<f32> {
        let g = self.goal()?;
        let r = self.robot();
        Some((g.0 - r.x).hypot(g.1 - r.y))
    }

    /// Select a robot; traffic gets the one that was selected back.
    pub fn select(&mut self, i: usize) {
        let i = i.min(self.robot_count() - 1);
        if i == self.selected {
            return;
        }
        self.give_back();
        self.selected = i;
        self.path.clear();
        self.command = Command::default();
    }

    pub fn select_next(&mut self, step: isize) {
        let n = self.robot_count() as isize;
        self.select((self.selected as isize + step).rem_euclid(n) as usize);
    }

    /// Traffic drives the selected robot again, to the goal it had.
    fn give_back(&mut self) {
        self.manual_until = -1.0;
        if std::mem::take(&mut self.manual_was)
            && let Some(traffic) = &mut self.traffic
        {
            let goal = traffic.goal(self.selected);
            traffic.set_goal(&self.world, self.selected, goal);
        }
    }

    /// Number of robots that slip now, overload, wait for another robot, or have low charge.
    pub fn counts(&self) -> FleetCounts {
        let mut c = FleetCounts::default();
        for (i, r) in self.world.robots().iter().enumerate() {
            match robot_status(r, false) {
                Status::Slipping => c.sliding += 1,
                Status::Overload => {
                    c.overloaded += 1;
                    if r.wheels.iter().any(|w| w.slip_speed() > SKID) {
                        c.sliding += 1;
                    }
                }
                _ => {}
            }
            if self.traffic.as_ref().is_some_and(|t| t.waiting_for(i).is_some()) {
                c.waiting += 1;
            }
            if r.battery.soc < LOW_CHARGE || r.battery.cut_off {
                c.low_battery += 1;
            }
        }
        c.goals = self.traffic.as_ref().map_or(0, |t| t.goals_reached());
        c.contacts = self.hit_events.len();
        c.slips = self.slip_marks.iter().filter(|m| m.start).count();
        c
    }

    /// Put everything on screen back to a fresh start (after a rebuild or a lap).
    fn reset_visual(&mut self) {
        self.previous = self.world.robots().iter().map(|r| (r.x, r.y, r.yaw)).collect();
        self.wheel_angle.fill([0.0; 4]);
        self.path.clear();
        self.ghost_path.clear();
        self.skids.clear();
        self.hit_events.clear();
        self.slip_marks.clear();
        self.prev_contacts.clear();
        self.slip.fill(SlipState::default());
        self.hits.fill(None);
        self.command = Command::default();
        self.spills_seen = self.world.spills().len();
        self.epoch += 1;
        self.floor_changed = true;
    }

    /// Single mode: a new world with the current tyre and payload, from the base floor.
    pub fn rebuild_single(&mut self) {
        self.world =
            Self::single_world(&self.hall, &self.base_floor, self.tyre, self.payload, self.seed);
        self.ghost = Some(Driver::new(Self::params(self.tyre, self.payload), START));
        self.reset_visual();
    }

    /// The demo lap starts again: same robot, same pose, same puddles.
    fn restart_lap(&mut self) {
        self.world.reset();
        self.ghost = Some(Driver::new(Self::params(self.tyre, self.payload), START));
        self.reset_visual();
    }

    /// One control step.
    pub fn step(&mut self) {
        let started = Instant::now();
        let n = self.robot_count();
        if self.film.is_some() {
            // The stage drives (below).
        } else if let Some(traffic) = &mut self.traffic {
            let manual = self.time < self.manual_until;
            self.commands.clear();
            self.commands.extend_from_slice(traffic.commands(&self.world));
            if manual {
                self.commands[self.selected] = self.command;
            } else {
                self.command = self.commands[self.selected];
                if self.manual_was {
                    self.manual_was = false;
                    let goal = traffic.goal(self.selected);
                    traffic.set_goal(&self.world, self.selected, goal);
                }
            }
            self.manual_was |= manual;
        } else {
            if self.demo {
                if self.world.time() as f32 > DEMO_SECONDS {
                    self.restart_lap();
                }
                self.command = demo_command(self.world.time() as f32);
            }
            self.commands[0] = self.command;
        }
        for (previous, r) in self.previous.iter_mut().zip(self.world.robots()) {
            *previous = (r.x, r.y, r.yaw);
        }
        if self.film.is_some() {
            self.film_control();
        } else {
            self.world.step(&self.commands);
        }
        let world_time = self.world.time() as f32;
        if let Some(ghost) = &mut self.ghost {
            ghost.step(self.command, &self.dry, world_time);
            push(&mut self.ghost_path, on_floor(ghost.robot.x, ghost.robot.y, 0.008));
        }
        self.time += CONTROL_STEP;
        for i in 0..n {
            advance_wheels(&mut self.wheel_angle[i], self.world.robot(i));
            self.skid_marks(i);
            self.track_slip(i);
        }
        if self.world.spills().len() != self.spills_seen {
            self.spills_seen = self.world.spills().len();
            self.floor_changed = true;
        }
        let r = self.robot();
        let at = on_floor(r.x, r.y, 0.010);
        push(&mut self.path, at);
        self.track_contacts();
        let ms = started.elapsed().as_secs_f32() * 1000.0;
        self.step_ms = ms;
        self.step_ms_max = self.step_ms_max.max(ms);
        self.step_ms_sum += ms as f64;
        self.steps += 1;
    }

    /// Film: take the next control step of the stage (the stage runs five at a time) and
    /// copy the robot's state into this world.
    fn film_control(&mut self) {
        let Some(mut feed) = self.film.take() else { return };
        if feed.queue.is_empty() {
            let FilmFeed { run, queue, .. } = &mut *feed;
            run.step(|world, infos| {
                queue.push_back(FilmSnap { robots: world.robots().to_vec(), infos: infos.to_vec() })
            });
            feed.p_slippery = feed.run.p_slippery;
            let n = feed.run.env.len();
            feed.p_slips = (0..n).map(|i| feed.run.driver.p_slippery_at(i)).collect();
        }
        if let Some(snap) = feed.queue.pop_front() {
            feed.info = snap.infos.first().copied();
            feed.infos = snap.infos.clone();
            for (k, r) in snap.robots.into_iter().enumerate() {
                *self.world.robot_mut(k) = r;
            }
        }
        self.film = Some(feed);
    }

    fn skid_marks(&mut self, i: usize) {
        let robot = self.world.robot(i);
        for w in 0..4 {
            if robot.wheels[w].slip_speed() > SKID {
                let (x, y) = robot.wheel_world(w);
                let (s, c) = robot.yaw.sin_cos();
                let (vx, vy) = robot.velocity();
                // Wheel velocity over the floor during this step.
                let (wx, wy) = robot.params.wheel_position(w);
                let (bx, by) = (vx - robot.yaw_rate * wy, vy + robot.yaw_rate * wx);
                let (dx, dy) = ((c * bx - s * by) * CONTROL_STEP, (s * bx + c * by) * CONTROL_STEP);
                if self.skids.len() == SKID_SEGMENTS {
                    self.skids.pop_front();
                }
                self.skids.push_back((on_floor(x - dx, y - dy, 0.006), on_floor(x, y, 0.006)));
                self.skid_serial += 1;
            }
        }
    }

    /// A slide counts once, from the first slipping step until the wheels have gripped for
    /// 1 s. While it lasts a mark is dropped on the map every 0.25 s.
    fn track_slip(&mut self, i: usize) {
        let robot = self.world.robot(i);
        let slipping = robot.wheels.iter().any(|w| w.slip_speed() > SKID);
        let (x, y) = (robot.x, robot.y);
        let state = &mut self.slip[i];
        if slipping {
            state.quiet = 0.0;
            let start = !state.active;
            state.active = true;
            if start || self.time - state.last_mark >= 0.25 {
                state.last_mark = self.time;
                self.slip_marks.push_back(SlipMark { time: self.time, x, y, start });
            }
        } else if state.active {
            state.quiet += CONTROL_STEP;
            if state.quiet > 1.0 {
                state.active = false;
            }
        }
        while self.slip_marks.front().is_some_and(|m| self.time - m.time > EVENT_WINDOW) {
            self.slip_marks.pop_front();
        }
    }

    fn track_contacts(&mut self) {
        let mut now = Vec::new();
        for c in self.world.contacts() {
            now.push((c.robot, c.other));
            let key = (c.robot, c.other);
            let began = !self.prev_contacts.contains(&key);
            let (x, y) = {
                let a = self.world.robot(c.robot);
                match c.other {
                    Other::Robot(j) => {
                        let b = self.world.robot(j);
                        ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)
                    }
                    _ => (a.x, a.y),
                }
            };
            if began {
                self.hit_events.push_back(HitEvent { time: self.time, x, y });
            }
            let mut note = |robot: usize, other: Other| {
                let hit = &mut self.hits[robot];
                match hit {
                    Some(h) if self.time - h.time < 1.5 => {
                        h.peak = h.peak.max(c.peak_force);
                        h.time = self.time;
                        h.other = other;
                    }
                    _ => {
                        *hit = Some(Hit { time: self.time, peak: c.peak_force, other });
                    }
                }
            };
            note(c.robot, c.other);
            if let Other::Robot(j) = c.other {
                note(j, Other::Robot(c.robot));
            }
        }
        self.prev_contacts = now;
        while self.hit_events.front().is_some_and(|e| self.time - e.time > EVENT_WINDOW) {
            self.hit_events.pop_front();
        }
    }
}

/// Counts for the fleet card.
#[derive(Clone, Copy, Default, Debug)]
pub struct FleetCounts {
    pub goals: u64,
    pub sliding: usize,
    pub slips: usize,
    pub overloaded: usize,
    pub waiting: usize,
    pub contacts: usize,
    pub low_battery: usize,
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

pub fn simulate(mut sim: ResMut<Sim>) {
    sim.step();
}

fn push<T>(trail: &mut VecDeque<T>, item: T) {
    if trail.len() == TRAIL_LENGTH {
        trail.pop_front();
    }
    trail.push_back(item);
}

pub fn keyboard(
    keys: Res<ButtonInput<KeyCode>>,
    mut sim: ResMut<Sim>,
    layout: Res<Layout>,
    mut exit: MessageWriter<AppExit>,
) {
    let sim = &mut *sim;
    if sim.film.is_some() {
        // A stage run (--stage): the drivers drive; only choosing the robot, paths and quitting work.
        if keys.just_pressed(KeyCode::BracketRight) {
            sim.select_next(1);
        }
        if keys.just_pressed(KeyCode::BracketLeft) {
            sim.select_next(-1);
        }
        if keys.just_pressed(KeyCode::KeyT) {
            sim.show_trails = !sim.show_trails;
        }
        if keys.just_pressed(KeyCode::Escape) {
            exit.write(AppExit::Success);
        }
        return;
    }
    let fleet = sim.is_fleet();
    let axis = |plus: [KeyCode; 2], minus: [KeyCode; 2]| {
        keys.any_pressed(plus) as i8 as f32 - keys.any_pressed(minus) as i8 as f32
    };
    let drive = axis([KeyCode::KeyW, KeyCode::ArrowUp], [KeyCode::KeyS, KeyCode::ArrowDown]);
    let turn = axis([KeyCode::KeyA, KeyCode::ArrowLeft], [KeyCode::KeyD, KeyCode::ArrowRight]);
    let pressed = drive != 0.0 || turn != 0.0;
    let single_keys = !fleet;

    if keys.just_pressed(KeyCode::BracketRight) {
        sim.select_next(1);
    }
    if keys.just_pressed(KeyCode::BracketLeft) {
        sim.select_next(-1);
    }
    if single_keys && keys.just_pressed(KeyCode::KeyM) {
        sim.demo = !sim.demo;
        sim.rebuild_single();
    } else if pressed {
        if fleet {
            sim.manual_until = sim.time + MANUAL_HOLD;
        } else {
            sim.demo = false;
        }
    }
    let driving = if fleet { sim.manual() } else { !sim.demo };
    if driving {
        let (linear, angular) = TOP_SPEED;
        sim.command = Command { linear: drive * linear, angular: turn * angular };
    }
    if keys.just_pressed(KeyCode::Space) {
        let r = sim.robot();
        let (s, c) = r.yaw.sin_cos();
        let (x, y) = (r.x + 1.5 * c, r.y + 1.5 * s);
        let now = sim.floor_time();
        sim.world.floor_mut().spill(x, y, 0.9, now);
        sim.floor_changed = true;
    }
    if single_keys
        && keys.just_pressed(KeyCode::KeyG)
        && let Some(ghost) = &mut sim.ghost
    {
        let robot = sim.world.robot(0);
        ghost.robot = robot.clone();
        ghost.previous = (robot.x, robot.y, robot.yaw);
        sim.ghost_path.clear();
    }
    if single_keys && keys.just_pressed(KeyCode::Tab) {
        let all = TyreType::ALL;
        let at = all.iter().position(|&k| k == sim.tyre).unwrap_or(0);
        sim.tyre = all[(at + 1) % all.len()];
        sim.rebuild_single();
    }
    if single_keys && keys.just_pressed(KeyCode::KeyP) {
        sim.payload = PAYLOADS.into_iter().find(|&kg| kg > sim.payload).unwrap_or(PAYLOADS[0]);
        sim.rebuild_single();
    }
    if keys.just_pressed(KeyCode::KeyN) {
        let seed = sim.epoch as u64 + sim.seed + 1;
        if fleet {
            // New surfaces and fresh puddles, dated now.
            let now = sim.floor_time();
            let mut rng = Rng::new(seed);
            let hall = sim.world.hall().size;
            let floor = sim.world.floor_mut();
            *floor = layout::random_floor(seed);
            for _ in 0..6 {
                floor.spill(
                    rng.range(-0.4, 0.4) * hall.0,
                    rng.range(-0.4, 0.4) * hall.1,
                    rng.range(0.5, 1.0),
                    now,
                );
            }
            sim.floor_changed = true;
            sim.epoch += 1;
        } else {
            sim.base_floor = layout::random_floor(seed);
            sim.demo = false;
            sim.rebuild_single();
        }
    }
    if keys.just_pressed(KeyCode::KeyR) {
        if fleet {
            let i = sim.selected;
            sim.world.reset_robot(i);
            let r = sim.world.robot(i);
            sim.previous[i] = (r.x, r.y, r.yaw);
            sim.path.clear();
            if let Some(t) = &mut sim.traffic {
                let goal = t.goal(i);
                t.set_goal(&sim.world, i, goal);
            }
        } else {
            sim.rebuild_single();
        }
    }
    if keys.just_pressed(KeyCode::KeyT) {
        sim.show_trails = !sim.show_trails;
    }
    let _ = &layout;
    if keys.just_pressed(KeyCode::Escape) {
        exit.write(AppExit::Success);
    }
}

pub fn draw_trails(sim: Res<Sim>, mut gizmos: Gizmos) {
    if !sim.show_trails {
        return;
    }
    gizmos.linestrip(sim.ghost_path.iter().copied(), Color::WHITE);
    gizmos.linestrip(sim.path.iter().copied(), Color::srgb(1.0, 0.55, 0.1));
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
            println!(
                "world step {:.3} ms on average, {:.3} ms at most, {} steps",
                world.step_ms_sum / world.steps.max(1) as f64,
                world.step_ms_max,
                world.steps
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
    use gripmap_sim::hall::ROBOT_RADIUS;

    /// The demo drives the aisle, turns on the wet patch and stops without touching anything.
    #[test]
    fn demo_route_is_clear() {
        let layout = Layout::hall();
        let mut sim = Sim::single(true, 0.0, TyreType::Polyurethane75A, &layout, 1);
        let mut furthest = (0.0f32, 0.0f32);
        let mut worst_slip = 0.0f32;
        while sim.time < DEMO_SECONDS {
            sim.step();
            let r = sim.robot();
            assert!(
                sim.world.contacts().is_empty(),
                "hit at t={} ({}, {}): {:?}",
                sim.time,
                r.x,
                r.y,
                sim.world.contacts()
            );
            furthest = (furthest.0.max(r.x.abs()), furthest.1.max(r.y.abs()));
            worst_slip =
                worst_slip.max(r.wheels.iter().map(|w| w.slip_speed()).fold(0.0, f32::max));
        }
        let r = sim.robot();
        let speed = r.velocity().0.hypot(r.velocity().1);
        assert!(speed < 0.02, "the robot has not stopped: {speed} m/s");
        assert!(r.yaw_rate.abs() < 0.02, "still turning: {} rad/s", r.yaw_rate);
        assert!(worst_slip > 2.0 * SKID, "no real slide on the wet patch: slip {worst_slip} m/s");
        let margin = 1.0;
        assert!(furthest.0 < layout::HALL.0 / 2.0 - margin, "near the x walls: {}", furthest.0);
        assert!(furthest.1 < layout::HALL.1 / 2.0 - margin, "near the y walls: {}", furthest.1);
        // The second lap starts again from the same pose.
        for _ in 0..40 {
            sim.step();
        }
        assert!(sim.world.time() < 2.0, "lap did not restart: {}", sim.world.time());
    }

    /// Every robot can get from every free place to every other (what traffic needs).
    #[test]
    fn hall_is_connected() {
        let hall = Layout::hall().sim_hall();
        assert!(hall.is_connected(ROBOT_RADIUS + 0.01), "the hall splits into separate regions");
    }

    #[test]
    fn fleet_runs_and_collides_without_panicking() {
        let layout = Layout::hall();
        let mut sim = Sim::fleet(12, 7, &layout).expect("12 robots fit");
        for _ in 0..1500 {
            sim.step();
        }
        let moved = (0..12).filter(|&i| sim.world.robot(i).velocity().0.abs() > 0.05).count();
        assert!(moved > 0, "nobody moves");
        assert!(sim.step_ms_max < 50.0, "a world step took {} ms", sim.step_ms_max);
    }

    fn parse(args: &[&str]) -> Result<Options, String> {
        parse_from(args.iter().map(|s| s.to_string()))
    }

    #[test]
    fn options_are_checked() {
        assert_eq!(parse(&["--fleet", "7", "--seed", "3"]).unwrap().fleet, Some(7));
        assert_eq!(parse(&["--fleet"]).unwrap().fleet, Some(FLEET_DEFAULT));
        for bad in [
            &["--fleet", "0"][..],
            &["--fleet", "21"],
            &["--fleet", "many"],
            &["--seed", "-1"],
            &["--fleet", "4", "--demo"],
            &["--fleet", "4", "--tyre", "soft"],
            &["--camera", "overview"],
            &["--size", "0", "100"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?} should be refused");
        }
    }
}
