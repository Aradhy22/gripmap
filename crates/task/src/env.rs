//! The mopped-floor task: trips along planned routes through halls with wet stretches.
//! See docs/TASK.md for the specification and the crate documentation for what was changed.
//!
//! Control runs at 10 Hz (five control steps of the simulation). Below it sits a shared law:
//! a pure-pursuit steering law, a slew limit on the speed and a PID on the yaw rate with the
//! gyro. A driver chooses a target speed and a correction to the turn rate.
//!
//! Everything a robot meets depends on its own random stream and on the world's seed and
//! time only, so results do not depend on the number of threads, on the order of worlds, or
//! on what the other robots do.

use gripmap_sim::floor::Floor;
use gripmap_sim::hall::Hall;
use gripmap_sim::rng::Rng;
use gripmap_sim::robot::{Robot, wrap_angle};
use gripmap_sim::tyre::{TyreParams, TyreType};
use gripmap_sim::variety::{self, RobotSpec, Split};
use gripmap_sim::world::{Other, World, WorldConfig};
use gripmap_sim::{CONTROL_STEP, Command, Planner, Surface};

use crate::mop::Mops;
use crate::route::{DS, P, Route, dist};

// --- interface constants ----------------------------------------------------------------

/// Preview distances along the route, m: closer together near the robot.
pub const PREVIEW_S: [f32; 12] = [0.3, 0.6, 0.95, 1.3, 1.7, 2.1, 2.55, 3.0, 3.5, 4.0, 4.5, 5.0];
pub const PREVIEW: usize = 12;

/// A stretch that was mopped: the time (s of the world's clock) and the rectangle (m). This is
/// all that [`TaskEnv::mop_events`] gives; surface, wetness and grip are not part of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MopEvent {
    pub time: f32,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

/// Layout of one row of `obs()`.
pub mod o {
    /// 12 x (x, y in the robot frame / 5 m, curvature / 2 per m).
    pub const ROUTE: usize = 0;
    /// Distance to the goal along the route: / 10 m, and clipped to +-1 m (negative past it).
    pub const GOAL: usize = 36;
    /// Sideways error / 0.3 m (left positive) and heading error / 1.5 rad.
    pub const ERROR: usize = 38;
    /// Forward and sideways speed (/ 1.5, / 1 m/s, lidar odometry, 2 cm/s noise), yaw rate / 2.
    pub const MOTION: usize = 40;
    /// Four wheel speeds as m/s / 1.5, from the motor encoders.
    pub const WHEELS: usize = 43;
    /// Four motor currents / 10 A.
    pub const CURRENT: usize = 47;
    /// Previous action.
    pub const PREV: usize = 51;
    /// Caution knob, 2 c - 1.
    pub const CAUTION: usize = 53;
    /// Grip ahead at the preview points, 2 mu - 1; zero unless the grip is known.
    pub const GRIP: usize = 54;
    /// 1 if the grip is known.
    pub const KNOWN: usize = 66;
    /// 1 while a protective stop is active (the driver's actions are ignored).
    pub const STOP: usize = 67;
}
/// Width of one row of `obs()` for the default observation and for the one with the true
/// grip ahead. Options of phase 4 append values after it, see [`Extra`].
pub const OBS: usize = 68;

/// Extra observation options (phase 4). All off: the observation is exactly the one of
/// phase 3 (`OBS` values), also with `grip_known`.
///
/// The extra values follow the 68 of the base row, in this order:
/// * `here`: 1 value, the true grip of soft rubber under the robot now (mean over the four
///   wheels), 2 mu - 1. (Driver H.)
/// * `robot`: 4 values, the robot's own properties: effective tyre grip factor on dry floor
///   and on wet floor (tyre type times wear), payload mass / 40 kg, command delay / 100 ms.
///   (Driver R; both: HR.)
/// * `window`: the last `window` sensor readings before the current one (oldest first), 13
///   numbers each (motion 3, wheels 4, currents 4, previous action 2, as in the base row
///   at `o::MOTION..o::MOTION + 13`). Cleared when the robot is replaced, not at the end of
///   a trip. (Driver D-window.)
///
/// Measurement noise (default 0 = the phase 3 observation, whose currents and wheel speeds
/// are exact): `current_noise` is the standard deviation in A added to every motor current
/// reading, `wheel_noise` the relative noise of every wheel speed reading (white, per reading).
/// Noise changes the values in `o::WHEELS` and `o::CURRENT`, and so the window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Extra {
    pub here: bool,
    pub robot: bool,
    pub window: usize,
    pub current_noise: f32,
    pub wheel_noise: f32,
}

/// Readings per step in the window.
pub const WINDOW_FEATURES: usize = 13;
/// Values of the robot's own properties.
pub const ROBOT_FEATURES: usize = 4;

impl Extra {
    pub fn width(self) -> usize {
        OBS + self.here as usize
            + if self.robot { ROBOT_FEATURES } else { 0 }
            + self.window * WINDOW_FEATURES
    }
    /// Offsets of the parts inside a row (None if not present).
    pub fn here_at(self) -> Option<usize> {
        self.here.then_some(OBS)
    }
    pub fn robot_at(self) -> Option<usize> {
        self.robot.then_some(OBS + self.here as usize)
    }
    pub fn window_at(self) -> Option<usize> {
        (self.window > 0)
            .then_some(OBS + self.here as usize + if self.robot { ROBOT_FEATURES } else { 0 })
    }
}

/// Layout of one row of `privileged()`, for the critic only.
pub mod p {
    pub const PAYLOAD: usize = 0; // mass / 40, x / 0.08, y / 0.08
    pub const TYRE: usize = 3; // one-hot, 4
    pub const WEAR: usize = 7;
    pub const DELAY: usize = 8; // ms / 100
    pub const STATIC: usize = 9;
    pub const BATTERY: usize = 10;
    pub const GRIP_HERE: usize = 11; // mean over the wheels, 2 mu - 1
    pub const WET_HERE: usize = 12;
    pub const VELOCITY: usize = 13; // true forward, sideways, yaw rate (scaled as in obs)
    pub const TIME: usize = 16; // elapsed share of the time limit
    pub const DRYING: usize = 17; // drying time / 600 s
    pub const GRIP_AHEAD: usize = 18; // 12 true values, always
    /// Distance to the next protective stop on the route / 10 m, 1 if none is left.
    pub const NEXT_STOP: usize = 30;
}
pub const PRIVILEGED: usize = 31;
pub const ACTIONS: usize = 2;

/// Control step of the task, s.
pub const DT: f32 = 0.1;
/// Simulation control steps per task step.
pub const SUB: usize = 5;
/// Highest target speed, m/s, and the largest correction of the turn rate, rad/s.
pub const V_MAX: f32 = 1.5;
pub const CORR_MAX: f32 = 0.6;

// --- the shared law ------------------------------------------------------------------------

const LOOK0: f32 = 0.25;
const LOOK1: f32 = 0.12;
const SLEW_UP: f32 = 1.2;
const SLEW_DOWN: f32 = 4.0;
/// Heading error to the look-ahead point, rad, up to which the full speed is allowed, and
/// from which there is none (the robot turns on the spot).
const TURN_FREE: f32 = 0.25;
const TURN_FIRST: f32 = 0.7;
const MIN_PURSUIT_SPEED: f32 = 0.15;
/// Largest turn rate of the pursuit law, rad/s (the robot cannot spin faster than about 1).
const MAX_PURSUIT: f32 = 1.4;
const MAX_TURN_COMMAND: f32 = 2.4;

// --- incidents -----------------------------------------------------------------------------

/// Grip below which wet floor counts as slick, for the statistics.
pub const SLICK_GRIP: f32 = 0.30;
pub const OFF_ROUTE: f32 = 0.30;
pub const OVERSHOOT: f32 = 0.20;
pub const GOAL_RADIUS: f32 = 0.30;
/// Time limit as a multiple of the time the route takes at 1 m/s.
pub const TIME_FACTOR: f32 = 4.0;
const REST_SPEED: f32 = 0.03;
const REST_TURN: f32 = 0.15;
const REST_STEPS: u32 = 3;
/// Rest counts as the end of a trip only this close to the goal along the route, m.
const NEAR_GOAL: f32 = 1.5;

// --- protective stops ----------------------------------------------------------------------

/// The robot must be at rest within this distance of where the stop was triggered, m.
pub const STOP_DISTANCE: f32 = 0.70;
/// Seconds of standstill after the robot has stopped, before the way is free again.
pub const STOP_HOLD: f32 = 1.0;
/// Stops lie at least this far from the start and from the goal, m, and closer ones merge.
pub const STOP_MARGIN: f32 = 1.5;
pub const STOP_MERGE: f32 = 1.0;
/// A stretch of the route is slippery where soft rubber has less grip than this; stretches
/// shorter than `STOP_MIN_STRETCH` are ignored, m.
pub const STOP_SLICK: f32 = 0.3;
pub const STOP_MIN_STRETCH: f32 = 0.3;
/// Chance of one more stop at a uniformly random point of the route.
pub const STOP_RANDOM: f32 = 0.5;

// --- reward --------------------------------------------------------------------------------

/// Per step: progress in m times 1, minus this for every step.
pub const R_TIME: f32 = 0.05;
/// Per step and metre of distance from the route beyond `R_OFF_FREE`.
pub const R_OFF: f32 = 1.0;
pub const R_OFF_FREE: f32 = 0.10;
/// Times the squared change of the action, summed over its two numbers.
pub const R_JERK: f32 = 0.02;
/// Price of an incident at caution `c`: from `PENALTY.0` (c = 0) to `PENALTY.1` (c = 1),
/// geometrically in between.
pub const PENALTY: (f32, f32) = (15.0, 1160.0);

pub fn penalty(c: f32) -> f32 {
    PENALTY.0 * (PENALTY.1 / PENALTY.0).powf(c.clamp(0.0, 1.0))
}

/// What ended a trip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Incident {
    /// Finished at rest within 0.30 m of the goal and at most 0.20 m beyond it.
    None,
    /// More than 0.30 m from the route.
    OffRoute,
    /// At rest more than 0.20 m beyond the goal or more than 0.30 m from it.
    Goal,
    /// Touched a solid or a wall.
    Touch,
    /// Not at rest within 0.70 m of where a protective stop was triggered.
    Stop,
    /// Not finished within 4 times the time at 1 m/s. These trips are also `truncated`.
    Time,
}

/// A trip that ended in the last step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trip {
    /// Robot and world, counted over the whole environment.
    pub robot: usize,
    pub world: usize,
    pub world_seed: u64,
    /// Length of the route, m.
    pub length: f32,
    /// From the start to the stop (to the incident, if there was one), s.
    pub time: f32,
    /// Distance covered along the route, m (the length, if it was finished).
    pub progress: f32,
    pub incident: Incident,
    pub caution: f32,
    /// Largest distance from the route, m.
    pub max_error: f32,
    /// Distance stopped beyond the goal, m (0 if short of it or not stopped).
    pub overshoot: f32,
    /// Some wheel was on a mopped stretch that was wet (more than 0.3) with grip below 0.30.
    pub crossed_slick: bool,
    /// The same on any wet floor, puddles included.
    pub crossed_wet: bool,
    /// Sum of the rewards of the trip.
    pub ret: f32,
    /// The return by term: progress, time, distance from the route, jerk, incident (the
    /// last four are negative).
    pub terms: [f32; 5],
    /// Protective stops passed, and the longest stopping distance, m.
    pub stops: u32,
    pub stop_distance: f32,
    /// Speed and largest curvature (within 0.5 m) at the end, for sorting incidents.
    pub end_speed: f32,
    pub end_curvature: f32,
}

impl Trip {
    /// Mean speed of the trip, m/s: distance covered over time (standing start and final
    /// stop included; an aborted trip counts what it covered).
    pub fn speed(&self) -> f32 {
        self.progress / self.time.max(0.1)
    }
}

// --- configuration ----------------------------------------------------------------------

/// First world index of validation, test and harder worlds. Validation takes
/// `0..TEST_FIRST` of `Split::Test`, test takes `TEST_FIRST..HARDER_FIRST`; harder worlds
/// are `Split::Harder` and start at `HARDER_FIRST` (their seeds differ from the test worlds
/// of the same index only in what is drawn from them, so keep the ranges apart).
pub const TEST_FIRST: usize = 100_000;
pub const HARDER_FIRST: usize = 200_000;

#[derive(Clone, Debug)]
pub struct TaskConfig {
    pub worlds: usize,
    pub robots_per_world: usize,
    pub split: Split,
    pub base_seed: u64,
    /// Index of the first world within the split.
    pub first_world: usize,
    /// Whether the true grip ahead is in the observation (for F).
    pub grip_known: bool,
    /// Extra observation options (all off by default).
    pub extra: Extra,
    /// `false`: one dry concrete floor and nominal robots (for driver B).
    pub varied: bool,
    /// Threads for stepping the worlds; 0 or 1: the calling thread.
    pub threads: usize,
    /// Mean number of mopped stretches that are wet at any one time.
    pub mop_active: f32,
    /// Passes of the route smoothing, drawn per trip from this range (fewer: tighter turns).
    pub smoothing: (usize, usize),
    /// Shortest route, m.
    pub min_route: f32,
    /// Share of goals that are put inside a stretch that is still wet.
    pub goal_slick: f32,
    /// Share of mopped stretches laid at a turn of a route.
    pub mop_turns: f32,
    /// Whether the corners of routes are sharp (the planner's rounding undone).
    pub sharp_corners: bool,
    /// Length of a mopped stretch along the aisle, m (from, to).
    pub mop_length: (f32, f32),
}

impl Default for TaskConfig {
    fn default() -> Self {
        Self {
            worlds: 16,
            robots_per_world: 10,
            split: Split::Train,
            base_seed: 0,
            first_world: 0,
            grip_known: false,
            extra: Extra::default(),
            varied: true,
            threads: 1,
            mop_active: DEFAULT_MOP_ACTIVE,
            smoothing: (0, 2),
            min_route: 9.0,
            goal_slick: 0.2,
            mop_turns: 0.5,
            sharp_corners: true,
            mop_length: crate::mop::LENGTH,
        }
    }
}

/// See docs of the crate: chosen so that about half of all trips cross a slick stretch.
pub const DEFAULT_MOP_ACTIVE: f32 = 3.0;

impl TaskConfig {
    /// Validation worlds: the first indices of `Split::Test`.
    pub fn validation(worlds: usize, robots_per_world: usize) -> Self {
        Self { worlds, robots_per_world, split: Split::Test, first_world: 0, ..Self::default() }
    }

    pub fn test(worlds: usize, robots_per_world: usize) -> Self {
        Self {
            worlds,
            robots_per_world,
            split: Split::Test,
            first_world: TEST_FIRST,
            ..Self::default()
        }
    }

    pub fn harder(worlds: usize, robots_per_world: usize) -> Self {
        Self {
            worlds,
            robots_per_world,
            split: Split::Harder,
            first_world: HARDER_FIRST,
            ..Self::default()
        }
    }

    /// Seed of world `w` (counted from the first of this environment).
    pub fn world_seed(&self, w: usize) -> u64 {
        variety::world_seed(self.base_seed, self.split, (self.first_world + w) as u64)
    }
}

// --- what a driver may see -----------------------------------------------------------------

/// Everything a rule driver without knowledge of the floor gets. It has no way to the
/// floor: the grip is only reachable through [`Oracle`].
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    pub route: &'a Route,
    /// Counts the trips of this robot: changes when there is a new route.
    pub trip_id: u64,
    pub robot: usize,
    /// Index of the route point nearest to the robot, and progress along the route, m
    /// (beyond the length once the goal is passed).
    pub at: usize,
    pub s: f32,
    pub length: f32,
    /// Sideways error (left positive) and heading error to the route, m and rad.
    pub lateral: f32,
    pub heading_err: f32,
    pub x: f32,
    pub y: f32,
    pub yaw: f32,
    /// Forward and sideways speed from lidar odometry, and the gyro's yaw rate.
    pub v: f32,
    pub vy: f32,
    pub yaw_rate: f32,
    /// Speed the shared law is commanding now.
    pub vcmd: f32,
    /// Wheel speeds in m/s (encoders) and motor currents, A.
    pub wheel_speed: [f32; 4],
    pub current: [f32; 4],
    pub elapsed: f32,
    pub time_limit: f32,
    pub prev_action: [f32; 2],
}

/// The true grip of the floor under a robot's tyres. Only drivers with F knowledge get it.
#[derive(Clone, Copy)]
pub struct Oracle<'a> {
    floor: &'a Floor,
    tyre: &'a TyreParams,
    time: f32,
}

impl Oracle<'_> {
    /// Friction coefficient of this robot's tyres at a point (dry and wet blended, worn).
    pub fn grip(&self, x: f32, y: f32) -> f32 {
        self.tyre.grip(&self.floor.contact(x, y, self.time))
    }

    /// Lowest grip across the route at point `i`: on the route and 0.25 m to either side.
    pub fn route_grip(&self, route: &Route, i: usize) -> f32 {
        let i = i.min(route.p.len() - 1);
        let (q, n) = (route.p[i], route.normal(i));
        [0.0f32, 0.25, -0.25]
            .iter()
            .map(|d| self.grip(q.0 + n.0 * d, q.1 + n.1 * d))
            .fold(f32::MAX, f32::min)
    }
}

/// Anything that can drive an environment: rules from a [`View`], policies from `obs()`.
pub trait Driver {
    /// Write `env.len() * ACTIONS` actions in [-1, 1].
    fn act(&mut self, env: &TaskEnv, actions: &mut [f32]);
}

// --- per robot state ----------------------------------------------------------------------

struct Bot {
    rng: Rng,
    noise: Rng,
    route: Route,
    raw: Vec<P>,
    trip_id: u64,
    length: f32,
    at: usize,
    s: f32,
    prog_prev: f32,
    lateral: f32,
    heading_err: f32,
    vcmd: f32,
    yaw_i: f32,
    action: [f32; 2],
    drawn: f32,
    t0: f64,
    t_rest: f64,
    rest: u32,
    max_err: f32,
    crossed: bool,
    crossed_wet: bool,
    touched: bool,
    /// Protective stops of this trip (route positions, m, ascending), the next one, and the
    /// state: 0 none active, 1 braking, 2 held at rest. Where it was triggered, sub-steps
    /// held, the longest stopping distance so far, and whether the limit was passed.
    stops: Vec<f32>,
    stop_slick: Vec<bool>,
    ps_next: usize,
    ps: u8,
    ps_from: P,
    ps_hold: u32,
    ps_dist: f32,
    ps_hit: bool,
    /// Stage only: the trip is over, the robot is held at rest and not given a new trip.
    ended: bool,
    /// Stage only: the robot stands at rest until this world time, s.
    hold: f64,
    ret: f32,
    terms: [f32; 5],
    // Sensor readings of the last observation.
    v_odom: f32,
    vy_odom: f32,
    gyro: f32,
    /// Ring of the last `window` readings (oldest at `hist_head`), see [`Extra::window`].
    hist: Vec<f32>,
    hist_head: usize,
}

/// A world with its robots, its planner and its mopping.
struct Slot {
    world: World,
    /// A copy of the world's hall, so that the floor can be changed while it is read.
    hall: Hall,
    planner: Planner,
    mops: Mops,
    bots: Vec<Bot>,
    cmds: Vec<Command>,
    index: usize,
    seed: u64,
    grip_known: bool,
    extra: Extra,
    width: usize,
    /// Robots replaced in the last step (their `obs` row is the first of a new robot).
    fresh: Vec<bool>,
    smoothing: (usize, usize),
    min_route: f32,
    goal_slick: f32,
    sharp: bool,
    fixed: Option<f32>,
    /// A fixed stage ([`Stage`]): the trip is not replaced when it ends.
    stage: bool,
    trips: Vec<Trip>,
    obs: Vec<f32>,
    privileged: Vec<f32>,
    final_obs: Vec<f32>,
    final_privileged: Vec<f32>,
    rewards: Vec<f32>,
    done: Vec<bool>,
    truncated: Vec<bool>,
}

fn nominal_spec(rng: &mut Rng) -> RobotSpec {
    let mut params = gripmap_sim::RobotParams::fr1().with_tyre(TyreType::SoftRubber);
    params.tyre.wear = 1.0;
    RobotSpec {
        params,
        delay_steps: 0,
        charge: 1.0,
        imu: gripmap_sim::sensors::Imu::new(1.0 / CONTROL_STEP, rng),
    }
}

fn sanitize(a: f32) -> f32 {
    if a.is_nan() { 0.0 } else { a.clamp(-1.0, 1.0) }
}

impl Slot {
    fn new(cfg: &TaskConfig, w: usize) -> Self {
        let seed = cfg.world_seed(w);
        let n = cfg.robots_per_world;
        let mut world = if cfg.varied {
            World::new(WorldConfig {
                robots: n,
                seed,
                split: cfg.split,
                hall: None,
                robot_contacts: false,
                puddles: false,
            })
        } else {
            let hall = Hall::random(variety::hall_seed(seed));
            let mut floor = Floor::uniform(hall.size.0, hall.size.1, Surface::Concrete);
            // Spills dry at once: the floor stays dry.
            floor.drying_time = 1e-4;
            let mut r = Rng::new(seed ^ 0x006E_6F6D);
            let specs = (0..n).map(|_| nominal_spec(&mut r)).collect();
            let mut world = World::from_parts(hall, floor, specs, None, seed);
            world.robot_contacts = false;
            world
        };
        let drying = world.floor().drying_time;
        let mut mops = Mops::new(
            seed,
            drying,
            if cfg.varied { cfg.mop_active } else { 0.0 },
            cfg.mop_turns,
            cfg.mop_length,
        );
        let hall = world.hall().clone();
        let mut planner = Planner::new(&hall);
        mops.preroll(&hall, &mut planner, world.floor_mut());
        let bots = (0..n)
            .map(|i| {
                let rs = variety::robot_seed(seed, i) ^ 0x7461_736B;
                Bot {
                    rng: Rng::new(variety::mix(rs)),
                    noise: Rng::new(variety::mix(rs ^ 0x1)),
                    route: Route::default(),
                    raw: Vec::new(),
                    trip_id: 0,
                    length: 0.0,
                    at: 0,
                    s: 0.0,
                    prog_prev: 0.0,
                    lateral: 0.0,
                    heading_err: 0.0,
                    vcmd: 0.0,
                    yaw_i: 0.0,
                    action: [0.0; 2],
                    drawn: 0.5,
                    t0: 0.0,
                    t_rest: 0.0,
                    rest: 0,
                    max_err: 0.0,
                    crossed: false,
                    crossed_wet: false,
                    touched: false,
                    stops: Vec::new(),
                    stop_slick: Vec::new(),
                    ps_next: 0,
                    ps: 0,
                    ps_from: (0.0, 0.0),
                    ps_hold: 0,
                    ps_dist: 0.0,
                    ps_hit: false,
                    ended: false,
                    hold: 0.0,
                    ret: 0.0,
                    terms: [0.0; 5],
                    v_odom: 0.0,
                    vy_odom: 0.0,
                    gyro: 0.0,
                    hist: vec![0.0; cfg.extra.window * WINDOW_FEATURES],
                    hist_head: 0,
                }
            })
            .collect();
        let mut slot = Self {
            world,
            hall,
            planner,
            mops,
            bots,
            cmds: vec![Command::default(); n],
            index: w,
            seed,
            grip_known: cfg.grip_known,
            extra: cfg.extra,
            width: cfg.extra.width(),
            fresh: vec![true; n],
            smoothing: cfg.smoothing,
            min_route: cfg.min_route,
            goal_slick: cfg.goal_slick,
            sharp: cfg.sharp_corners,
            fixed: None,
            stage: false,
            trips: Vec::with_capacity(n),
            obs: vec![0.0; n * cfg.extra.width()],
            privileged: vec![0.0; n * PRIVILEGED],
            final_obs: vec![0.0; n * cfg.extra.width()],
            final_privileged: vec![0.0; n * PRIVILEGED],
            rewards: vec![0.0; n],
            done: vec![false; n],
            truncated: vec![false; n],
        };
        for i in 0..n {
            slot.begin_trip(i, false);
            slot.observe(i, false);
        }
        slot
    }

    /// One robot on a fixed stage, see [`Stage`].
    fn from_stage(stage: &Stage, cfg: &TaskConfig) -> Self {
        let mut cfg = cfg.clone();
        let n = 1 + stage.others.len();
        cfg.worlds = 1;
        cfg.robots_per_world = n;
        cfg.varied = true;
        cfg.mop_active = 0.0;
        let seed = stage.seed;
        let mut specs = vec![stage.spec.clone()];
        let mut poses = vec![stage.start];
        specs.extend(stage.others.iter().map(|o| o.spec.clone()));
        poses.extend(stage.others.iter().map(|o| o.start));
        let mut world =
            World::from_parts(stage.hall.clone(), stage.floor.clone(), specs, Some(poses), seed);
        world.robot_contacts = false;
        let hall = world.hall().clone();
        let bots = (0..n)
            .map(|i| {
                let rs = variety::robot_seed(seed, i) ^ 0x7461_736B;
                let route = if i == 0 { &stage.route } else { &stage.others[i - 1].route };
                Bot {
                    rng: Rng::new(variety::mix(rs)),
                    noise: Rng::new(variety::mix(rs ^ 0x1)),
                    route: Route::default(),
                    raw: route.clone(),
                    trip_id: 0,
                    length: 0.0,
                    at: 0,
                    s: 0.0,
                    prog_prev: 0.0,
                    lateral: 0.0,
                    heading_err: 0.0,
                    vcmd: 0.0,
                    yaw_i: 0.0,
                    action: [0.0; 2],
                    drawn: 0.5,
                    t0: 0.0,
                    t_rest: 0.0,
                    rest: 0,
                    max_err: 0.0,
                    crossed: false,
                    crossed_wet: false,
                    touched: false,
                    stops: Vec::new(),
                    stop_slick: Vec::new(),
                    ps_next: 0,
                    ps: 0,
                    ps_from: (0.0, 0.0),
                    ps_hold: 0,
                    ps_dist: 0.0,
                    ps_hit: false,
                    ended: false,
                    hold: if i == 0 { stage.hold as f64 } else { stage.others[i - 1].hold as f64 },
                    ret: 0.0,
                    terms: [0.0; 5],
                    v_odom: 0.0,
                    vy_odom: 0.0,
                    gyro: 0.0,
                    hist: vec![0.0; cfg.extra.window * WINDOW_FEATURES],
                    hist_head: 0,
                }
            })
            .collect();
        let mut slot = Self {
            planner: Planner::new(&hall),
            mops: Mops::new(seed, world.floor().drying_time, 0.0, 0.0, cfg.mop_length),
            world,
            hall,
            bots,
            cmds: vec![Command::default(); n],
            index: 0,
            seed,
            grip_known: cfg.grip_known,
            extra: cfg.extra,
            width: cfg.extra.width(),
            fresh: vec![true; n],
            smoothing: cfg.smoothing,
            min_route: cfg.min_route,
            goal_slick: cfg.goal_slick,
            sharp: cfg.sharp_corners,
            fixed: None,
            stage: true,
            trips: Vec::with_capacity(n),
            obs: vec![0.0; n * cfg.extra.width()],
            privileged: vec![0.0; n * PRIVILEGED],
            final_obs: vec![0.0; n * cfg.extra.width()],
            final_privileged: vec![0.0; n * PRIVILEGED],
            rewards: vec![0.0; n],
            done: vec![false; n],
            truncated: vec![false; n],
        };
        for i in 0..n {
            let (passes, stops) = if i == 0 {
                (stage.passes, &stage.stops)
            } else {
                (stage.others[i - 1].passes, &stage.others[i - 1].stops)
            };
            slot.recondition(i);
            let bot = &mut slot.bots[i];
            let raw = std::mem::take(&mut bot.raw);
            bot.route.build(&raw, passes);
            bot.raw = raw;
            slot.start_trip(i, 0.0);
            let bot = &mut slot.bots[i];
            bot.stops = stops.clone();
            bot.stop_slick = vec![false; stops.len()];
        }
        for i in 0..n {
            slot.observe(i, false);
        }
        slot
    }

    /// Whether a wheel of robot `i` is on slick floor, and on a mopped stretch of it.
    fn slick_under(&self, i: usize) -> (bool, bool) {
        let t = self.world.time() as f32;
        let r = self.world.robot(i);
        let tyre = &self.world.spec(i).params.tyre;
        let (mut any, mut mop) = (false, false);
        for k in 0..4 {
            let q = r.wheel_world(k);
            let c = self.world.floor().contact(q.0, q.1, t);
            if c.wetness > 0.3 && tyre.grip(&c) < SLICK_GRIP {
                any = true;
                mop |= self
                    .mops
                    .recent
                    .iter()
                    .any(|m| q.0 >= m.x0 && q.0 <= m.x1 && q.1 >= m.y0 && q.1 <= m.y1);
            }
        }
        (any, mop)
    }

    fn caution(&self, i: usize) -> f32 {
        self.fixed.unwrap_or(self.bots[i].drawn)
    }

    /// Plan a new route for robot `i` from where it stands.
    fn begin_trip(&mut self, i: usize, relocate: bool) {
        if relocate {
            self.relocate(i);
        } else {
            self.recondition(i);
        }
        let now = self.world.time();
        let mut attempts = 0;
        loop {
            attempts += 1;
            if attempts % 100 == 0 {
                self.relocate(i);
            }
            let r = self.world.robot(i);
            let start = (r.x, r.y);
            let bot = &mut self.bots[i];
            let goal = if bot.rng.unit() < self.goal_slick {
                self.mops
                    .random_wet_point(&mut bot.rng, now)
                    .filter(|g| self.world.hall().box_is_free(g.0, g.1, 0.0, 0.25))
                    .map(|g| (g.0, g.1, 0.0))
            } else {
                None
            };
            let goal =
                goal.unwrap_or_else(|| self.world.hall().random_free_pose(&mut bot.rng, 0.25));
            let goal = (goal.0, goal.1);
            if dist(start, goal) < 5.0 {
                continue;
            }
            if !self.planner.plan_into(self.world.hall(), start, goal, &[], &mut bot.raw) {
                continue;
            }
            let length: f32 = bot.raw.windows(2).map(|w| dist(w[0], w[1])).sum();
            if length < self.min_route {
                continue;
            }
            let passes = if self.smoothing.0 >= self.smoothing.1 {
                self.smoothing.0
            } else {
                self.smoothing.0
                    + (bot.rng.next_u64() % (self.smoothing.1 - self.smoothing.0 + 1) as u64)
                        as usize
            };
            if self.sharp {
                crate::route::sharpen(&mut bot.raw, self.world.hall());
            }
            bot.route.build(&bot.raw, passes);
            break;
        }
        self.start_trip(i, now);
    }

    /// Begin the trip along the route that robot `i` now has: reset its trip state, turn it
    /// along the route and plan the protective stops.
    fn start_trip(&mut self, i: usize, now: f64) {
        let bot = &mut self.bots[i];
        bot.trip_id += 1;
        bot.length = bot.route.len();
        bot.at = 0;
        bot.s = 0.0;
        bot.prog_prev = 0.0;
        bot.lateral = 0.0;
        bot.heading_err = 0.0;
        bot.vcmd = 0.0;
        bot.yaw_i = 0.0;
        bot.drawn = bot.rng.unit();
        bot.t0 = now;
        bot.rest = 0;
        bot.max_err = 0.0;
        bot.crossed = false;
        bot.crossed_wet = false;
        bot.touched = false;
        bot.ret = 0.0;
        bot.ps = 0;
        bot.ps_next = 0;
        bot.ps_dist = 0.0;
        bot.ps_hit = false;
        bot.ps_hold = 0;
        bot.terms = [0.0; 5];
        // The robot stands turned along its new route (it is at rest, and turning on the
        // spot on a slick floor makes it drift, which is not what the task is about).
        let t = self.bots[i].route.tangent(0);
        self.world.robot_mut(i).yaw = t.1.atan2(t.0);
        self.plan_stops(i, now as f32);
        let robot = self.world.robot(i);
        let route = &self.bots[i].route;
        let (at, s, lat, he) = track(route, 0, robot);
        let bot = &mut self.bots[i];
        (bot.at, bot.s, bot.lateral, bot.heading_err) = (at, s, lat, he);
    }

    /// Where the protective stops of robot `i`'s new trip are: once at a random point of
    /// every slippery stretch of the route, and with probability one half once at a random
    /// point of the whole route.
    fn plan_stops(&mut self, i: usize, now: f32) {
        let bot = &mut self.bots[i];
        bot.stops.clear();
        bot.stop_slick.clear();
        let n = bot.route.p.len();
        let margin = (STOP_MARGIN / DS).ceil() as usize;
        if n <= 2 * margin + 2 {
            return;
        }
        let (first, last) = (margin, n - 1 - margin);
        let slick = |k: usize| {
            let q = bot.route.p[k];
            self.world.floor().contact(q.0, q.1, now).mu() < STOP_SLICK
        };
        let mut run: Option<usize> = None;
        for k in first..=last + 1 {
            let on = k <= last && slick(k);
            match (on, run) {
                (true, None) => run = Some(k),
                (false, Some(a)) => {
                    run = None;
                    let b = k - 1;
                    if (b - a + 1) as f32 * DS >= STOP_MIN_STRETCH {
                        let at = a + (bot.rng.next_u64() % (b - a + 1) as u64) as usize;
                        bot.stops.push(at as f32 * DS);
                        bot.stop_slick.push(true);
                    }
                }
                _ => {}
            }
        }
        if bot.rng.unit() < STOP_RANDOM {
            let at = bot.rng.range(first as f32 * DS, last as f32 * DS);
            bot.stops.push(at);
            bot.stop_slick.push(false);
        }
        // Insertion sort by position (a handful of stops), keeping the flags with them.
        for k in 1..bot.stops.len() {
            let mut m = k;
            while m > 0 && bot.stops[m - 1] > bot.stops[m] {
                bot.stops.swap(m - 1, m);
                bot.stop_slick.swap(m - 1, m);
                m -= 1;
            }
        }
        // Stops closer than a metre merge; the one on a slippery stretch stays.
        let mut kept = 0;
        for k in 0..bot.stops.len() {
            if kept > 0 && bot.stops[k] - bot.stops[kept - 1] < STOP_MERGE {
                if bot.stop_slick[k] && !bot.stop_slick[kept - 1] {
                    bot.stops[kept - 1] = bot.stops[k];
                    bot.stop_slick[kept - 1] = true;
                }
            } else {
                bot.stops[kept] = bot.stops[k];
                bot.stop_slick[kept] = bot.stop_slick[k];
                kept += 1;
            }
        }
        bot.stops.truncate(kept);
        bot.stop_slick.truncate(kept);
    }

    /// A fresh robot at a random free pose, at rest.
    fn relocate(&mut self, i: usize) {
        // `reset_robot` makes the robot new (battery, motors, controller, delay line) and
        // draws a pose from the world's shared generator; the pose is replaced by one from
        // the robot's own generator, so that no robot depends on another.
        self.world.reset_robot(i);
        let pose = self.world.hall().random_free_pose(&mut self.bots[i].rng, 0.25);
        let r = self.world.robot_mut(i);
        (r.x, r.y, r.yaw) = pose;
        // A new robot has no memory.
        self.fresh[i] = true;
        let bot = &mut self.bots[i];
        bot.hist.fill(0.0);
        bot.hist_head = 0;
    }

    /// Every trip starts with the robot's own charge and cold motors.
    fn recondition(&mut self, i: usize) {
        let spec = self.world.spec(i).clone();
        let r = self.world.robot_mut(i);
        r.battery = gripmap_sim::battery::BatteryState::new(&spec.params.battery, spec.charge);
        for m in &mut r.motors {
            m.winding_temp = spec.params.motor.ambient_temp as f64;
            m.housing_temp = spec.params.motor.ambient_temp as f64;
        }
    }

    fn step(&mut self, actions: &[f32]) {
        self.step_with(actions, None);
    }

    /// As `step`; `observer` is called after every control step with the world and what
    /// the safety system and the driver's law did, for robot 0 (see [`TaskEnv::step_observed`]).
    fn step_with(&mut self, actions: &[f32], mut observer: Option<&mut Observer>) {
        let n = self.bots.len();
        self.trips.clear();
        self.done.fill(false);
        self.truncated.fill(false);
        self.fresh.fill(false);
        let now = self.world.time();
        self.mops.advance(now, &self.hall, &mut self.planner, self.world.floor_mut());
        for i in 0..n {
            let a = [sanitize(actions[2 * i]), sanitize(actions[2 * i + 1])];
            let bot = &mut self.bots[i];
            let jerk = (a[0] - bot.action[0]).powi(2) + (a[1] - bot.action[1]).powi(2);
            self.rewards[i] = -R_JERK * jerk;
            bot.action = a;
        }
        for _ in 0..SUB {
            for i in 0..n {
                let gyro = self.world.imu_reading(i).gyro_z;
                let bot = &mut self.bots[i];
                bot.gyro = gyro;
                if bot.ended || self.world.time() < bot.hold {
                    self.cmds[i] = Command::default();
                    continue;
                }
                let a = bot.action;
                let (vt, corr) = ((a[0] + 1.0) * 0.5 * V_MAX, a[1] * CORR_MAX);
                self.cmds[i] = law(bot, self.world.robot(i), vt, corr, gyro);
                protective_stop(bot, self.world.robot(i), &mut self.cmds[i]);
            }
            self.world.step(&self.cmds);
            for c in self.world.contacts() {
                if matches!(c.other, Other::Solid(_) | Other::Wall(_)) {
                    self.bots[c.robot].touched = true;
                }
            }
            if let Some(f) = observer.as_deref_mut() {
                let infos: Vec<SubInfo> = self
                    .bots
                    .iter()
                    .zip(&self.cmds)
                    .map(|(bot, cmd)| SubInfo {
                        command: *cmd,
                        stop: bot.ps,
                        stop_from: bot.ps_from,
                        stop_distance: bot.ps_dist,
                        stop_failed: bot.ps_hit,
                        next_stop: bot.stops.get(bot.ps_next).copied(),
                        s: bot.s,
                        lateral: bot.lateral,
                        touched: bot.touched,
                        ended: bot.ended,
                    })
                    .collect();
                f(&self.world, &infos);
            }
        }
        for i in 0..n {
            self.finish(i);
        }
    }

    fn finish(&mut self, i: usize) {
        if self.bots[i].ended {
            self.rewards[i] = 0.0;
            self.observe(i, false);
            return;
        }
        if self.extra.window > 0 {
            // The readings the driver saw at the start of this step join the window.
            let w = self.width;
            let bot = &mut self.bots[i];
            let k = self.extra.window;
            let f = &self.obs[i * w + o::MOTION..i * w + o::MOTION + WINDOW_FEATURES];
            let at = bot.hist_head * WINDOW_FEATURES;
            bot.hist[at..at + WINDOW_FEATURES].copy_from_slice(f);
            bot.hist_head = (bot.hist_head + 1) % k;
        }
        let now = self.world.time();
        let (at, s, lat, he) = {
            let b = &self.bots[i];
            track(&b.route, b.at, self.world.robot(i))
        };
        let (slick_any, slick_mop) = self.slick_under(i);
        let r = self.world.robot(i);
        let speed = {
            let (vx, vy) = r.velocity();
            vx.hypot(vy)
        };
        let yaw_rate = r.yaw_rate;
        let goal = self.bots[i].route.goal();
        let at_goal = dist((r.x, r.y), goal);
        let c = self.caution(i);
        let bot = &mut self.bots[i];
        (bot.at, bot.s, bot.lateral, bot.heading_err) = (at, s, lat, he);
        let length = bot.length;
        let prog = s.clamp(0.0, length);
        let off = (lat.abs() - R_OFF_FREE).max(0.0);
        let jerk_cost = self.rewards[i];
        let mut reward = jerk_cost + (prog - bot.prog_prev) - R_TIME - R_OFF * off;
        bot.terms[0] += prog - bot.prog_prev;
        bot.terms[1] -= R_TIME;
        bot.terms[2] -= R_OFF * off;
        bot.terms[3] += jerk_cost;
        bot.prog_prev = prog;
        bot.max_err = bot.max_err.max(lat.abs());
        if slick_any {
            bot.crossed_wet = true;
        }
        if slick_mop {
            bot.crossed = true;
        }
        let near_goal = length - s < NEAR_GOAL && bot.ps == 0;
        if near_goal && speed < REST_SPEED && yaw_rate.abs() < REST_TURN {
            if bot.rest == 0 {
                bot.t_rest = now;
            }
            bot.rest += 1;
        } else {
            bot.rest = 0;
        }
        let elapsed = (now - bot.t0) as f32;
        let beyond = s - length;
        let mut incident = None;
        let mut time = elapsed;
        if bot.touched {
            incident = Some(Incident::Touch);
        } else if bot.ps_hit {
            incident = Some(Incident::Stop);
        } else if lat.abs() > OFF_ROUTE {
            incident = Some(Incident::OffRoute);
        } else if bot.rest >= REST_STEPS {
            time = (bot.t_rest - bot.t0) as f32;
            incident = Some(if beyond > OVERSHOOT || at_goal > GOAL_RADIUS {
                Incident::Goal
            } else {
                Incident::None
            });
        } else if elapsed > TIME_FACTOR * length {
            incident = Some(Incident::Time);
        }
        let Some(kind) = incident else {
            self.rewards[i] = reward;
            bot.ret += reward;
            self.observe(i, false);
            return;
        };
        let bot = &mut self.bots[i];
        if kind != Incident::None {
            reward -= penalty(c);
            bot.terms[4] -= penalty(c);
        }
        bot.ret += reward;
        self.rewards[i] = reward;
        let bot = &self.bots[i];
        let kmax = {
            let (lo, hi) = (at.saturating_sub(5), (at + 5).min(bot.route.k.len() - 1));
            bot.route.k[lo..=hi].iter().fold(0.0f32, |m, k| m.max(k.abs()))
        };
        self.trips.push(Trip {
            robot: i,
            world: self.index,
            world_seed: self.seed,
            length,
            time,
            progress: if kind == Incident::None { length } else { prog },
            incident: kind,
            caution: c,
            max_error: bot.max_err,
            overshoot: beyond.max(0.0),
            crossed_slick: bot.crossed,
            crossed_wet: bot.crossed_wet,
            ret: bot.ret,
            terms: bot.terms,
            stops: bot.ps_next as u32 + (bot.ps != 0) as u32,
            stop_distance: bot.ps_dist,
            end_speed: speed,
            end_curvature: kmax,
        });
        self.done[i] = true;
        self.truncated[i] = kind == Incident::Time;
        self.observe(i, true);
        if self.stage {
            self.bots[i].ended = true;
        } else {
            self.begin_trip(i, kind != Incident::None);
        }
        self.observe(i, false);
    }

    /// Observation of robot `i`, into the rows for the current observation, or for the
    /// final one of a trip.
    fn observe(&mut self, i: usize, fin: bool) {
        let c = self.caution(i);
        let known = self.grip_known;
        let (obs, pv) = if fin {
            (&mut self.final_obs, &mut self.final_privileged)
        } else {
            (&mut self.obs, &mut self.privileged)
        };
        let w = self.width;
        observe(
            &self.world,
            i,
            &mut self.bots[i],
            c,
            known,
            self.extra,
            &mut obs[i * w..(i + 1) * w],
            &mut pv[i * PRIVILEGED..(i + 1) * PRIVILEGED],
        );
    }

    fn set_caution(&mut self, c: Option<f32>) {
        self.fixed = c;
        for i in 0..self.bots.len() {
            self.obs[i * self.width + o::CAUTION] = 2.0 * self.caution(i) - 1.0;
        }
    }
}

// --- tracking, law, observation ---------------------------------------------------------

/// Nearest route point at or after `at` (within 1.5 m ahead), progress along the route,
/// signed sideways error and heading error.
fn track(route: &Route, at: usize, r: &Robot) -> (usize, f32, f32, f32) {
    let n = route.p.len();
    let pos = (r.x, r.y);
    let hi = (at + 15).min(n - 1);
    let mut best = (f32::MAX, at);
    for (i, q) in route.p.iter().enumerate().take(hi + 1).skip(at) {
        let d = (q.0 - pos.0).powi(2) + (q.1 - pos.1).powi(2);
        if d < best.0 {
            best = (d, i);
        }
    }
    let i = best.1;
    let t = route.tangent(i);
    let d = (pos.0 - route.p[i].0, pos.1 - route.p[i].1);
    let along = d.0 * t.0 + d.1 * t.1;
    let along = if i + 1 >= n { along } else { along.clamp(-DS, DS) };
    let lateral = t.0 * d.1 - t.1 * d.0;
    let heading = wrap_angle(r.yaw - t.1.atan2(t.0));
    (i, i as f32 * DS + along, lateral, heading)
}

/// The shared law: one control command from the driver's target speed and correction.
fn law(bot: &mut Bot, r: &Robot, target: f32, corr: f32, gyro: f32) -> Command {
    let (at, s, lat, he) = track(&bot.route, bot.at, r);
    (bot.at, bot.s, bot.lateral, bot.heading_err) = (at, s, lat, he);
    let route = &bot.route;
    let n = route.p.len();
    let (x, y) = (r.x, r.y);
    let look = LOOK0 + LOOK1 * bot.vcmd;
    let mut j = at;
    while j + 1 < n && dist(route.p[j], (x, y)) < look {
        j += 1;
    }
    let (sn, cs) = r.yaw.sin_cos();
    let (dx, dy) = (route.p[j].0 - x, route.p[j].1 - y);
    let (fx, fy) = (cs * dx + sn * dy, -sn * dx + cs * dy);
    let l2 = (fx * fx + fy * fy).max(0.04);
    let heading = fy.atan2(fx);
    let ah = heading.abs();
    let mut target = target.clamp(0.0, V_MAX);
    if s > bot.length {
        target = 0.0;
    }
    let moving = target > 0.05;
    // Turn first, then drive: no forward speed beyond a heading error of 0.7 rad.
    target *= ((TURN_FIRST - ah) / (TURN_FIRST - TURN_FREE)).clamp(0.0, 1.0);
    bot.vcmd += (target - bot.vcmd).clamp(-SLEW_DOWN * CONTROL_STEP, SLEW_UP * CONTROL_STEP);
    // A reference speed for the steering that grows with the heading error, so that the
    // robot also turns when it stands.
    let reference = bot.vcmd.max(if moving { MIN_PURSUIT_SPEED + 0.6 * ah.min(1.0) } else { 0.0 });
    let want = (reference * 2.0 * fy / l2).clamp(-MAX_PURSUIT, MAX_PURSUIT) + corr;
    bot.yaw_i = (bot.yaw_i + 3.0 * (want - gyro) * CONTROL_STEP).clamp(-0.8, 0.8);
    let angular =
        (want + 0.5 * (want - gyro) + bot.yaw_i).clamp(-MAX_TURN_COMMAND, MAX_TURN_COMMAND);
    Command { linear: bot.vcmd, angular }
}

/// The safety system, once per control step: triggers a stop where the route says so, takes
/// the commands over while it is active, measures the distance from where it was triggered,
/// and gives the way free one second after the robot came to rest.
fn protective_stop(bot: &mut Bot, r: &Robot, cmd: &mut Command) {
    let here = (r.x, r.y);
    let speed = {
        let (vx, vy) = r.velocity();
        vx.hypot(vy)
    };
    match bot.ps {
        0 => {
            if bot.ps_next < bot.stops.len() && bot.s >= bot.stops[bot.ps_next] {
                bot.ps = 1;
                bot.ps_from = here;
            }
        }
        1 => {
            let d = dist(here, bot.ps_from);
            bot.ps_dist = bot.ps_dist.max(d.min(2.0 * STOP_DISTANCE));
            if speed < REST_SPEED {
                bot.ps = 2;
                bot.ps_hold = 0;
            } else if d > STOP_DISTANCE {
                bot.ps_hit = true;
            }
        }
        _ => {
            bot.ps_hold += 1;
            if bot.ps_hold as f32 * CONTROL_STEP >= STOP_HOLD {
                bot.ps = 0;
                bot.ps_next += 1;
                bot.rest = 0;
            }
        }
    }
    if bot.ps != 0 {
        *cmd = Command::default();
        bot.vcmd = 0.0;
        bot.yaw_i = 0.0;
    }
}

fn grip_at(world: &World, i: usize, x: f32, y: f32, t: f32) -> f32 {
    world.spec(i).params.tyre.grip(&world.floor().contact(x, y, t))
}

/// Mean grip under the four wheels, their greatest wetness, and the mean grip of soft rubber
/// there.
fn under_robot(world: &World, i: usize) -> (f32, f32, f32) {
    let t = world.time() as f32;
    let r = world.robot(i);
    let tyre = &world.spec(i).params.tyre;
    let (mut g, mut w, mut soft) = (0.0, 0.0f32, 0.0);
    for k in 0..4 {
        let q = r.wheel_world(k);
        let c = world.floor().contact(q.0, q.1, t);
        g += 0.25 * tyre.grip(&c);
        soft += 0.25 * c.mu();
        w = w.max(c.wetness);
    }
    (g, w, soft)
}

/// What is true about robot `i` now, for labels and for statistics.
#[derive(Clone, Copy, Debug)]
pub struct Truth {
    /// Grip of soft rubber under the robot (mean over the four wheels), and greatest wetness.
    pub grip_soft: f32,
    pub wetness: f32,
    /// Grip of the robot's own tyres there.
    pub grip_own: f32,
    /// Effective tyre grip factor of the robot on dry and on wet floor (type times wear).
    pub tyre_dry: f32,
    pub tyre_wet: f32,
    pub payload: f32,
    pub delay_steps: usize,
}

#[allow(clippy::too_many_arguments)]
fn observe(
    world: &World,
    i: usize,
    bot: &mut Bot,
    caution: f32,
    grip_known: bool,
    extra: Extra,
    o: &mut [f32],
    pv: &mut [f32],
) {
    let r = world.robot(i);
    let spec = world.spec(i);
    let t = world.time() as f32;
    let route = &bot.route;
    let len = bot.length;
    let (sn, cs) = r.yaw.sin_cos();
    let s0 = bot.s.clamp(0.0, len);
    for (k, ds) in PREVIEW_S.iter().enumerate() {
        let (q, curv) = route.at(s0 + ds);
        let (dx, dy) = (q.0 - r.x, q.1 - r.y);
        o[k * 3] = ((cs * dx + sn * dy) / 5.0).clamp(-1.5, 1.5);
        o[k * 3 + 1] = ((-sn * dx + cs * dy) / 5.0).clamp(-1.5, 1.5);
        o[k * 3 + 2] = (curv / 2.0).clamp(-1.0, 1.0);
        let idx = (((s0 + ds).min(len) / DS).round() as usize).min(route.p.len() - 1);
        let n = route.normal(idx);
        let g = [0.0f32, 0.25, -0.25]
            .iter()
            .map(|d| grip_at(world, i, q.0 + n.0 * d, q.1 + n.1 * d, t))
            .fold(f32::MAX, f32::min);
        let gs = (2.0 * g - 1.0).clamp(-1.0, 1.0);
        o[o::GRIP + k] = if grip_known { gs } else { 0.0 };
        pv[p::GRIP_AHEAD + k] = gs;
    }
    o[o::KNOWN] = if grip_known { 1.0 } else { 0.0 };
    o[o::STOP] = if bot.ps != 0 { 1.0 } else { 0.0 };
    let dgoal = len - bot.s;
    o[o::GOAL] = (dgoal / 10.0).clamp(-1.0, 1.0);
    o[o::GOAL + 1] = dgoal.clamp(-1.0, 1.0);
    o[o::ERROR] = (bot.lateral / 0.3).clamp(-2.0, 2.0);
    o[o::ERROR + 1] = (bot.heading_err / 1.5).clamp(-2.0, 2.0);
    let (vx, vy) = r.velocity();
    bot.v_odom = vx + 0.02 * bot.noise.gaussian();
    bot.vy_odom = vy + 0.02 * bot.noise.gaussian();
    o[o::MOTION] = (bot.v_odom / 1.5).clamp(-2.0, 2.0);
    o[o::MOTION + 1] = bot.vy_odom.clamp(-2.0, 2.0);
    o[o::MOTION + 2] = (bot.gyro / 2.0).clamp(-2.0, 2.0);
    let rw = spec.params.nominal_wheel_radius;
    for k in 0..4 {
        o[o::WHEELS + k] = (r.motors[k].speed * rw / 1.5).clamp(-2.0, 2.0);
        o[o::CURRENT + k] = (r.motors[k].current / 10.0).clamp(-2.0, 2.0);
    }
    if extra.current_noise > 0.0 || extra.wheel_noise > 0.0 {
        for k in 0..4 {
            let (nw, nc) = (bot.noise.gaussian(), bot.noise.gaussian());
            o[o::WHEELS + k] = (o[o::WHEELS + k] * (1.0 + extra.wheel_noise * nw)).clamp(-2.0, 2.0);
            o[o::CURRENT + k] =
                (o[o::CURRENT + k] + extra.current_noise / 10.0 * nc).clamp(-2.0, 2.0);
        }
    }
    o[o::PREV] = bot.action[0];
    o[o::PREV + 1] = bot.action[1];
    o[o::CAUTION] = 2.0 * caution - 1.0;
    // Privileged.
    let pr = &spec.params;
    pv[p::PAYLOAD] = pr.payload.mass / 40.0;
    pv[p::PAYLOAD + 1] = pr.payload.x / 0.08;
    pv[p::PAYLOAD + 2] = pr.payload.y / 0.08;
    for (k, kind) in TyreType::ALL.iter().enumerate() {
        pv[p::TYRE + k] = if *kind == pr.tyre.kind { 1.0 } else { 0.0 };
    }
    pv[p::WEAR] = (pr.tyre.wear - 0.9) / 0.15;
    pv[p::DELAY] = spec.delay_steps as f32 / 100.0;
    pv[p::STATIC] = (pr.tyre.static_ratio - 1.1) / 0.1;
    pv[p::BATTERY] = r.battery.soc as f32;
    let (g, w, soft) = under_robot(world, i);
    pv[p::GRIP_HERE] = (2.0 * g - 1.0).clamp(-1.0, 1.0);
    pv[p::WET_HERE] = w;
    pv[p::VELOCITY] = vx / 1.5;
    pv[p::VELOCITY + 1] = vy;
    pv[p::VELOCITY + 2] = r.yaw_rate / 2.0;
    pv[p::TIME] = ((world.time() - bot.t0) as f32 / (TIME_FACTOR * len)).clamp(0.0, 1.5);
    pv[p::DRYING] = world.floor().drying_time / 600.0;
    pv[p::NEXT_STOP] =
        bot.stops.get(bot.ps_next).map_or(1.0, |at| ((at - bot.s) / 10.0).clamp(0.0, 1.0));
    // Options of phase 4.
    if let Some(at) = extra.here_at() {
        o[at] = (2.0 * soft - 1.0).clamp(-1.0, 1.0);
    }
    if let Some(at) = extra.robot_at() {
        o[at] = pr.tyre.dry * pr.tyre.wear;
        o[at + 1] = pr.tyre.wet * pr.tyre.wear;
        o[at + 2] = pr.payload.mass / 40.0;
        o[at + 3] = spec.delay_steps as f32 / 100.0;
    }
    if let Some(at) = extra.window_at() {
        let k = extra.window;
        for j in 0..k {
            let src = ((bot.hist_head + j) % k) * WINDOW_FEATURES;
            o[at + j * WINDOW_FEATURES..at + (j + 1) * WINDOW_FEATURES]
                .copy_from_slice(&bot.hist[src..src + WINDOW_FEATURES]);
        }
    }
}

/// Called after each control step of a stage with the world and what the step did.
pub type Observer<'a> = dyn FnMut(&World, &[SubInfo]) + 'a;

/// What happened in one control step to one robot of a stage.
#[derive(Clone, Copy, Debug)]
pub struct SubInfo {
    /// The command given to the robot (after the shared law and the safety system).
    pub command: Command,
    /// Protective stop: 0 none, 1 braking, 2 held at rest; where it was triggered, the
    /// longest distance from there so far, and whether the 0.70 m were passed.
    pub stop: u8,
    pub stop_from: (f32, f32),
    pub stop_distance: f32,
    pub stop_failed: bool,
    /// Position along the route of the next stop not yet passed, m.
    pub next_stop: Option<f32>,
    /// Progress along the route and distance from it (left positive), m.
    pub s: f32,
    pub lateral: f32,
    pub touched: bool,
    pub ended: bool,
}

/// One fixed trip for [`TaskEnv::stage`].
#[derive(Clone)]
pub struct Stage {
    pub hall: Hall,
    pub floor: Floor,
    pub spec: RobotSpec,
    /// Where the robot starts (its yaw is turned along the route).
    pub start: (f32, f32, f32),
    /// Corner points of the route, and the passes of the 1-2-1 smoothing.
    pub route: Vec<(f32, f32)>,
    pub passes: usize,
    /// Distances along the route, m, at which the safety system cuts in, ascending.
    pub stops: Vec<f32>,
    pub seed: u64,
    /// Robot 0 stands at rest until this world time, s (0: starts at once).
    pub hold: f32,
    /// More robots in the same world (they share one map if the driver has one). Robot 0 is the
    /// one above; these follow in order.
    pub others: Vec<StageRobot>,
}

/// A further robot of a [`Stage`].
#[derive(Clone)]
pub struct StageRobot {
    pub spec: RobotSpec,
    pub start: (f32, f32, f32),
    pub route: Vec<(f32, f32)>,
    pub passes: usize,
    pub stops: Vec<f32>,
    /// It stands at rest until this world time, s.
    pub hold: f32,
}

// --- the environment ----------------------------------------------------------------------

pub struct TaskEnv {
    config: TaskConfig,
    slots: Vec<Slot>,
    per_world: usize,
    width: usize,
    obs: Vec<f32>,
    privileged: Vec<f32>,
    final_obs: Vec<f32>,
    final_privileged: Vec<f32>,
    rewards: Vec<f32>,
    done: Vec<bool>,
    truncated: Vec<bool>,
    fresh: Vec<bool>,
    trips: Vec<Trip>,
    fixed: Option<f32>,
    #[cfg(feature = "parallel")]
    pool: Option<rayon::ThreadPool>,
}

impl TaskEnv {
    /// A single robot on a fixed stage: one hall and floor given from outside, a given route
    /// and given protective stops, no mopping and no new trip when the trip ends (the robot
    /// is then held at rest). Otherwise exactly the physics, observation and law of
    /// [`TaskEnv::new`]; `config` supplies `grip_known`, `extra` and the route smoothing
    /// is `stage.passes`. For filming and for looking at one trip.
    pub fn stage(stage: &Stage, config: TaskConfig) -> Self {
        let slot = Slot::from_stage(stage, &config);
        let config = TaskConfig { worlds: 1, robots_per_world: 1 + stage.others.len(), ..config };
        Self::from_slots(
            config,
            vec![slot],
            #[cfg(feature = "parallel")]
            None,
        )
    }

    pub fn new(config: TaskConfig) -> Self {
        let n = config.worlds;
        #[cfg(feature = "parallel")]
        let pool = (config.threads > 1)
            .then(|| rayon::ThreadPoolBuilder::new().num_threads(config.threads).build().unwrap());
        #[cfg(feature = "parallel")]
        let slots: Vec<Slot> = match &pool {
            Some(pool) => {
                use rayon::prelude::*;
                pool.install(|| (0..n).into_par_iter().map(|w| Slot::new(&config, w)).collect())
            }
            None => (0..n).map(|w| Slot::new(&config, w)).collect(),
        };
        #[cfg(not(feature = "parallel"))]
        let slots: Vec<Slot> = (0..n).map(|w| Slot::new(&config, w)).collect();
        Self::from_slots(
            config,
            slots,
            #[cfg(feature = "parallel")]
            pool,
        )
    }

    fn from_slots(
        config: TaskConfig,
        slots: Vec<Slot>,
        #[cfg(feature = "parallel")] pool: Option<rayon::ThreadPool>,
    ) -> Self {
        let per_world = config.robots_per_world;
        let n = slots.len();
        let len = n * per_world;
        let width = config.extra.width();
        let mut env = Self {
            slots,
            per_world,
            width,
            obs: vec![0.0; len * width],
            privileged: vec![0.0; len * PRIVILEGED],
            final_obs: vec![0.0; len * width],
            final_privileged: vec![0.0; len * PRIVILEGED],
            rewards: vec![0.0; len],
            done: vec![false; len],
            truncated: vec![false; len],
            fresh: vec![true; len],
            trips: Vec::with_capacity(len),
            fixed: None,
            #[cfg(feature = "parallel")]
            pool,
            config,
        };
        env.gather();
        env
    }

    /// Number of robots.
    pub fn len(&self) -> usize {
        self.slots.len() * self.per_world
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn config(&self) -> &TaskConfig {
        &self.config
    }

    pub fn worlds(&self) -> usize {
        self.slots.len()
    }

    pub fn robots_per_world(&self) -> usize {
        self.per_world
    }

    /// Width of one row of `obs()`: `OBS` unless extra options are on.
    pub fn obs_size(&self) -> usize {
        self.width
    }

    /// Observations, `len() * obs_size()`, one row per robot.
    pub fn obs(&self) -> &[f32] {
        &self.obs
    }

    /// Robots whose current row of `obs()` is the first of a new robot: at the start, and
    /// after an incident (the robot is replaced, its memory is cleared). Not set at the end
    /// of a trip without an incident.
    pub fn fresh(&self) -> &[bool] {
        &self.fresh
    }

    /// What is true about robot `i` now.
    pub fn truth(&self, i: usize) -> Truth {
        let (w, k) = (i / self.per_world, i % self.per_world);
        let world = &self.slots[w].world;
        let (g, wet, soft) = under_robot(world, k);
        let pr = &world.spec(k).params;
        Truth {
            grip_soft: soft,
            wetness: wet,
            grip_own: g,
            tyre_dry: pr.tyre.dry * pr.tyre.wear,
            tyre_wet: pr.tyre.wet * pr.tyre.wear,
            payload: pr.payload.mass,
            delay_steps: world.spec(k).delay_steps,
        }
    }

    /// What only the critic may see, `len() * PRIVILEGED`.
    pub fn privileged(&self) -> &[f32] {
        &self.privileged
    }

    /// Reward of the last step, one per robot.
    pub fn rewards(&self) -> &[f32] {
        &self.rewards
    }

    /// Whether the robot's trip ended in the last step (finished or incident). Its
    /// observation in `obs()` is then already that of the new trip.
    pub fn done(&self) -> &[bool] {
        &self.done
    }

    /// Whether the trip ended by running out of time: not a real end, bootstrap from
    /// `final_obs` and `final_privileged`. Always also `done`.
    pub fn truncated(&self) -> &[bool] {
        &self.truncated
    }

    /// The observation at the end of the trip of robot `i`; valid where `done()[i]`.
    pub fn final_obs(&self, i: usize) -> &[f32] {
        &self.final_obs[i * self.width..(i + 1) * self.width]
    }

    pub fn final_privileged(&self, i: usize) -> &[f32] {
        &self.final_privileged[i * PRIVILEGED..(i + 1) * PRIVILEGED]
    }

    /// The trips that ended in the last step, in the order of robots.
    pub fn trips(&self) -> &[Trip] {
        &self.trips
    }

    /// Fix the caution knob of every robot (for evaluation), or draw it for every trip.
    pub fn set_caution(&mut self, c: Option<f32>) {
        self.fixed = c;
        for s in &mut self.slots {
            s.set_caution(c);
        }
        for (w, s) in self.slots.iter().enumerate() {
            let n = self.per_world;
            for i in 0..n {
                self.obs[(w * n + i) * self.width + o::CAUTION] =
                    s.obs[i * self.width + o::CAUTION];
            }
        }
    }

    /// Simulated time of the first world, s (all worlds run in step).
    pub fn time(&self) -> f64 {
        self.slots.first().map_or(0.0, |s| s.world.time())
    }

    /// The world of robot `i`, and its index inside it.
    pub fn world_of(&self, i: usize) -> (&World, usize) {
        (&self.slots[i / self.per_world].world, i % self.per_world)
    }

    pub fn view(&self, i: usize) -> View<'_> {
        let (w, k) = (i / self.per_world, i % self.per_world);
        let slot = &self.slots[w];
        let bot = &slot.bots[k];
        let r = slot.world.robot(k);
        let rw = slot.world.spec(k).params.nominal_wheel_radius;
        View {
            route: &bot.route,
            trip_id: bot.trip_id,
            robot: i,
            at: bot.at,
            s: bot.s,
            length: bot.length,
            lateral: bot.lateral,
            heading_err: bot.heading_err,
            x: r.x,
            y: r.y,
            yaw: r.yaw,
            v: bot.v_odom,
            vy: bot.vy_odom,
            yaw_rate: bot.gyro,
            vcmd: bot.vcmd,
            wheel_speed: std::array::from_fn(|j| r.motors[j].speed * rw),
            current: std::array::from_fn(|j| r.motors[j].current),
            elapsed: (slot.world.time() - bot.t0) as f32,
            time_limit: TIME_FACTOR * bot.length,
            prev_action: bot.action,
        }
    }

    /// The true grip under robot `i`'s tyres, for drivers that are given it.
    pub fn oracle(&self, i: usize) -> Oracle<'_> {
        let (w, k) = (i / self.per_world, i % self.per_world);
        let slot = &self.slots[w];
        Oracle {
            floor: slot.world.floor(),
            tyre: &slot.world.spec(k).params.tyre,
            time: slot.world.time() as f32,
        }
    }

    /// Mopped stretches of world `w` that are still wet (for statistics and viewers).
    pub fn mops(&self, w: usize) -> &[crate::mop::Mop] {
        &self.slots[w].mops.recent
    }

    /// The announcement interface (phase 6): the stretches of world `w` that were mopped, as
    /// what whoever mops can tell: when and where, nothing about the surface or the grip.
    /// Stretches mopped before the start of the run (time before zero) are included while
    /// they are still wet.
    pub fn mop_events(&self, w: usize) -> Vec<MopEvent> {
        self.slots[w]
            .mops
            .recent
            .iter()
            .map(|m| MopEvent { time: m.time, x0: m.x0, y0: m.y0, x1: m.x1, y1: m.y1 })
            .collect()
    }

    /// As [`TaskEnv::step`] for an environment made by [`TaskEnv::stage`], calling `observer`
    /// after each of the five control steps with the world and one [`SubInfo`] per robot.
    pub fn step_observed(&mut self, actions: &[f32], mut observer: impl FnMut(&World, &[SubInfo])) {
        assert_eq!(self.slots.len(), 1, "step_observed needs a stage");
        assert_eq!(actions.len(), self.len() * ACTIONS, "two actions per robot");
        self.slots[0].step_with(actions, Some(&mut observer));
        self.gather();
    }

    /// One 10 Hz step; `actions` has `len() * ACTIONS` numbers in [-1, 1]: target speed
    /// (mapped to 0 .. 1.5 m/s) and correction of the turn rate (+-0.6 rad/s).
    pub fn step(&mut self, actions: &[f32]) {
        assert_eq!(actions.len(), self.len() * ACTIONS, "two actions per robot");
        let chunk = self.per_world * ACTIONS;
        #[cfg(feature = "parallel")]
        if let Some(pool) = &self.pool {
            use rayon::prelude::*;
            let slots = &mut self.slots;
            pool.install(|| {
                slots.par_iter_mut().zip(actions.par_chunks(chunk)).for_each(|(s, a)| s.step(a));
            });
            self.gather();
            return;
        }
        for (s, a) in self.slots.iter_mut().zip(actions.chunks(chunk)) {
            s.step(a);
        }
        self.gather();
    }

    fn gather(&mut self) {
        let n = self.per_world;
        let width = self.width;
        self.trips.clear();
        for (w, s) in self.slots.iter().enumerate() {
            self.fresh[w * n..(w + 1) * n].copy_from_slice(&s.fresh);
            self.obs[w * n * width..(w + 1) * n * width].copy_from_slice(&s.obs);
            self.privileged[w * n * PRIVILEGED..(w + 1) * n * PRIVILEGED]
                .copy_from_slice(&s.privileged);
            self.rewards[w * n..(w + 1) * n].copy_from_slice(&s.rewards);
            self.done[w * n..(w + 1) * n].copy_from_slice(&s.done);
            self.truncated[w * n..(w + 1) * n].copy_from_slice(&s.truncated);
            for (k, &d) in s.done.iter().enumerate() {
                if d {
                    let i = w * n + k;
                    self.final_obs[i * width..(i + 1) * width]
                        .copy_from_slice(&s.final_obs[k * width..(k + 1) * width]);
                    self.final_privileged[i * PRIVILEGED..(i + 1) * PRIVILEGED]
                        .copy_from_slice(&s.final_privileged[k * PRIVILEGED..(k + 1) * PRIVILEGED]);
                }
            }
            for t in &s.trips {
                let mut t = *t;
                t.robot += w * n;
                self.trips.push(t);
            }
        }
    }
}

#[cfg(test)]
#[path = "env_tests.rs"]
mod tests;
