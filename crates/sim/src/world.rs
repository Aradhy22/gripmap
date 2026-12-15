//! One world: a hall, a floor of its own, and robots that drive and collide.
//! [`Worlds`] runs many of them side by side.
//!
//! A world is deterministic: its state after any number of steps depends only
//! on its configuration and the commands it was given, not on threads, time or
//! the order other worlds run in.

use std::sync::Arc;

use crate::battery::BatteryState;
use crate::contact::{Body2, ContactParams, Response, manifold, respond};
use crate::drive::{Command, WheelSpeedController};
use crate::floor::Floor;
use crate::hall::{Hall, ObstacleId, ROBOT_RADIUS};
use crate::rng::Rng;
use crate::robot::{Robot, Wrench};
use crate::sensors::{Imu, ImuReading};
use crate::variety::{self, RobotSpec, Split};
use crate::{CONTROL_STEP, MAX_STEP, SUBSTEPS};
use std::time::Instant;

/// Command delay is kept for this many physics steps.
const RING: usize = 128;
/// Minimum gap between robots at the start, m.
const START_GAP: f32 = 0.5;
/// Minimum gap between a robot and solids or walls at the start, m.
const START_CLEARANCE: f32 = 0.2;

#[derive(Clone, Debug)]
pub struct WorldConfig {
    pub robots: usize,
    /// The world seed (see [`variety::world_seed`]).
    pub seed: u64,
    pub split: Split,
    /// A fixed hall; `None` draws a training hall from the seed.
    pub hall: Option<Hall>,
    /// Robots hit each other. With `false` they pass through each other but
    /// still hit solids and walls: for training on slippery floors, where
    /// several robots share a floor without having to learn about traffic.
    pub robot_contacts: bool,
    /// Puddles: `Floor::random` pours some at time zero and spills happen during the
    /// run. `false` gives a dry floor, for tasks that make their own wet places.
    pub puddles: bool,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            robots: 40,
            seed: 0,
            split: Split::Train,
            hall: None,
            robot_contacts: true,
            puddles: true,
        }
    }
}

/// What a robot touched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Other {
    Robot(usize),
    Solid(usize),
    Wall(usize),
}

/// One contact during the last control step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactInfo {
    pub robot: usize,
    pub other: Other,
    /// Largest total normal force in any physics step of the control step, N.
    pub peak_force: f32,
    /// Deepest penetration, m.
    pub depth: f32,
    /// Normal impulse in the control step, N s: the time integral of the
    /// normal force. Friction is limited by mu times this.
    pub impulse: f32,
}

/// Why a world could not be made.
#[derive(Clone, Debug, PartialEq)]
pub enum WorldError {
    /// Only `placed` of the `requested` robots found a free place with the
    /// required gaps. The default 24 x 16 m hall takes about 100 robots.
    CannotPlace { requested: usize, placed: usize },
    /// A robot given a pose overlaps another robot or a solid by more than
    /// [`MAX_START_OVERLAP`].
    Overlap { robot: usize, other: Other, depth: f32 },
    /// Command delay beyond what the ring holds.
    DelayTooLong { robot: usize, steps: usize, max: usize },
    /// Not one pose per robot.
    PoseCount { poses: usize, robots: usize },
}

impl std::fmt::Display for WorldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CannotPlace { requested, placed } => write!(
                f,
                "cannot place {requested} robots in the hall: only {placed} fit with 0.5 m \
                 between robots and 0.2 m to the solids"
            ),
            Self::Overlap { robot, other, depth } => write!(
                f,
                "robot {robot} starts {:.1} cm inside {other:?}; more than {:.0} cm is refused",
                depth * 100.0,
                MAX_START_OVERLAP * 100.0
            ),
            Self::DelayTooLong { robot, steps, max } => {
                write!(f, "robot {robot}: command delay of {steps} steps, at most {max} fit")
            }
            Self::PoseCount { poses, robots } => {
                write!(f, "{poses} poses for {robots} robots")
            }
        }
    }
}

impl std::error::Error for WorldError {}

/// Deepest overlap, m, with which a given start pose is accepted.
pub const MAX_START_OVERLAP: f32 = 0.05;

/// One spill: when, where and how big.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spill {
    pub time: f64,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
}

/// What [`World::reset`] goes back to.
struct Initial {
    poses: Vec<(f32, f32, f32)>,
    place_rng: Rng,
    /// The floor as given to `from_parts`, shared until the world's own floor
    /// is first changed. `None` for worlds made by `new`: their floor is drawn
    /// again from the seed.
    floor: Option<Arc<Floor>>,
}

pub struct World {
    config: WorldConfig,
    hall: Hall,
    floor: Arc<Floor>,
    initial: Initial,
    spills: Vec<Spill>,
    pub contact: ContactParams,
    /// Whether robots hit each other (see [`WorldConfig::robot_contacts`]);
    /// kept by [`World::reset`].
    pub robot_contacts: bool,
    robots: Vec<Robot>,
    specs: Vec<RobotSpec>,
    controllers: Vec<WheelSpeedController>,
    imu_rngs: Vec<Rng>,
    ring: Vec<Command>,
    delays: Vec<usize>,
    step_index: u64,
    place_rng: Rng,
    spill_rng: Rng,
    next_spill: f64,
    // Scratch, reused every step.
    bodies: Vec<Body2>,
    active: Vec<bool>,
    force: Vec<(f32, f32)>,
    moment: Vec<f32>,
    pairs: Vec<(u16, u16)>,
    solid_pairs: Vec<(u16, ObstacleId)>,
    near: Vec<ObstacleId>,
    contacts: Vec<ContactInfo>,
    audit: bool,
    missed: usize,
    profile: bool,
    timing: Timing,
}

/// Time spent in parts of [`World::step`], measured when profiling is on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    /// Broad phase and contact forces, ns.
    pub contact_ns: u64,
    /// Floor lookups for the wheels, ns.
    pub floor_ns: u64,
}

impl World {
    /// Panics with the [`WorldError`] message if the world cannot be made; see
    /// [`World::try_new`].
    pub fn new(config: WorldConfig) -> Self {
        Self::try_new(config).unwrap_or_else(|e| panic!("{e}"))
    }

    /// A world from its configuration. Fails if the robots do not fit: the
    /// default hall takes about 100 robots at 0.5 m apart (it depends on the
    /// hall; the error says how many fitted).
    pub fn try_new(config: WorldConfig) -> Result<Self, WorldError> {
        let hall =
            config.hall.clone().unwrap_or_else(|| Hall::random(variety::hall_seed(config.seed)));
        let floor = variety::make_floor_with(hall.size, config.seed, config.split, config.puddles);
        let specs =
            (0..config.robots).map(|i| variety::robot_spec(config.seed, i, config.split)).collect();
        Self::build(config, hall, floor, specs, None, false)
    }

    /// Panics like [`World::new`]; see [`World::try_from_parts`].
    pub fn from_parts(
        hall: Hall,
        floor: Floor,
        specs: Vec<RobotSpec>,
        poses: Option<Vec<(f32, f32, f32)>>,
        seed: u64,
    ) -> Self {
        Self::try_from_parts(hall, floor, specs, poses, seed).unwrap_or_else(|e| panic!("{e}"))
    }

    /// A world from given parts, for experiments: robots are placed at random
    /// free poses unless `poses` says where. Given poses that overlap another
    /// robot or a solid by more than [`MAX_START_OVERLAP`] are refused, since
    /// the contact force would throw the robots apart.
    pub fn try_from_parts(
        hall: Hall,
        floor: Floor,
        specs: Vec<RobotSpec>,
        poses: Option<Vec<(f32, f32, f32)>>,
        seed: u64,
    ) -> Result<Self, WorldError> {
        let config = WorldConfig {
            robots: specs.len(),
            seed,
            split: Split::Train,
            hall: Some(hall.clone()),
            robot_contacts: true,
            puddles: true,
        };
        Self::build(config, hall, floor, specs, poses, true)
    }

    fn build(
        config: WorldConfig,
        hall: Hall,
        floor: Floor,
        specs: Vec<RobotSpec>,
        poses: Option<Vec<(f32, f32, f32)>>,
        keep_floor: bool,
    ) -> Result<Self, WorldError> {
        let n = config.robots;
        for (robot, s) in specs.iter().enumerate() {
            if s.delay_steps >= RING {
                return Err(WorldError::DelayTooLong {
                    robot,
                    steps: s.delay_steps,
                    max: RING - 1,
                });
            }
        }
        if let Some(p) = &poses
            && p.len() != n
        {
            return Err(WorldError::PoseCount { poses: p.len(), robots: n });
        }
        let floor = Arc::new(floor);
        let mut world = Self {
            place_rng: Rng::new(variety::place_seed(config.seed)),
            spill_rng: Rng::new(0),
            next_spill: 0.0,
            spills: Vec::new(),
            hall,
            initial: Initial {
                poses: Vec::new(),
                place_rng: Rng::new(0),
                floor: keep_floor.then(|| floor.clone()),
            },
            floor,
            contact: ContactParams::default(),
            robot_contacts: config.robot_contacts,
            robots: Vec::with_capacity(n),
            controllers: Vec::new(),
            imu_rngs: Vec::new(),
            ring: vec![Command::default(); n * RING],
            delays: specs.iter().map(|s| s.delay_steps).collect(),
            step_index: 0,
            bodies: Vec::with_capacity(n),
            active: vec![false; n],
            force: vec![(0.0, 0.0); n],
            moment: vec![0.0; n],
            pairs: Vec::new(),
            solid_pairs: Vec::new(),
            near: Vec::new(),
            contacts: Vec::new(),
            audit: false,
            missed: 0,
            profile: false,
            timing: Timing::default(),
            specs,
            config,
        };
        match poses {
            Some(poses) => {
                world.initial.poses = poses;
                world.start();
                world.check_overlaps()?;
            }
            None => {
                for i in 0..n {
                    let Some(pose) = world.free_pose(i) else {
                        return Err(WorldError::CannotPlace { requested: n, placed: i });
                    };
                    world.initial.poses.push(pose);
                    world.robots.push(Self::make_robot(&world.specs[i], pose));
                }
                world.start();
            }
        }
        world.initial.place_rng = world.place_rng.clone();
        Ok(world)
    }

    /// Everything that depends on the initial poses and the seed, so that
    /// [`World::reset`] can do it again.
    fn start(&mut self) {
        let n = self.specs.len();
        let seed = self.config.seed;
        self.robots =
            (0..n).map(|i| Self::make_robot(&self.specs[i], self.initial.poses[i])).collect();
        self.controllers = vec![WheelSpeedController::default(); n];
        self.imu_rngs = (0..n).map(|i| Rng::new(variety::robot_seed(seed, i) ^ 0x1313)).collect();
        self.ring.fill(Command::default());
        self.step_index = 0;
        self.spill_rng = Rng::new(variety::spill_seed(seed));
        self.next_spill =
            self.spill_rng.range(variety::SPILL_INTERVAL.0, variety::SPILL_INTERVAL.1) as f64;
        if !self.config.puddles {
            self.next_spill = f64::INFINITY;
        }
        self.spills.clear();
        self.contacts.clear();
        self.missed = 0;
        self.timing = Timing::default();
        self.bodies = self.robots.iter().map(Body2::of_robot).collect();
    }

    /// Refuse start poses that overlap by more than [`MAX_START_OVERLAP`].
    fn check_overlaps(&self) -> Result<(), WorldError> {
        let bodies: Vec<Body2> = self.robots.iter().map(Body2::of_robot).collect();
        let deepest = |m: Option<crate::contact::Manifold>| {
            m.map_or(0.0, |m| m.depth[..m.count].iter().copied().fold(0.0, f32::max))
        };
        let mut near = Vec::new();
        for (i, a) in bodies.iter().enumerate() {
            for (j, b) in bodies.iter().enumerate().skip(i + 1) {
                let depth = deepest(manifold(a, b));
                if depth > MAX_START_OVERLAP {
                    return Err(WorldError::Overlap { robot: i, other: Other::Robot(j), depth });
                }
            }
            let r = ROBOT_RADIUS;
            self.hall.query(a.x - r, a.y - r, a.x + r, a.y + r, &mut near);
            for &id in &near {
                let depth = deepest(manifold(a, &Body2::fixed(&self.hall.obstacle(id))));
                if depth > MAX_START_OVERLAP {
                    let other = if self.hall.is_wall(id) {
                        Other::Wall(id as usize - self.hall.solids.len())
                    } else {
                        Other::Solid(id as usize)
                    };
                    return Err(WorldError::Overlap { robot: i, other, depth });
                }
            }
        }
        Ok(())
    }

    fn make_robot(spec: &RobotSpec, (x, y, yaw): (f32, f32, f32)) -> Robot {
        let mut robot = Robot::new(spec.params.clone(), x, y, yaw);
        robot.battery = BatteryState::new(&spec.params.battery, spec.charge);
        robot
    }

    /// A random pose clear of solids and of the other robots placed so far.
    fn free_pose(&mut self, index: usize) -> Option<(f32, f32, f32)> {
        let gap = 2.0 * ROBOT_RADIUS + START_GAP;
        for _ in 0..20_000 {
            let pose = self.hall.random_free_pose(&mut self.place_rng, START_CLEARANCE);
            let others = self.robots.iter().enumerate().filter(|(j, _)| *j != index);
            if others.into_iter().all(|(_, r)| (r.x - pose.0).hypot(r.y - pose.1) >= gap) {
                return Some(pose);
            }
        }
        None
    }

    pub fn robots(&self) -> &[Robot] {
        &self.robots
    }

    pub fn robot(&self, i: usize) -> &Robot {
        &self.robots[i]
    }

    /// For experiments: set a robot's pose or velocity directly.
    pub fn robot_mut(&mut self, i: usize) -> &mut Robot {
        &mut self.robots[i]
    }

    pub fn spec(&self, i: usize) -> &RobotSpec {
        &self.specs[i]
    }

    pub fn hall(&self) -> &Hall {
        &self.hall
    }

    pub fn floor(&self) -> &Floor {
        &self.floor
    }

    /// The floor, for experiments. The first change copies it if it is still
    /// shared with the copy that [`World::reset`] goes back to.
    pub fn floor_mut(&mut self) -> &mut Floor {
        Arc::make_mut(&mut self.floor)
    }

    /// The spills so far, in order.
    pub fn spills(&self) -> &[Spill] {
        &self.spills
    }

    pub fn config(&self) -> &WorldConfig {
        &self.config
    }

    /// Simulated time, s.
    pub fn time(&self) -> f64 {
        self.step_index as f64 * MAX_STEP as f64
    }

    /// Contacts of the last control step.
    pub fn contacts(&self) -> &[ContactInfo] {
        &self.contacts
    }

    /// Count (in every physics step) overlaps that the broad phase had not
    /// listed. Always zero if the broad phase is right; for tests.
    pub fn set_audit(&mut self, on: bool) {
        self.audit = on;
    }

    /// Time the contact handling and the floor lookups (costs a few percent).
    pub fn set_profile(&mut self, on: bool) {
        self.profile = on;
    }

    pub fn timing(&self) -> Timing {
        self.timing
    }

    pub fn missed_contacts(&self) -> usize {
        self.missed
    }

    /// IMU reading of one robot, with that robot's own noise stream.
    pub fn imu_reading(&mut self, i: usize) -> ImuReading {
        let imu: &Imu = &self.specs[i].imu;
        imu.read(&self.robots[i], &mut self.imu_rngs[i])
    }

    /// Put one robot back at a new random free pose, at rest, with a fresh
    /// battery state, motors and controller. The rest of the world is untouched.
    pub fn reset_robot(&mut self, i: usize) {
        let pose = self.free_pose(i).unwrap_or_else(|| {
            panic!("{}", WorldError::CannotPlace { requested: self.robots.len(), placed: i })
        });
        self.robots[i] = Self::make_robot(&self.specs[i], pose);
        self.controllers[i] = WheelSpeedController::default();
        self.ring[i * RING..(i + 1) * RING].fill(Command::default());
    }

    /// Put the whole world back to the state it was made in: same robots at
    /// the same poses, the same floor (before any spill or change), the same
    /// spill schedule, time zero. The contact settings, audit and profile
    /// flags stay as they were set. A run after `reset` equals the first run.
    pub fn reset(&mut self) {
        self.floor = match &self.initial.floor {
            Some(floor) => floor.clone(),
            None => Arc::new(variety::make_floor_with(
                self.hall.size,
                self.config.seed,
                self.config.split,
                self.config.puddles,
            )),
        };
        self.place_rng = self.initial.place_rng.clone();
        self.start();
    }

    /// One control step for every robot: `commands[i]` for robot `i`.
    pub fn step(&mut self, commands: &[Command]) {
        let n = self.robots.len();
        assert_eq!(commands.len(), n, "one command per robot");
        let now = self.time();
        while now >= self.next_spill {
            self.spill(now as f32);
        }
        let t = self.profile.then(Instant::now);
        self.broad_phase();
        if let Some(t) = t {
            self.timing.contact_ns += t.elapsed().as_nanos() as u64;
        }
        self.contacts.clear();
        let dt = MAX_STEP;
        for _ in 0..SUBSTEPS {
            let time = self.time() as f32;
            let pos = self.step_index as usize % RING;
            if self.audit {
                self.audit_broad_phase();
            }
            let t = self.profile.then(Instant::now);
            self.compute_wrenches(dt);
            if let Some(t) = t {
                self.timing.contact_ns += t.elapsed().as_nanos() as u64;
            }
            for i in 0..n {
                let ring = &mut self.ring[i * RING..(i + 1) * RING];
                ring[pos] = commands[i];
                let delay = self.delays[i];
                let command = ring[(pos + RING - delay) % RING];
                let robot = &mut self.robots[i];
                let currents = self.controllers[i].update(robot, command, dt);
                // Near something: pass its force and moment, zero or not (the
                // robot treats an all-zero wrench as none).
                let wrench = if self.active[i] {
                    // A force fixed in the world, held in the body frame of
                    // the middle of the step.
                    let (s, c) = (robot.yaw + 0.5 * robot.yaw_rate * dt).sin_cos();
                    let (fx, fy) = self.force[i];
                    Wrench {
                        force: (c * fx + s * fy, -s * fx + c * fy),
                        moment: self.moment[i],
                        height: self.contact.bumper_height,
                    }
                } else {
                    Wrench::NONE
                };
                let floor_contacts = if self.profile {
                    let t = Instant::now();
                    let c = robot.floor_contacts(&self.floor, time);
                    self.timing.floor_ns += t.elapsed().as_nanos() as u64;
                    c
                } else {
                    robot.floor_contacts(&self.floor, time)
                };
                robot.step_with_contacts(currents, floor_contacts, dt, wrench);
            }
            self.step_index += 1;
        }
    }

    fn spill(&mut self, now: f32) {
        let r = &mut self.spill_rng;
        let radius = r.range(variety::SPILL_RADIUS.0, variety::SPILL_RADIUS.1);
        let (hw, hh) = (self.hall.size.0 / 2.0, self.hall.size.1 / 2.0);
        for _ in 0..1000 {
            let (x, y) = (r.range(-hw, hw), r.range(-hh, hh));
            if self.hall.clearance(x, y) > 0.0 {
                Arc::make_mut(&mut self.floor).spill(x, y, radius, now);
                self.spills.push(Spill { time: now as f64, x, y, radius });
                break;
            }
        }
        self.next_spill += r.range(variety::SPILL_INTERVAL.0, variety::SPILL_INTERVAL.1) as f64;
    }

    /// Pairs and robot-obstacle candidates for the whole control step: those
    /// whose circles, grown by what a robot can cover in a control step, meet.
    fn broad_phase(&mut self) {
        let n = self.robots.len();
        self.pairs.clear();
        self.solid_pairs.clear();
        self.active.fill(false);
        let reach = |r: &Robot| {
            let (vx, vy) = r.com_velocity();
            // Speed now, plus what a collision can add within one control step.
            ROBOT_RADIUS + CONTROL_STEP * (vx.hypot(vy) + 0.5 * r.yaw_rate.abs() + 2.0) + 0.02
        };
        for i in 0..n {
            let (ri, ei) = (&self.robots[i], reach(&self.robots[i]));
            for j in if self.robot_contacts { i + 1..n } else { n..n } {
                let rj = &self.robots[j];
                let reach_sum = ei + reach(rj);
                let (dx, dy) = (ri.x - rj.x, ri.y - rj.y);
                if dx * dx + dy * dy < reach_sum * reach_sum {
                    self.pairs.push((i as u16, j as u16));
                    self.active[i] = true;
                    self.active[j] = true;
                }
            }
            let (x, y) = (ri.x, ri.y);
            self.hall.query(x - ei, y - ei, x + ei, y + ei, &mut self.near);
            for &id in &self.near {
                if self.hall.obstacle(id).distance(x, y) < ei {
                    self.solid_pairs.push((i as u16, id));
                    self.active[i] = true;
                }
            }
        }
    }

    fn audit_broad_phase(&mut self) {
        use crate::contact::manifold;
        let n = self.robots.len();
        let bodies: Vec<Body2> = self.robots.iter().map(Body2::of_robot).collect();
        for i in 0..n {
            for j in if self.robot_contacts { i + 1..n } else { n..n } {
                if manifold(&bodies[i], &bodies[j]).is_some()
                    && self.pairs.binary_search(&(i as u16, j as u16)).is_err()
                {
                    self.missed += 1;
                }
            }
            for id in 0..self.hall.obstacle_count() {
                let solid = Body2::fixed(&self.hall.obstacle(id));
                if manifold(&bodies[i], &solid).is_some()
                    && self.solid_pairs.binary_search(&(i as u16, id)).is_err()
                {
                    self.missed += 1;
                }
            }
        }
    }

    /// Contact forces from the state at the start of the physics step, in a
    /// fixed order: robot pairs by index, then robots against obstacles.
    fn compute_wrenches(&mut self, dt: f32) {
        if self.pairs.is_empty() && self.solid_pairs.is_empty() {
            return;
        }
        for (i, r) in self.robots.iter().enumerate() {
            if self.active[i] {
                self.bodies[i] = Body2::of_robot(r);
            }
        }
        self.force.fill((0.0, 0.0));
        self.moment.fill(0.0);
        for k in 0..self.pairs.len() {
            let (i, j) = (self.pairs[k].0 as usize, self.pairs[k].1 as usize);
            let Some(r) = respond(&self.bodies[i], &self.bodies[j], &self.contact, dt) else {
                continue;
            };
            self.force[j].0 += r.force_on_b.0;
            self.force[j].1 += r.force_on_b.1;
            self.force[i].0 -= r.force_on_b.0;
            self.force[i].1 -= r.force_on_b.1;
            self.moment[i] += r.moment_a;
            self.moment[j] += r.moment_b;
            self.record(i, Other::Robot(j), &r, dt);
        }
        for k in 0..self.solid_pairs.len() {
            let (i, id) = (self.solid_pairs[k].0 as usize, self.solid_pairs[k].1);
            let solid = Body2::fixed(&self.hall.obstacle(id));
            let Some(r) = respond(&self.bodies[i], &solid, &self.contact, dt) else { continue };
            self.force[i].0 -= r.force_on_b.0;
            self.force[i].1 -= r.force_on_b.1;
            self.moment[i] += r.moment_a;
            let other = if self.hall.is_wall(id) {
                Other::Wall(id as usize - self.hall.solids.len())
            } else {
                Other::Solid(id as usize)
            };
            self.record(i, other, &r, dt);
        }
    }

    fn record(&mut self, robot: usize, other: Other, r: &Response, dt: f32) {
        let impulse = r.normal_force * dt;
        match self.contacts.iter_mut().find(|c| c.robot == robot && c.other == other) {
            Some(c) => {
                c.peak_force = c.peak_force.max(r.normal_force);
                c.depth = c.depth.max(r.depth);
                c.impulse += impulse;
            }
            None => self.contacts.push(ContactInfo {
                robot,
                other,
                peak_force: r.normal_force,
                depth: r.depth,
                impulse,
            }),
        }
    }
}

/// Many worlds, stepped side by side on a thread pool.
pub struct Worlds {
    worlds: Vec<World>,
    robots: usize,
    #[cfg(feature = "parallel")]
    pool: Option<rayon::ThreadPool>,
}

impl Worlds {
    /// `threads` of 0 or 1 run on the calling thread. Without the `parallel`
    /// feature everything does.
    pub fn new(configs: Vec<WorldConfig>, threads: usize) -> Self {
        #[cfg(feature = "parallel")]
        let pool = (threads > 1)
            .then(|| rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap());
        #[cfg(not(feature = "parallel"))]
        let _ = threads;
        #[cfg(feature = "parallel")]
        let worlds: Vec<World> = match &pool {
            Some(pool) => {
                use rayon::prelude::*;
                pool.install(|| configs.into_par_iter().map(World::new).collect())
            }
            None => configs.into_iter().map(World::new).collect(),
        };
        #[cfg(not(feature = "parallel"))]
        let worlds: Vec<World> = configs.into_iter().map(World::new).collect();
        let robots = worlds.iter().map(|w: &World| w.robots.len()).sum();
        Self {
            worlds,
            robots,
            #[cfg(feature = "parallel")]
            pool,
        }
    }

    /// `count` worlds of `robots` robots each, with the seeds of
    /// [`variety::world_seed`] for `base` and the split.
    pub fn training(count: usize, robots: usize, base: u64, split: Split, threads: usize) -> Self {
        let configs = (0..count as u64)
            .map(|i| WorldConfig {
                robots,
                seed: variety::world_seed(base, split, i),
                split,
                hall: None,
                robot_contacts: true,
                puddles: true,
            })
            .collect();
        Self::new(configs, threads)
    }

    pub fn worlds(&self) -> &[World] {
        &self.worlds
    }

    pub fn worlds_mut(&mut self) -> &mut [World] {
        &mut self.worlds
    }

    /// Total number of robots; `commands` of [`Worlds::step`] has this length.
    pub fn robot_count(&self) -> usize {
        self.robots
    }

    /// One control step of every world. `commands` lists the robots of world 0,
    /// then of world 1, and so on.
    pub fn step(&mut self, commands: &[Command]) {
        assert_eq!(commands.len(), self.robots);
        let mut chunks = Vec::with_capacity(self.worlds.len());
        let mut rest = commands;
        for w in &self.worlds {
            let (head, tail) = rest.split_at(w.robots.len());
            chunks.push(head);
            rest = tail;
        }
        #[cfg(feature = "parallel")]
        if let Some(pool) = &self.pool {
            use rayon::prelude::*;
            let worlds = &mut self.worlds;
            pool.install(|| {
                worlds.par_iter_mut().zip(chunks).for_each(|(w, c)| w.step(c));
            });
            return;
        }
        for (w, c) in self.worlds.iter_mut().zip(chunks) {
            w.step(c);
        }
    }
}

/// Commands that change every 0.5 to 2 s, for driving robots about at random:
/// forward mostly, turning either way. Each robot has its own stream, so the
/// commands do not depend on how worlds are split over threads.
#[derive(Clone, Debug)]
pub struct RandomDriver {
    rngs: Vec<Rng>,
    left: Vec<u32>,
    commands: Vec<Command>,
}

impl RandomDriver {
    pub fn new(seed: u64, robots: usize) -> Self {
        Self {
            rngs: (0..robots)
                .map(|i| Rng::new(variety::mix(seed ^ variety::mix(i as u64))))
                .collect(),
            left: vec![0; robots],
            commands: vec![Command::default(); robots],
        }
    }

    /// The commands for the next control step.
    pub fn commands(&mut self) -> &[Command] {
        for i in 0..self.commands.len() {
            if self.left[i] == 0 {
                let r = &mut self.rngs[i];
                self.commands[i] =
                    Command { linear: r.range(-0.3, 1.5), angular: r.range(-1.2, 1.2) };
                // 0.5 to 2 s in control steps.
                self.left[i] = 25 + (r.next_u64() % 76) as u32;
            }
            self.left[i] -= 1;
        }
        &self.commands
    }
}
