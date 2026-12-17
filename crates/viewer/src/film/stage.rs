//! The fixed stage of docs/FILM.md: the approved warehouse with one mopped stretch across the
//! main aisle, one route down the aisle and round a corner, and a protective stop at a given
//! place. Every driver gets the same floor, robot, start and stop. The physics, the
//! observation, the pursuit law and the safety system are those of the task (`TaskEnv::stage`).

use std::path::{Path, PathBuf};

use gripmap_sim::{
    CONTROL_STEP, Floor, Surface, TyreType, rng::Rng, sensors::Imu, variety::RobotSpec,
};
use gripmap_task::model::{MappedDriver, Model, SensedDriver};
use gripmap_task::policy::PolicyDriver;
use gripmap_task::rules::{A_PARAMS, BlindRules, Params};
use gripmap_task::shared_map::Groups;
use gripmap_task::{ACTIONS, Driver, Extra, Stage, StageRobot, SubInfo, TaskConfig, TaskEnv, Trip};

use crate::layout::{self, Layout};

/// Start pose of the robot on the stage (the same as the demo's), and the route: down the
/// aisle, then a left turn at the end of the polished strip.
pub const START: (f32, f32) = (-7.0, -0.5);
pub const ROUTE: [(f32, f32); 3] = [(-7.0, -0.5), (7.0, -0.5), (7.0, 1.7)];
/// Smoothing passes of the route (the task draws 0 to 2).
pub const PASSES: usize = 2;
/// The mopped stretch: along x, across the whole aisle.
pub const WET_X: (f32, f32) = (0.0, 3.2);
pub const WET_Y: (f32, f32) = (-2.3, 2.3);
/// Seconds a mop takes to dry (long, so that the stretch stays wet through a clip).
pub const DRYING: f32 = 400.0;
/// Distance along the route of the stretch's start, m.
pub fn wet_s() -> f32 {
    WET_X.0 - START.0
}

pub const AGE: f32 = 0.0;
/// Where the newcomer of a pair starts.
pub const NEWCOMER_X: f32 = -10.5;
pub const PAYLOAD: f32 = 20.0;
pub const TYRE: TyreType = TyreType::SoftRubber;

/// Where the safety system cuts in, as a distance into the wet stretch, m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    /// Stretch wet or dry (dry: the same stage without the mop).
    pub wet: bool,
    /// Seconds since the stretch was mopped.
    pub age: f32,
    pub tyre: TyreType,
    /// Distance along the route of the stop, m (none: no person).
    pub stop_s: Option<f32>,
    /// Where the route starts along the aisle (the demo's -7 m by default).
    pub start_x: f32,
    /// Payload on the deck, kg.
    pub payload: f32,
    /// Two robots in the hall (shot 12): see [`Pair`].
    pub pair: Option<Pair>,
}

/// Robot 0, the scout, drives from the plan's start and may have the person's stop; robot 1, the
/// newcomer, starts at `NEWCOMER_X` and stands still for `hold` seconds. Both drive the same route
/// over the same mopped stretch.
/// `seed` is the world seed (the noise of the sensors and the dirt of the reports).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair {
    pub hold: f32,
    pub seed: u64,
}

impl Plan {
    /// A stop this far into the wet stretch (its start lies at `wet_s()`).
    pub fn into_stretch(wet: bool, metres: f32) -> Self {
        Self {
            wet,
            age: AGE,
            tyre: TYRE,
            stop_s: Some(wet_s() + metres),
            start_x: START.0,
            payload: PAYLOAD,
            pair: None,
        }
    }

    /// No stop at all, the route starting at `start_x`.
    pub fn free(wet: bool, start_x: f32) -> Self {
        Self { wet, age: AGE, tyre: TYRE, stop_s: None, start_x, payload: PAYLOAD, pair: None }
    }

    pub fn with_age(mut self, age: f32) -> Self {
        self.age = age;
        self
    }

    pub fn with_pair(mut self, pair: Option<Pair>) -> Self {
        self.pair = pair;
        self
    }

    pub fn with_payload(mut self, kg: f32) -> Self {
        self.payload = kg;
        self
    }

    /// A stop `metres` into the stretch for a route starting at `start_x`.
    pub fn stop_at(wet: bool, start_x: f32, metres: f32) -> Self {
        Self {
            wet,
            age: AGE,
            tyre: TYRE,
            stop_s: Some(WET_X.0 - start_x + metres),
            start_x,
            payload: PAYLOAD,
            pair: None,
        }
    }
}

/// The robot of the stage: FR-1 on soft rubber tyres (the tyre the task counts slick floor by), 20 kg of payload, 30 ms delay.
pub fn spec(tyre: TyreType, payload: f32) -> RobotSpec {
    let params = crate::sim::Sim::params(tyre, payload);
    RobotSpec {
        params,
        delay_steps: 30,
        charge: 1.0,
        imu: Imu::new(1.0 / CONTROL_STEP, &mut Rng::new(1)),
    }
}

/// The floor of the stage: the demo's surfaces (polished strip in the aisle, carpet, tile)
/// and the mopped stretch at time zero.
pub fn floor(layout: &Layout, wet: bool, age: f32) -> Floor {
    // The demo's surfaces without its puddles.
    let mut clean = Floor::uniform(layout::HALL.0, layout::HALL.1, Surface::Concrete);
    clean.drying_time = DRYING;
    clean.fill_rect(1.0, 0.0, 3.5, layout.aisle, Surface::Polished);
    let o = layout.office;
    clean.fill_rect(
        o.centre().0,
        o.centre().1,
        o.size().0 / 2.0,
        o.size().1 / 2.0,
        Surface::Carpet,
    );
    let p = layout.packing;
    clean.fill_rect(p.centre().0, p.centre().1, p.size().0 / 2.0, p.size().1 / 2.0, Surface::Tile);
    if wet {
        // As the task mops: circles of 0.3 m on a 0.2 m grid, fully wet inside.
        let mut x = WET_X.0;
        while x <= WET_X.1 + 1e-4 {
            let mut y = WET_Y.0;
            while y <= WET_Y.1 + 1e-4 {
                clean.spill(x, y, 0.3, -age);
                y += 0.2;
            }
            x += 0.2;
        }
    }
    clean
}

/// The stage as `TaskEnv::stage` wants it.
pub fn stage(layout: &Layout, plan: Plan) -> Stage {
    let route = |x: f32| -> Vec<(f32, f32)> {
        std::iter::once((x, ROUTE[0].1)).chain(ROUTE[1..].iter().copied()).collect()
    };
    let others = plan
        .pair
        .map(|_| {
            vec![StageRobot {
                spec: spec(plan.tyre, plan.payload),
                start: (NEWCOMER_X, START.1, 0.0),
                route: route(NEWCOMER_X),
                passes: PASSES,
                stops: vec![],
                hold: plan.pair.map_or(0.0, |p| p.hold),
            }]
        })
        .unwrap_or_default();
    Stage {
        hall: layout.sim_hall(),
        floor: floor(layout, plan.wet, plan.age),
        spec: spec(plan.tyre, plan.payload),
        start: (plan.start_x, START.1, 0.0),
        route: route(plan.start_x),
        passes: PASSES,
        stops: plan.stop_s.into_iter().collect(),
        seed: plan.pair.map_or(20_261_216, |p| p.seed),
        hold: 0.0,
        others,
    }
}

/// The drivers of the film, by their model files in `models/`.
#[derive(Clone, Debug)]
pub enum DriverKind {
    /// A: tuned rules, no floor knowledge. The caution is the knob `a_corner`.
    A,
    /// A policy file: caution c, whether the grip ahead is given (F).
    Policy { file: PathBuf, caution: f32, known: bool },
    /// Always the same target speed in m/s, whatever the floor (shot 03).
    Constant(f32),
    /// Driver E from a policy file: caution c, and how many robots share a map (1: E-own).
    Mapped { file: PathBuf, caution: f32, group: usize },
}

pub enum FilmDriver {
    Rules(Box<BlindRules>),
    Policy(Box<PolicyDriver>),
    Sensed(Box<SensedDriver>),
    Mapped(Box<MappedDriver>),
    Constant(f32),
}

impl Driver for FilmDriver {
    fn act(&mut self, env: &TaskEnv, actions: &mut [f32]) {
        match self {
            Self::Rules(d) => d.act(env, actions),
            Self::Policy(d) => d.act(env, actions),
            Self::Sensed(d) => d.act(env, actions),
            Self::Mapped(d) => d.act(env, actions),
            Self::Constant(v) => {
                actions[0] = (2.0 * *v / gripmap_task::V_MAX - 1.0).clamp(-1.0, 1.0);
                actions[1] = 0.0;
            }
        }
    }
}

impl FilmDriver {
    /// What the grip sensor of D says: the probability that the floor under the robot is slick.
    pub fn p_slippery(&self) -> Option<f32> {
        self.p_slippery_at(0)
    }

    /// The same for robot `i`.
    pub fn p_slippery_at(&self, i: usize) -> Option<f32> {
        match self {
            Self::Sensed(d) => d.p_slippery(i),
            Self::Mapped(d) => d.p_slippery(i),
            _ => None,
        }
    }
}

/// The tuned knob of A on the stage (the setting chosen on validation worlds in phase 3).
pub const A_KNOB: f32 = 1.112;

/// Everything needed to run the stage with one driver.
pub struct Run {
    pub env: TaskEnv,
    pub driver: FilmDriver,
    actions: Vec<f32>,
    /// The trip's result, once it has ended.
    pub trip: Option<Trip>,
    /// Trips of the other robots of a pair that have ended.
    pub other_trips: Vec<Trip>,
    pub plan: Plan,
    /// A, C, D, F, or K for a fixed speed: what the dashboard says about the driver.
    pub tag: char,
    /// Probability of slick floor from the sensor at the last task step, if there is one.
    pub p_slippery: Option<f32>,
}

impl Run {
    pub fn new(
        layout: &Layout,
        plan: Plan,
        kind: &DriverKind,
        models: &Path,
    ) -> Result<Self, String> {
        let st = stage(layout, plan);
        let mut cfg = TaskConfig {
            worlds: 1,
            robots_per_world: 1 + st.others.len(),
            smoothing: (PASSES, PASSES),
            ..TaskConfig::default()
        };
        let (driver, caution) = match kind {
            DriverKind::A => (
                FilmDriver::Rules(Box::new(BlindRules::new(Params {
                    a_corner: A_KNOB,
                    ..A_PARAMS
                }))),
                0.5,
            ),
            DriverKind::Constant(v) => (FilmDriver::Constant(*v), 0.5),
            DriverKind::Mapped { file, caution, group } => {
                let path = if file.is_absolute() { file.clone() } else { models.join(file) };
                let model = Model::load(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                cfg.extra = Extra { window: model.window(), ..Extra::default() };
                let Model::Mapped(m) = model else {
                    return Err(format!("{}: not a mapped driver", path.display()));
                };
                let mut d = MappedDriver::new(m, 1);
                d.config.groups = Groups::Size(*group);
                (FilmDriver::Mapped(Box::new(d)), *caution)
            }
            DriverKind::Policy { file, caution, known } => {
                let path = if file.is_absolute() { file.clone() } else { models.join(file) };
                let model = Model::load(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                cfg.grip_known = *known;
                cfg.extra = Extra { window: model.window(), ..Extra::default() };
                let d = match model {
                    Model::Mlp { policy, squash: true } => {
                        FilmDriver::Policy(Box::new(PolicyDriver::new(policy, 1)))
                    }
                    Model::Sensed(p) => FilmDriver::Sensed(Box::new(SensedDriver::new(p, 1))),
                    _ => return Err(format!("{}: not a driver the film knows", path.display())),
                };
                (d, *caution)
            }
        };
        let mut env = TaskEnv::stage(&st, cfg);
        env.set_caution(Some(caution));
        let tag = match (&driver, kind) {
            (FilmDriver::Rules(_), _) => 'A',
            (FilmDriver::Constant(_), _) => 'K',
            (FilmDriver::Sensed(_), _) => 'D',
            (FilmDriver::Mapped(_), DriverKind::Mapped { group, .. }) => {
                if *group >= 2 {
                    'E'
                } else {
                    'O'
                }
            }
            (_, DriverKind::Policy { known: true, .. }) => 'F',
            _ => 'C',
        };
        Ok(Self {
            env,
            driver,
            actions: vec![0.0; ACTIONS],
            trip: None,
            other_trips: Vec::new(),
            plan,
            tag,
            p_slippery: None,
        })
    }

    /// One task step (0.1 s, five control steps): the driver acts, the world is stepped,
    /// `observer` sees the world after each control step.
    pub fn step(&mut self, observer: impl FnMut(&gripmap_sim::World, &[SubInfo])) {
        self.actions.resize(self.env.len() * ACTIONS, 0.0);
        self.driver.act(&self.env, &mut self.actions);
        self.p_slippery = self.driver.p_slippery();
        self.env.step_observed(&self.actions, observer);
        if let Some(t) = self.env.trips().iter().find(|t| t.robot == 0) {
            self.trip = Some(*t);
        }
        self.other_trips.extend(self.env.trips().iter().filter(|t| t.robot != 0).copied());
    }
}

impl Run {
    /// Robots sharing one map (the group size), if the driver has a map.
    pub fn map_group_size(&self) -> Option<usize> {
        match &self.driver {
            FilmDriver::Mapped(d) => d.maps.as_ref().map(|m| m.worlds[0].group_size()),
            _ => None,
        }
    }

    /// What the map of the group of `robot` believes at a place of the hall now: the probability
    /// that the floor is slippery and how much is known there (0 to 1). It is the driver's own
    /// map, made from reports only; the floor is not consulted.
    pub fn map_belief(&self, robot: usize, x: f32, y: f32) -> Option<(f32, f32)> {
        let FilmDriver::Mapped(d) = &self.driver else { return None };
        let w = &d.maps.as_ref()?.worlds[0];
        Some(w.belief(w.group_of(robot), x, y, self.env.time() as f32))
    }
}

impl Run {
    /// Cells of the map in x and y, if the driver has one.
    pub fn map_dims(&self) -> Option<(i32, i32)> {
        match &self.driver {
            FilmDriver::Mapped(d) => d.maps.as_ref().map(|m| m.worlds[0].dims()),
            _ => None,
        }
    }
}
