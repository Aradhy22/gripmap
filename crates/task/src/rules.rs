//! The rule drivers: a speed profile along the route from allowances for corners and for
//! braking, tuned for the main score.
//!
//! * [`BlindRules`] (A) knows nothing about the floor. It gets a [`View`] and nothing else, so
//!   it cannot read the grip; it may slow down after it has felt slip.
//! * [`SeeingRules`] (F0) also gets the true grip along the route from [`Oracle`].
//!
//! Both share one core and one parameter set, so that tuning them is the same problem.

use crate::env::{ACTIONS, Driver, STOP_DISTANCE, TaskEnv, V_MAX, View};
use crate::route::{DS, Route};

/// Parameters of the speed profile. `a_corner` is the knob of the score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Highest speed, m/s.
    pub vmax: f32,
    /// Allowed lateral acceleration in corners, m/s2 (for grip 0.6; F0 scales with the grip).
    pub a_corner: f32,
    /// Allowed braking as a multiple of `a_corner`.
    pub brake_ratio: f32,
    /// Multiple of the braking allowance over the last 3 m.
    pub goal_ratio: f32,
    /// Aim to stop this far before the goal, m.
    pub stop_margin: f32,
    /// Speed over the last stretch before the stop point, m/s.
    pub creep: f32,
    /// Look this far ahead in time and distance for the lowest speed limit: s, m.
    pub react_time: f32,
    pub react_dist: f32,
    /// Curvature is taken as the largest within this distance either way, m.
    pub corner_window: f32,
    /// Lowest speed a corner asks for, m/s.
    pub corner_floor: f32,
    /// Speed is cut by this fraction per 0.3 m of distance from the route.
    pub err_gain: f32,
    /// Felt slip (encoders against odometry), m/s, above which the robot slows down; and
    /// the fraction of the speed it slows to, and for how long, s.
    pub slip_thr: f32,
    pub slip_ratio: f32,
    pub slip_hold: f32,
    /// F0: allowances grow with grip to this power.
    pub grip_power: f32,
    /// Braking counted on for a protective stop, as a multiple of the corner allowance (for
    /// F0 of the allowance with the lowest grip over the next 0.8 m).
    pub stop_ratio: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            vmax: 1.4,
            a_corner: 0.5,
            brake_ratio: 1.5,
            goal_ratio: 1.0,
            stop_margin: 0.05,
            creep: 0.15,
            react_time: 0.15,
            react_dist: 0.2,
            corner_window: 0.3,
            corner_floor: 0.3,
            err_gain: 0.5,
            slip_thr: 9.0,
            slip_ratio: 0.6,
            slip_hold: 1.5,
            grip_power: 1.0,
            stop_ratio: 1.0,
        }
    }
}

/// Grip that the blind driver's allowances are quoted for.
const MU_REF: f32 = 0.6;
/// How far ahead F0 reads the grip, m, and how often (task steps).
const HORIZON: usize = 200;
const REFRESH: u32 = 5;
const GOAL_ZONE: f32 = 3.0;
/// For the protective stop: the grip is taken over this distance ahead, m; the time the
/// robot goes on before it brakes, s; and the part of the distance kept in reserve, m.
const STOP_WINDOW: f32 = 0.8;
const STOP_LAG: f32 = 0.15;
const STOP_MARGIN_RULES: f32 = 0.05;

#[derive(Default)]
struct Bot {
    trip: u64,
    /// Largest |curvature| within the corner window of each point.
    kw: Vec<f32>,
    /// Speed limit at each point.
    prof: Vec<f32>,
    /// Grip at each point (F0), valid from the point where it was last read.
    mu: Vec<f32>,
    age: u32,
    slip: f32,
    slow_until: f32,
    slow_v: f32,
    /// Index of the point where the robot should stop.
    stop: usize,
}

fn window_max(route: &Route, w: f32, out: &mut Vec<f32>) {
    let n = route.k.len();
    let r = (w / DS).round() as usize;
    out.clear();
    out.extend((0..n).map(|i| {
        let (lo, hi) = (i.saturating_sub(r), (i + r).min(n - 1));
        route.k[lo..=hi].iter().fold(0.0f32, |m, k| m.max(k.abs()))
    }));
}

/// Speed limits from `from` to the end: corners, braking allowance backwards from the stop.
fn profile(
    p: &Params,
    route: &Route,
    from: usize,
    kw: &[f32],
    mu: Option<&[f32]>,
    out: &mut Vec<f32>,
) {
    let n = route.p.len();
    out.resize(n, 0.0);
    let stop = n - 1 - ((p.stop_margin / DS).round() as usize).min(n - 2);
    let zone = (GOAL_ZONE / DS) as usize;
    let end = match mu {
        Some(m) => (from + HORIZON).min(n).max(from + 1).min(m.len()),
        None => n,
    };
    let allow = |i: usize| match mu {
        Some(m) => p.a_corner * (m[i].max(0.02) / MU_REF).powf(p.grip_power),
        None => p.a_corner,
    };
    for v in out.iter_mut().skip(end.min(n)) {
        // Beyond what is known: nothing the allowances would limit.
        *v = p.vmax;
    }
    for i in (from..end).rev() {
        let a = allow(i);
        let corner = (a / kw[i].max(1e-3)).sqrt().max(p.corner_floor).min(p.vmax);
        let ratio = if n - 1 - i < zone { p.goal_ratio } else { 1.0 };
        let brake = a * p.brake_ratio * ratio;
        let limit = if i > stop {
            0.0
        } else if i == stop {
            p.creep
        } else {
            (out[i + 1] * out[i + 1] + 2.0 * brake * DS).sqrt()
        };
        // A protective stop may come here: the robot must be at rest within the stop
        // distance, after a reaction time during which it goes on at its speed.
        let w = (STOP_WINDOW / DS) as usize;
        let a_s =
            p.stop_ratio * (i..=(i + w).min(end.min(n) - 1)).map(allow).fold(f32::MAX, f32::min);
        let d = STOP_DISTANCE - STOP_MARGIN_RULES;
        let safe = -STOP_LAG * a_s + ((STOP_LAG * a_s).powi(2) + 2.0 * a_s * d).sqrt();
        out[i] = corner.min(limit).min(safe.max(0.1));
    }
}

impl Bot {
    /// The target speed for this step, m/s.
    fn target(&mut self, p: &Params, v: &View, oracle: Option<&dyn Fn(usize) -> f32>) -> f32 {
        let route = v.route;
        let n = route.p.len();
        let new = v.trip_id != self.trip;
        if new {
            self.trip = v.trip_id;
            window_max(route, p.corner_window, &mut self.kw);
            self.mu.clear();
            self.mu.resize(n, 0.5);
            self.age = 0;
            self.stop = n - 1 - ((p.stop_margin / DS).round() as usize).min(n - 2);
            self.slip = 0.0;
            self.slow_until = 0.0;
        }
        let at = v.at.min(n - 1);
        match oracle {
            None => {
                if new {
                    profile(p, route, 0, &self.kw, None, &mut self.prof);
                }
            }
            Some(or) => {
                if new || self.age.is_multiple_of(REFRESH) {
                    let end = (at + HORIZON).min(n);
                    for (i, m) in self.mu.iter_mut().enumerate().take(end).skip(at) {
                        *m = or(i);
                    }
                    let last = self.mu[end - 1];
                    self.mu[end..].fill(last);
                    profile(p, route, at, &self.kw, Some(&self.mu), &mut self.prof);
                }
            }
        }
        self.age += 1;
        let reach = ((p.react_time * v.v.max(0.0) + p.react_dist) / DS) as usize;
        let hi = (at + reach).min(n - 1).min(self.stop.max(at));
        let mut t = self.prof[at..=hi].iter().fold(p.vmax, |m, &x| m.min(x));
        t *= (1.0 - p.err_gain * v.lateral.abs() / 0.3).clamp(0.3, 1.0);
        // Slip felt: the wheels (encoders) against the odometry.
        let wheels = 0.25 * v.wheel_speed.iter().sum::<f32>();
        let slip = (wheels - v.v).abs();
        self.slip += 0.3 * (slip - self.slip);
        if self.slip > p.slip_thr && v.elapsed > self.slow_until {
            self.slow_until = v.elapsed + p.slip_hold;
            self.slow_v = p.slip_ratio * v.v.max(0.3);
        }
        if v.elapsed < self.slow_until {
            t = t.min(self.slow_v);
        }
        t
    }
}

fn to_action(speed: f32) -> f32 {
    (2.0 * speed / V_MAX - 1.0).clamp(-1.0, 1.0)
}

/// A: tuned rules without any knowledge of the floor.
pub struct BlindRules {
    pub params: Params,
    bots: Vec<Bot>,
}

impl BlindRules {
    pub fn new(params: Params) -> Self {
        Self { params, bots: Vec::new() }
    }
}

impl Driver for BlindRules {
    fn act(&mut self, env: &TaskEnv, actions: &mut [f32]) {
        self.bots.resize_with(env.len(), Bot::default);
        for (i, bot) in self.bots.iter_mut().enumerate() {
            let v = env.view(i);
            actions[ACTIONS * i] = to_action(bot.target(&self.params, &v, None));
            actions[ACTIONS * i + 1] = 0.0;
        }
    }
}

/// F0: the same rules with the true grip along the route.
pub struct SeeingRules {
    pub params: Params,
    bots: Vec<Bot>,
}

impl SeeingRules {
    pub fn new(params: Params) -> Self {
        Self { params, bots: Vec::new() }
    }
}

impl Driver for SeeingRules {
    fn act(&mut self, env: &TaskEnv, actions: &mut [f32]) {
        self.bots.resize_with(env.len(), Bot::default);
        for (i, bot) in self.bots.iter_mut().enumerate() {
            let v = env.view(i);
            let oracle = env.oracle(i);
            let grip = |k: usize| oracle.route_grip(v.route, k);
            actions[ACTIONS * i] = to_action(bot.target(&self.params, &v, Some(&grip)));
            actions[ACTIONS * i + 1] = 0.0;
        }
    }
}

/// The tuned parameters of A and of F0, from
/// `cargo run --release -p gripmap-task --example tune -- 90 2500 1`
/// (90 parameter sets each, the first half at random, the second half around the best three,
/// 2500 trips on 24 validation worlds each, at 1% incidents; the best 5 re-measured with
/// 10 000 trips on 64 other validation worlds, the best of those kept). `a_corner` is the
/// knob found for 1% there; the score finds its own on its validation worlds.
pub const A_PARAMS: Params = Params {
    vmax: 1.5,
    a_corner: 1.176219,
    brake_ratio: 1.1713948,
    goal_ratio: 0.850494,
    stop_margin: 0.25,
    creep: 0.2878318,
    react_time: 0.34447995,
    react_dist: 0.0038879071,
    corner_window: 0.22420141,
    corner_floor: 0.5524212,
    err_gain: 0.39110434,
    slip_thr: 0.16141856,
    slip_ratio: 0.5727265,
    slip_hold: 1.1231233,
    grip_power: 1.0,
    stop_ratio: 1.1186084,
};
pub const F0_PARAMS: Params = Params {
    vmax: 1.5,
    a_corner: 7.5120115,
    brake_ratio: 0.4,
    goal_ratio: 2.0,
    stop_margin: 0.08740203,
    creep: 0.39999998,
    react_time: 0.16491084,
    react_dist: 0.04693142,
    corner_window: 0.45438278,
    corner_floor: 0.38374928,
    err_gain: 0.0,
    slip_thr: 0.40285307,
    slip_ratio: 0.34819984,
    slip_hold: 0.79499847,
    grip_power: 1.066925,
    stop_ratio: 1.1136277,
};

/// How A+ turns the map into a grip: the expected soft-rubber grip is `mu_dry` where the floor
/// is dry and `mu_slick` where it is slippery; where the map knows little the probability of
/// slippery floor is pulled towards `p_unknown` (cautious: more than the base rate).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapGrip {
    pub mu_dry: f32,
    pub mu_slick: f32,
    pub p_unknown: f32,
}

/// Starting point of the tuning of A+.
pub const A_PLUS_GRIP_START: MapGrip = MapGrip { mu_dry: 0.6, mu_slick: 0.15, p_unknown: 0.1 };
/// Tuned like A and F0 (`examples/tune_aplus.rs`, 90 sets, 2500 trips, validation worlds):
/// 0.957 m/s on the selection worlds, 0.959 at 0.82% incidents on fresh validation worlds.
pub const A_PLUS_GRIP: MapGrip =
    MapGrip { mu_dry: 0.6, mu_slick: 0.12301995, p_unknown: 0.21632048 };
pub const A_PLUS_PARAMS: Params = Params {
    vmax: 1.5,
    a_corner: 1.348282,
    brake_ratio: 0.6549438,
    goal_ratio: 1.1332153,
    stop_margin: 0.08802302,
    creep: 0.31114775,
    react_time: 0.038245082,
    react_dist: 0.0,
    corner_window: 0.32515928,
    corner_floor: 0.3973331,
    err_gain: 0.0,
    slip_thr: 0.28265205,
    slip_ratio: 0.5852109,
    slip_hold: 0.8185962,
    grip_power: 1.1216061,
    stop_ratio: 1.4768336,
};

/// A+: the tuned rules with the map's expected grip in place of the true one. Own sensor: no
/// (the rules of A know only the slip they feel); the map is that of `shared_map` with the
/// reports of all robots of a group.
pub struct MapRules {
    pub params: Params,
    pub grip: MapGrip,
    pub maps: crate::shared_map::SharedMaps,
    bots: Vec<Bot>,
}

impl MapRules {
    pub fn new(params: Params, grip: MapGrip, maps: crate::shared_map::SharedMaps) -> Self {
        Self { params, grip, maps, bots: Vec::new() }
    }
}

impl Driver for MapRules {
    fn act(&mut self, env: &TaskEnv, actions: &mut [f32]) {
        self.maps.update(env);
        self.bots.resize_with(env.len(), Bot::default);
        let per = env.robots_per_world();
        let g = self.grip;
        for (i, bot) in self.bots.iter_mut().enumerate() {
            let v = env.view(i);
            let mw = &self.maps.worlds[i / per];
            let group = mw.group_of(i % per);
            let now = env.world_of(i).0.time() as f32;
            let grip = |k: usize| {
                let k = k.min(v.route.p.len() - 1);
                let (q, n) = (v.route.p[k], v.route.normal(k));
                let mut best = (-1.0f32, 0.0f32);
                for d in [0.0f32, 0.25, -0.25] {
                    let (p, kn) = mw.belief(group, q.0 + n.0 * d, q.1 + n.1 * d, now);
                    if p > best.0 {
                        best = (p, kn);
                    }
                }
                let p = best.1 * best.0 + (1.0 - best.1) * g.p_unknown;
                g.mu_dry + (g.mu_slick - g.mu_dry) * p
            };
            actions[ACTIONS * i] = to_action(bot.target(&self.params, &v, Some(&grip)));
            actions[ACTIONS * i + 1] = 0.0;
        }
    }
}
