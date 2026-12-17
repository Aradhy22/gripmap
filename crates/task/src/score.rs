//! The main score: mean trip speed at the caution setting where 5% of trips end in an
//! incident. The curve of speed against incidents is measured on validation worlds, the
//! setting for 5% is found by interpolation there, and the score is measured with that
//! setting on test worlds, with intervals by bootstrap over worlds.

use crate::env::{ACTIONS, Driver, Extra, Incident, TaskConfig, TaskEnv, Trip};
use crate::rules::{BlindRules, Params, SeeingRules};
use gripmap_sim::rng::Rng;

/// The share of trips with an incident that the score is measured at (1%).
pub const TARGET: f32 = 0.01;

/// A kind of driver with one knob for caution.
pub trait Family: Sync {
    fn name(&self) -> String;
    /// A driver with the knob at `knob`.
    fn driver(&self, knob: f32) -> Box<dyn Driver>;
    /// The caution value to fix in the environment (policies), if any.
    fn caution(&self, _knob: f32) -> Option<f32> {
        None
    }
    /// Whether the observation holds the grip ahead.
    fn grip_known(&self) -> bool;
    /// Extra observation options the driver needs (none by default).
    fn extra(&self) -> Extra {
        Extra::default()
    }
    /// Range searched for the knob, and whether it is scaled geometrically.
    fn knob_range(&self) -> (f32, f32);
    fn log_knob(&self) -> bool {
        true
    }
}

/// Rule drivers; the knob is the corner allowance.
#[derive(Clone, Copy, Debug)]
pub struct RuleFamily {
    pub params: Params,
    pub seeing: bool,
}

impl Family for RuleFamily {
    fn name(&self) -> String {
        if self.seeing { "F0".into() } else { "A".into() }
    }
    fn driver(&self, knob: f32) -> Box<dyn Driver> {
        let params = Params { a_corner: knob, ..self.params };
        if self.seeing {
            Box::new(SeeingRules::new(params))
        } else {
            Box::new(BlindRules::new(params))
        }
    }
    fn grip_known(&self) -> bool {
        self.seeing
    }
    fn knob_range(&self) -> (f32, f32) {
        (0.08, 40.0)
    }
}

/// Run `driver` until at least `min_trips` trips have ended; all trips that ended are returned.
pub fn run(
    cfg: &TaskConfig,
    driver: &mut dyn Driver,
    caution: Option<f32>,
    min_trips: usize,
) -> Vec<Trip> {
    let mut env = TaskEnv::new(cfg.clone());
    env.set_caution(caution);
    let mut actions = vec![0.0f32; env.len() * ACTIONS];
    let mut trips = Vec::with_capacity(min_trips + env.len());
    // Whole rounds of about one trip per robot, so that slow trips are not left out.
    while trips.len() < min_trips {
        driver.act(&env, &mut actions);
        env.step(&actions);
        trips.extend_from_slice(env.trips());
    }
    trips
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Summary {
    pub trips: usize,
    /// Share of trips that ended in an incident.
    pub incidents: f32,
    /// Mean of the trip speeds, m/s.
    pub speed: f32,
    /// Mean return of a trip.
    pub ret: f32,
    /// Share of trips that crossed a slick mopped stretch, and any slick wet floor.
    pub slick: f32,
    pub wet: f32,
    /// Incident share among the trips that crossed one, and among the others.
    pub incidents_slick: f32,
    pub incidents_dry: f32,
    /// Counts by kind: none, off route, goal, touch, time, protective stop.
    pub kinds: [usize; 6],
}

pub fn kind_index(k: Incident) -> usize {
    match k {
        Incident::None => 0,
        Incident::OffRoute => 1,
        Incident::Goal => 2,
        Incident::Touch => 3,
        Incident::Time => 4,
        Incident::Stop => 5,
    }
}

pub fn summarize(trips: &[Trip]) -> Summary {
    let n = trips.len().max(1) as f32;
    let mut s = Summary { trips: trips.len(), ..Summary::default() };
    let (mut slick, mut slick_inc, mut dry_inc, mut wet) = (0usize, 0usize, 0usize, 0usize);
    for t in trips {
        s.speed += t.speed() / n;
        s.ret += t.ret / n;
        s.kinds[kind_index(t.incident)] += 1;
        let inc = t.incident != Incident::None;
        wet += t.crossed_wet as usize;
        if t.crossed_slick {
            slick += 1;
            slick_inc += inc as usize;
        } else {
            dry_inc += inc as usize;
        }
    }
    s.incidents = 1.0 - s.kinds[0] as f32 / n;
    s.slick = slick as f32 / n;
    s.wet = wet as f32 / n;
    s.incidents_slick = slick_inc as f32 / slick.max(1) as f32;
    s.incidents_dry = dry_inc as f32 / (trips.len() - slick).max(1) as f32;
    s
}

/// 95% interval of (speed, incident share) by bootstrap over worlds.
pub fn bootstrap(trips: &[Trip], rounds: usize, seed: u64) -> ((f32, f32), (f32, f32)) {
    let worlds = trips.iter().map(|t| t.world).max().map_or(0, |m| m + 1);
    let mut sums = vec![(0usize, 0.0f64, 0usize); worlds];
    for t in trips {
        let w = &mut sums[t.world];
        w.0 += 1;
        w.1 += t.speed() as f64;
        w.2 += (t.incident != Incident::None) as usize;
    }
    sums.retain(|w| w.0 > 0);
    let mut rng = Rng::new(seed);
    let (mut speeds, mut incs) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
    for _ in 0..rounds {
        let (mut n, mut v, mut i) = (0usize, 0.0f64, 0usize);
        for _ in 0..sums.len() {
            let w = sums[(rng.next_u64() % sums.len() as u64) as usize];
            n += w.0;
            v += w.1;
            i += w.2;
        }
        speeds.push((v / n as f64) as f32);
        incs.push(i as f32 / n as f32);
    }
    let ci = |mut x: Vec<f32>| {
        x.sort_by(|a, b| a.total_cmp(b));
        (x[x.len() * 25 / 1000], x[x.len() * 975 / 1000])
    };
    (ci(speeds), ci(incs))
}

/// One point of a curve.
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub knob: f32,
    pub summary: Summary,
}

fn evaluate(
    family: &dyn Family,
    cfg: &TaskConfig,
    knob: f32,
    min_trips: usize,
) -> (Summary, Vec<Trip>) {
    let mut cfg = cfg.clone();
    cfg.grip_known = family.grip_known();
    cfg.extra = family.extra();
    let mut driver = family.driver(knob);
    let trips = run(&cfg, driver.as_mut(), family.caution(knob), min_trips);
    (summarize(&trips), trips)
}

/// Speed and incidents at each of `knobs`.
pub fn curve(family: &dyn Family, cfg: &TaskConfig, knobs: &[f32], min_trips: usize) -> Vec<Point> {
    knobs
        .iter()
        .map(|&knob| Point { knob, summary: evaluate(family, cfg, knob, min_trips).0 })
        .collect()
}

fn grid(family: &dyn Family, lo: f32, hi: f32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let f = i as f32 / (n - 1) as f32;
            if family.log_knob() { lo * (hi / lo).powf(f) } else { lo + (hi - lo) * f }
        })
        .collect()
}

/// Where the curve crosses `target` incidents, by linear interpolation of the knob (in its
/// own scale) and of the speed against the logarithm of the incident share between the
/// neighbours: the knob, and the speed interpolated there. The highest knob that is still at
/// or below the target is the left end of the bracket. The last value tells whether the
/// target is bracketed at all.
pub fn interpolate_at(family: &dyn Family, points: &[Point], target: f32) -> (f32, f32, bool) {
    let mut p: Vec<Point> = points.to_vec();
    p.sort_by(|a, b| a.knob.total_cmp(&b.knob));
    let Some(lo) = p.iter().rposition(|x| x.summary.incidents <= target) else {
        return (p[0].knob, p[0].summary.speed, false);
    };
    if lo + 1 >= p.len() {
        return (p[lo].knob, p[lo].summary.speed, false);
    }
    let (a, b) = (p[lo], p[lo + 1]);
    let floor = 0.1 * target;
    let ln = |x: f32| x.max(floor).ln();
    let f = ((ln(target) - ln(a.summary.incidents))
        / (ln(b.summary.incidents) - ln(a.summary.incidents)).max(1e-6))
    .clamp(0.0, 1.0);
    let knob = if family.log_knob() {
        a.knob * (b.knob / a.knob).powf(f)
    } else {
        a.knob + (b.knob - a.knob) * f
    };
    (knob, a.summary.speed + (b.summary.speed - a.summary.speed) * f, true)
}

pub fn interpolate(family: &dyn Family, points: &[Point]) -> (f32, f32, bool) {
    interpolate_at(family, points, TARGET)
}

/// The curve on the worlds of `cfg`: a coarse grid over the family's range with a quarter
/// of the trips, then two refinements of three points each around the crossing of `target`
/// with all `min_trips`. Returns all points (sorted by knob) and the knob for the target.
pub fn find_setting_at(
    family: &dyn Family,
    cfg: &TaskConfig,
    min_trips: usize,
    target: f32,
) -> (Vec<Point>, f32, bool) {
    let (lo, hi) = family.knob_range();
    let mut points = curve(family, cfg, &grid(family, lo, hi, 11), (min_trips / 4).max(1000));
    for _ in 0..2 {
        points.sort_by(|a, b| a.knob.total_cmp(&b.knob));
        let Some(k) = points.iter().rposition(|x| x.summary.incidents <= target) else { break };
        if k + 1 >= points.len() {
            break;
        }
        let (a, b) = (points[k].knob, points[k + 1].knob);
        let more = curve(family, cfg, &grid(family, a, b, 5)[1..4], min_trips);
        points.extend(more);
    }
    points.sort_by(|a, b| a.knob.total_cmp(&b.knob));
    let (knob, _, ok) = interpolate_at(family, &points, target);
    (points, knob, ok)
}

pub fn find_setting(
    family: &dyn Family,
    cfg: &TaskConfig,
    min_trips: usize,
) -> (Vec<Point>, f32, bool) {
    find_setting_at(family, cfg, min_trips, TARGET)
}

/// Speed at an equal share of incidents on the worlds of `cfg` (the test worlds): the knob is
/// searched on these worlds themselves, so this compares drivers whose incidents differ.
/// Returns the speed, the knob and the incident share measured at that knob.
pub fn speed_at_equal(
    family: &dyn Family,
    cfg: &TaskConfig,
    target: f32,
    min_trips: usize,
) -> (f32, f32, f32) {
    let (points, knob, _) = find_setting_at(family, cfg, min_trips, target);
    let (_, speed, _) = interpolate_at(family, &points, target);
    let nearest = points
        .iter()
        .min_by(|a, b| (a.knob - knob).abs().total_cmp(&(b.knob - knob).abs()))
        .map_or(0.0, |p| p.summary.incidents);
    (speed, knob, nearest)
}

/// A reported score.
#[derive(Clone, Debug)]
pub struct Score {
    pub name: String,
    pub knob: f32,
    pub summary: Summary,
    pub speed_ci: (f32, f32),
    pub incidents_ci: (f32, f32),
    /// Whether the knob really brackets the 5% on validation.
    pub bracketed: bool,
}

/// Measure `family` at `knob` on the worlds of `cfg`.
pub fn test(
    family: &dyn Family,
    cfg: &TaskConfig,
    knob: f32,
    min_trips: usize,
) -> (Score, Vec<Trip>) {
    let (summary, trips) = evaluate(family, cfg, knob, min_trips);
    let (speed_ci, incidents_ci) = bootstrap(&trips, 1000, 7);
    (Score { name: family.name(), knob, summary, speed_ci, incidents_ci, bracketed: true }, trips)
}

/// Validation curve, setting for 5%, and the test score at it.
pub fn score(
    family: &dyn Family,
    validation: &TaskConfig,
    test_cfg: &TaskConfig,
    min_trips: usize,
) -> (Score, Vec<Point>) {
    let (points, knob, ok) = find_setting(family, validation, min_trips);
    let (mut s, _) = test(family, test_cfg, knob, min_trips);
    s.bracketed = ok;
    (s, points)
}

/// Where an incident happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Left the route within 2 m of the start.
    Start,
    /// In a corner (curvature above 0.7 per metre).
    Corner,
    /// Stopped wrongly, or left the route within 2 m of the goal.
    Goal,
    Touch,
    Time,
    /// Not at rest within 0.70 m in a protective stop.
    Stop,
    /// Left the route elsewhere (straight stretches).
    Other,
}

pub const CLASSES: [Class; 7] = [
    Class::Start,
    Class::Corner,
    Class::Goal,
    Class::Touch,
    Class::Time,
    Class::Stop,
    Class::Other,
];

/// The class of an incident; `None` for a trip without one.
pub fn classify(t: &Trip) -> Option<Class> {
    Some(match t.incident {
        Incident::None => return None,
        Incident::Touch => Class::Touch,
        Incident::Stop => Class::Stop,
        Incident::Time => Class::Time,
        Incident::Goal => Class::Goal,
        Incident::OffRoute => {
            if t.length - t.progress < 2.0 {
                Class::Goal
            } else if t.progress < 2.0 {
                Class::Start
            } else if t.end_curvature > 0.7 {
                Class::Corner
            } else {
                Class::Other
            }
        }
    })
}

/// Incident shares of all trips by class, in the order of [`CLASSES`].
pub fn class_shares(trips: &[Trip]) -> [f32; 7] {
    let mut c = [0usize; 7];
    for t in trips {
        if let Some(k) = classify(t) {
            c[CLASSES.iter().position(|x| *x == k).unwrap()] += 1;
        }
    }
    c.map(|n| n as f32 / trips.len().max(1) as f32)
}
