//! A problem like the real one, small enough to solve exactly: a point mass on a line must
//! reach a goal fast and stop on it.
//!
//! * Position `x` from 0, speed `v >= 0`, goal at `D` in [4, 12] m, 10 Hz.
//! * Action `u` in [-1, 1]: `u > 0` accelerates at `2 u` m/s^2 (speed cap 2.5 m/s);
//!   `u < 0` brakes at `4 * min(-u, mu)` m/s^2. The friction `mu` in [0.25, 1] limits braking:
//!   the strongest braking is `4 mu`, whatever is commanded.
//! * The trip ends successfully when within 0.3 m of the goal and slower than 0.1 m/s.
//!   It ends with an incident when the robot is more than 0.3 m beyond the goal.
//!   Truncated after 300 steps.
//! * Reward per step `0.5 * progress - 0.3` (a time price of 3 per second), and `-P(c)` for
//!   an incident, `P(c) = 3 + 9 c` times a severity `0.2 + 0.8 (v / 2.5)^2` that grows with the
//!   speed at which the line is crossed, where the caution `c` in [0, 1] is drawn per trip and
//!   shown to the policy.
//! * Observation: remaining distance / 10, speed / 2.5, caution, previous action, and (visible
//!   variant) the friction. The critic also sees friction and goal distance.
//!
//! Best strategy: with friction known, accelerate to a cruise speed, then brake at constant
//! deceleration `4 mu` to stop on the goal: no incident, shortest time. With friction hidden,
//! one must assume some `mu_a`: brake at constant `4 mu_a`; an incident occurs when the true
//! friction is lower. Larger caution makes incidents dearer, so the best `mu_a` falls and
//! braking starts earlier. `reference_return` searches this family of strategies.

use super::*;
use crate::rng::Rng;

pub const DT: f32 = 0.1;
pub const A_MAX: f32 = 2.0;
pub const B_MAX: f32 = 4.0;
pub const V_MAX: f32 = 2.5;
pub const TOL: f32 = 0.3;
pub const V_STOP: f32 = 0.1;
pub const MAX_STEPS: u32 = 300;
/// Price of one control step (3 per second).
pub const TIME_PRICE: f32 = 0.3;
pub const MU_RANGE: (f32, f32) = (0.25, 1.0);
pub const GOAL_RANGE: (f32, f32) = (4.0, 12.0);

pub fn incident_penalty(c: f32) -> f32 {
    3.0 + 9.0 * c
}

/// An incident costs more the faster the robot is when it happens.
pub fn severity(v: f32) -> f32 {
    0.2 + 0.8 * (v / V_MAX) * (v / V_MAX)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Trip {
    pub goal: f32,
    pub caution: f32,
    pub mu: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct State {
    pub x: f32,
    pub v: f32,
    pub t: u32,
}

/// One control step. Returns (reward, done, truncated, incident).
pub fn advance(s: &mut State, trip: &Trip, u: f32) -> (f32, bool, bool, bool) {
    let u = u.clamp(-1.0, 1.0);
    let v1 = if u >= 0.0 {
        (s.v + u * A_MAX * DT).min(V_MAX)
    } else {
        (s.v - (-u).min(trip.mu) * B_MAX * DT).max(0.0)
    };
    let dx = 0.5 * (s.v + v1) * DT;
    s.x += dx;
    s.v = v1;
    s.t += 1;
    let rem = trip.goal - s.x;
    let mut r = 0.5 * dx - TIME_PRICE;
    let incident = rem < -TOL;
    if incident {
        r -= incident_penalty(trip.caution) * severity(s.v);
    }
    let arrived = rem.abs() <= TOL && s.v <= V_STOP;
    let done = incident || arrived;
    (r, done, !done && s.t >= MAX_STEPS, incident)
}

#[derive(Clone)]
pub struct PointMass<const VISIBLE: bool> {
    rng: Rng,
    s: State,
    trip: Trip,
    prev_u: f32,
}

impl<const VISIBLE: bool> PointMass<VISIBLE> {
    pub fn make(n: usize, seed: u64) -> Vectorised<PointMass<VISIBLE>> {
        Vectorised::new(
            (0..n)
                .map(|i| PointMass {
                    rng: Rng::stream(seed, 80, i as u64),
                    s: State::default(),
                    trip: Trip::default(),
                    prev_u: 0.0,
                })
                .collect(),
        )
    }
}

pub fn draw_trip(rng: &mut Rng) -> Trip {
    Trip {
        goal: rng.range(GOAL_RANGE.0, GOAL_RANGE.1),
        caution: rng.uniform(),
        mu: rng.range(MU_RANGE.0, MU_RANGE.1),
    }
}

impl<const VISIBLE: bool> Robot for PointMass<VISIBLE> {
    const OBS: usize = if VISIBLE { 5 } else { 4 };
    const PRIV: usize = 3;
    const ACT: usize = 1;
    fn reset(&mut self) {
        self.trip = draw_trip(&mut self.rng);
        self.s = State::default();
        self.prev_u = 0.0;
    }
    fn write_obs(&self, o: &mut [f32]) {
        o[0] = (self.trip.goal - self.s.x) / 10.0;
        o[1] = self.s.v / V_MAX;
        o[2] = self.trip.caution;
        o[3] = self.prev_u;
        if VISIBLE {
            o[4] = self.trip.mu;
        }
    }
    fn write_priv(&self, p: &mut [f32]) {
        p.copy_from_slice(&[self.trip.mu, self.trip.goal / 10.0, self.trip.caution]);
    }
    fn step(&mut self, a: &[f32]) -> Outcome {
        self.prev_u = a[0];
        let (reward, done, truncated, incident) = advance(&mut self.s, &self.trip, a[0]);
        Outcome { reward, done, truncated, incident }
    }
    fn speed(&self) -> f32 {
        self.s.v
    }
    fn save(&self, out: &mut Vec<f64>) {
        save_rng(&self.rng, out);
        out.extend([
            self.s.x as f64,
            self.s.v as f64,
            self.s.t as f64,
            self.trip.goal as f64,
            self.trip.caution as f64,
            self.trip.mu as f64,
            self.prev_u as f64,
        ]);
    }
    fn load(&mut self, it: &mut dyn Iterator<Item = f64>) {
        load_rng(&mut self.rng, it);
        let mut g = || it.next().unwrap() as f32;
        self.s = State { x: g(), v: g(), t: g() as u32 };
        self.trip = Trip { goal: g(), caution: g(), mu: g() };
        self.prev_u = g();
    }
}

// ------------------------------------------------------------------ reference strategies

/// Cruise at `v_cruise`, then brake at constant deceleration `4 * mu_assumed` (feedback law
/// `u = -v^2 / (8 (rem - margin))`), creep forward if stopped short.
#[derive(Clone, Copy, Debug)]
pub struct Strategy {
    pub mu_assumed: f32,
    pub v_cruise: f32,
    pub margin: f32,
}

/// Braking counts as started when the command falls below `-BRAKE_ONSET_U` at more than 1 m/s.
pub const BRAKE_ONSET_U: f32 = 0.15;

/// Run one trip; returns (return, incident, steps, braking onset: distance to the goal when
/// braking started, by command).
pub fn run_strategy(st: &Strategy, trip: &Trip) -> (f32, bool, u32, f32) {
    let mut s = State::default();
    let mut braking = false;
    let mut onset = f32::NAN;
    let mut total = 0.0;
    loop {
        let rem = trip.goal - s.x;
        let rem_m = rem - st.margin;
        let need = if rem_m > 1e-3 { s.v * s.v / (2.0 * rem_m) } else { f32::INFINITY };
        if !braking && s.v > V_STOP && need >= B_MAX * st.mu_assumed {
            braking = true;
        }
        let u = if braking {
            if s.v <= 0.05 {
                braking = false;
                0.3
            } else {
                -(need / B_MAX).clamp(0.0, 1.0).max(0.02)
            }
        } else if s.v < st.v_cruise {
            1.0
        } else {
            0.0
        };
        if onset.is_nan() && u < -BRAKE_ONSET_U && s.v > 1.0 {
            onset = rem;
        }
        let (r, done, trunc, inc) = advance(&mut s, trip, u);
        total += r;
        if done || trunc {
            return (total, inc, s.t, onset);
        }
    }
}

/// Fixed evaluation trips at a given caution.
pub fn eval_trips(n: usize, caution: f32, seed: u64) -> Vec<Trip> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let mut t = draw_trip(&mut rng);
            t.caution = caution;
            t
        })
        .collect()
}

/// Best mean return over the strategy family (grid search) on the given trips. With
/// `visible`, the assumed friction is the true friction times a factor from the grid.
pub fn reference_return(trips: &[Trip], visible: bool) -> (f64, Strategy) {
    let mut best = (f64::NEG_INFINITY, Strategy { mu_assumed: 1.0, v_cruise: V_MAX, margin: 0.0 });
    // factors above 1 brake later than possible: at the extreme, not at all (a cheap incident can pay)
    let mut mu_grid: Vec<f32> = if visible {
        (0..8).map(|k| 0.8 + 0.04 * k as f32).collect()
    } else {
        (0..31).map(|k| 0.25 + 0.025 * k as f32).collect()
    };
    mu_grid.extend([1.15, 1.3, 1.5, 2.0, 3.0, 5.0, 100.0]);
    for &m in &mu_grid {
        for &vc in &[1.5f32, 1.75, 2.0, 2.25, 2.5] {
            for &mg in &[0.0f32, 0.1, 0.2] {
                let mut sum = 0.0f64;
                for t in trips {
                    let mut tt = *t;
                    tt.mu = t.mu;
                    let mu_a = if visible { t.mu * m } else { m };
                    let st = Strategy { mu_assumed: mu_a, v_cruise: vc, margin: mg };
                    sum += run_strategy(&st, &tt).0 as f64;
                }
                let mean = sum / trips.len() as f64;
                if mean > best.0 {
                    best = (mean, Strategy { mu_assumed: m, v_cruise: vc, margin: mg });
                }
            }
        }
    }
    best
}

// ------------------------------------------------------------------ scoring a policy

#[derive(Clone, Debug, Default)]
pub struct PolicyScore {
    pub mean_return: f64,
    pub incident_share: f64,
    pub mean_steps: f64,
    /// Mean distance to the goal at which braking was first commanded (see `BRAKE_ONSET_U`).
    pub braking_onset: f64,
}

impl<const VISIBLE: bool> PointMass<VISIBLE> {
    pub fn with_trip(trip: Trip) -> Self {
        PointMass { rng: Rng::new(0), s: State::default(), trip, prev_u: 0.0 }
    }
}

/// Run the deterministic policy once through every trip.
pub fn score_policy<const VISIBLE: bool>(
    policy: &crate::policy::Policy,
    trips: &[Trip],
) -> PolicyScore {
    let n = trips.len();
    let mut robots: Vec<PointMass<VISIBLE>> =
        trips.iter().map(|&t| PointMass::with_trip(t)).collect();
    let od = PointMass::<VISIBLE>::OBS;
    let mut obs = vec![0.0f32; n * od];
    let mut act = vec![0.0f32; n];
    let mut alive = vec![true; n];
    let mut ret = vec![0.0f64; n];
    let mut inc = vec![false; n];
    let mut steps = vec![0u32; n];
    let mut onset = vec![f32::NAN; n];
    while alive.iter().any(|&a| a) {
        for i in 0..n {
            robots[i].write_obs(&mut obs[i * od..(i + 1) * od]);
        }
        policy.act(&obs, n, &mut act);
        for i in 0..n {
            if !alive[i] {
                continue;
            }
            if onset[i].is_nan() && act[i] < -BRAKE_ONSET_U && robots[i].s.v > 1.0 {
                onset[i] = robots[i].trip.goal - robots[i].s.x;
            }
            let o = robots[i].step(&act[i..i + 1]);
            ret[i] += o.reward as f64;
            steps[i] = robots[i].s.t;
            if o.done || o.truncated {
                alive[i] = false;
                inc[i] = o.incident;
            }
        }
    }
    let f = n as f64;
    let on: Vec<f64> = onset.iter().filter(|x| x.is_finite()).map(|&x| x as f64).collect();
    PolicyScore {
        mean_return: ret.iter().sum::<f64>() / f,
        incident_share: inc.iter().filter(|&&x| x).count() as f64 / f,
        mean_steps: steps.iter().map(|&x| x as f64).sum::<f64>() / f,
        braking_onset: if on.is_empty() {
            f64::NAN
        } else {
            on.iter().sum::<f64>() / on.len() as f64
        },
    }
}
