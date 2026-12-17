//! Mopped stretches: every so often a stretch of aisle becomes wet over its whole width.
//!
//! The schedule depends on the world seed and the world's time only, never on the robots,
//! so that every driver meets the same floor. Stretches dry with the world's drying time.
//! The interval is the drying time divided by `active`, the number of stretches that are
//! wet at any time on average, so that the share of slick floor does not depend on how
//! long this world's floor takes to dry.

use gripmap_sim::Planner;
use gripmap_sim::floor::{Floor, Surface};
use gripmap_sim::hall::Hall;
use gripmap_sim::rng::Rng;
use gripmap_sim::variety::mix;

/// Length of a mopped stretch along the aisle, m.
pub const LENGTH: (f32, f32) = (1.6, 3.6);
/// Largest width of a stretch across the aisle, m (on either side of its middle).
const HALF_WIDTH_MAX: f32 = 3.0;
/// Chance that a place is accepted for mopping, by the surface that is there:
/// wet tile and wet polished concrete are the dangerous ones.
const fn accept(surface: Surface) -> f32 {
    match surface {
        Surface::Tile | Surface::Polished => 1.0,
        Surface::Concrete => 0.15,
        Surface::Carpet => 0.08,
    }
}

/// One mopped stretch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mop {
    /// When it was mopped, s (before the start for the stretches there at time zero).
    pub time: f32,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

#[derive(Clone, Debug)]
pub struct Mops {
    rng: Rng,
    next: f64,
    mean_interval: f32,
    drying_time: f32,
    /// Share of stretches laid at a turn of a route that robots would take.
    turn_share: f32,
    length: (f32, f32),
    scratch: Vec<(f32, f32)>,
    /// Stretches that are still noticeably wet.
    pub recent: Vec<Mop>,
}

impl Mops {
    /// `active`: the mean number of stretches wet at any time; 0 for none.
    pub fn new(
        world_seed: u64,
        drying_time: f32,
        active: f32,
        turn_share: f32,
        length: (f32, f32),
    ) -> Self {
        let mean_interval = if active > 0.0 { drying_time / active } else { f32::INFINITY };
        Self {
            rng: Rng::new(mix(world_seed ^ 0x4D4F_5053)),
            next: f64::NEG_INFINITY,
            mean_interval,
            drying_time,
            turn_share,
            length,
            scratch: Vec::new(),
            recent: Vec::new(),
        }
    }

    fn interval(&mut self) -> f64 {
        (self.mean_interval * self.rng.range(0.5, 1.5)) as f64
    }

    /// Lay the stretches that were mopped before time zero, so that the world starts
    /// in the middle of a shift.
    pub fn preroll(&mut self, hall: &Hall, planner: &mut Planner, floor: &mut Floor) {
        if !self.mean_interval.is_finite() {
            return;
        }
        let mut t = -(3.0 * self.drying_time) as f64 + self.interval() * self.rng.unit() as f64;
        while t < 0.0 {
            self.mop(hall, planner, floor, t as f32);
            t += self.interval();
        }
        self.next = t;
    }

    /// Mop whatever is due by `now`.
    pub fn advance(&mut self, now: f64, hall: &Hall, planner: &mut Planner, floor: &mut Floor) {
        if !self.mean_interval.is_finite() {
            return;
        }
        while now >= self.next {
            let at = self.next.max(0.0) as f32;
            self.mop(hall, planner, floor, at);
            self.next += self.interval();
        }
        let horizon = now as f32 - 3.0 * self.drying_time;
        self.recent.retain(|m| m.time > horizon);
    }

    /// Free extent from `(x, y)` along one axis, m (negative side, positive side).
    fn extent(hall: &Hall, x: f32, y: f32, along_x: bool, cap: f32) -> (f32, f32) {
        let scan = |sign: f32| {
            let mut d = 0.0;
            while d < cap {
                let (px, py) = if along_x { (x + sign * d, y) } else { (x, y + sign * d) };
                if hall.clearance(px, py) < 0.05
                    || px.abs() > hall.size.0 / 2.0
                    || py.abs() > hall.size.1 / 2.0
                {
                    break;
                }
                d += 0.05;
            }
            d
        };
        (scan(-1.0), scan(1.0))
    }

    /// The turns of a few routes between random places: position, and whether the robot
    /// arrives along x.
    fn turn_sites(&mut self, hall: &Hall, planner: &mut Planner) -> Vec<(f32, f32, bool)> {
        let mut sites = Vec::new();
        for _ in 0..6 {
            let a = hall.random_free_pose(&mut self.rng, 0.25);
            let b = hall.random_free_pose(&mut self.rng, 0.25);
            if !planner.plan_into(hall, (a.0, a.1), (b.0, b.1), &[], &mut self.scratch) {
                continue;
            }
            let r = &self.scratch;
            for i in 1..r.len().saturating_sub(1) {
                let (u, v) = (
                    (r[i].0 - r[i - 1].0, r[i].1 - r[i - 1].1),
                    (r[i + 1].0 - r[i].0, r[i + 1].1 - r[i].1),
                );
                let cos = (u.0 * v.0 + u.1 * v.1) / (u.0.hypot(u.1) * v.0.hypot(v.1)).max(1e-6);
                if cos < 0.5 {
                    sites.push((r[i].0, r[i].1, u.0.abs() >= u.1.abs()));
                }
            }
        }
        sites
    }

    fn mop(&mut self, hall: &Hall, planner: &mut Planner, floor: &mut Floor, time: f32) {
        let (hw, hh) = (hall.size.0 / 2.0, hall.size.1 / 2.0);
        let sites = if self.rng.unit() < self.turn_share {
            self.turn_sites(hall, planner)
        } else {
            Vec::new()
        };
        for _ in 0..200 {
            let (mut x, mut y, mut direction) =
                (self.rng.range(-hw, hw), self.rng.range(-hh, hh), None);
            if !sites.is_empty() {
                let k = (self.rng.next_u64() % sites.len() as u64) as usize;
                (x, y, direction) = (sites[k].0, sites[k].1, Some(sites[k].2));
            }
            let u = self.rng.unit();
            let length = self.rng.range(self.length.0, self.length.1);
            if hall.clearance(x, y) < 0.45 || u > accept(floor.surface(x, y)) {
                continue;
            }
            // The aisle runs the way the free space reaches farther.
            let ex = Self::extent(hall, x, y, true, 12.0);
            let ey = Self::extent(hall, x, y, false, 12.0);
            let along_x = direction.unwrap_or(ex.0 + ex.1 >= ey.0 + ey.1);
            let (lo, hi) = Self::extent(hall, x, y, !along_x, HALF_WIDTH_MAX);
            let m = if along_x {
                Mop { time, x0: x - length / 2.0, x1: x + length / 2.0, y0: y - lo, y1: y + hi }
            } else {
                Mop { time, y0: y - length / 2.0, y1: y + length / 2.0, x0: x - lo, x1: x + hi }
            };
            wet(floor, &m);
            self.recent.push(m);
            return;
        }
    }

    /// A random point inside a stretch that is still wet, if there is one. The caller's
    /// generator is used, so that the schedule itself does not depend on who asks.
    pub fn random_wet_point(&self, rng: &mut Rng, now: f64) -> Option<(f32, f32)> {
        let live = |m: &&Mop| (now as f32 - m.time) < self.drying_time;
        let count = self.recent.iter().filter(live).count();
        if count == 0 {
            return None;
        }
        let k = (rng.next_u64() % count as u64) as usize;
        let m = self.recent.iter().filter(live).nth(k)?;
        Some((rng.range(m.x0, m.x1), rng.range(m.y0, m.y1)))
    }
}

/// Wet a rectangle completely (circles of 0.3 m on a 0.2 m grid, fully wet in the middle
/// and tapering at the rim of each, so that the edge is soft within a few centimetres).
pub(crate) fn wet(floor: &mut Floor, m: &Mop) {
    let mut x = m.x0;
    while x <= m.x1 + 1e-4 {
        let mut y = m.y0;
        while y <= m.y1 + 1e-4 {
            floor.spill(x, y, 0.3, m.time);
            y += 0.2;
        }
        x += 0.2;
    }
}
