//! Scripted drivers: every robot gets a goal, a route to it, and commands that follow
//! the route and give way to other robots. See "Traffic" in docs/FLEET.md.
//!
//! * [`plan`] / [`Planner`]: routes. A* on a 0.25 m grid of cells where the robot's
//!   circumscribed disc is free (with a bias towards the middle of aisles), straightened
//!   where the line is clear, the right-hand lane taken (so that opposite traffic in an
//!   aisle passes without meeting), corners chamfered.
//! * [`Traffic`]: one driver per robot. Pure pursuit with a speed profile (curvature,
//!   corners, end of route, robot ahead; deceleration 0.5 m/s2) and four rules for
//!   giving way, see [`Traffic`].
//!
//! The drivers use true poses and velocities of the robots; they do not read the floor.
//! Everything is a function of the seed and of the world state, never of threads or time.

use crate::CONTROL_STEP;
use crate::drive::Command;
use crate::hall::{Hall, ROBOT_RADIUS};
use crate::rng::Rng;
use crate::robot::wrap_angle;
use crate::variety::mix;
use crate::world::{Other, World};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

type P = (f32, f32);

/// A disc the route must keep out of: `(x, y, radius)`, where the radius is the
/// distance from the disc's centre to the centre of the planning robot, m. A robot
/// standing still is well described by [`BLOCKER_RADIUS`].
pub type Blocker = (f32, f32, f32);

/// Keep-out radius round a robot that stands still: half width of a passing robot
/// plus the circumscribed radius of the one standing, m.
pub const BLOCKER_RADIUS: f32 = 0.68;

// --- planner -----------------------------------------------------------------

const STEP: f32 = 0.25;
/// A cell centre is free if this far from every solid: the grid on which the halls
/// are tested to be connected, with the same radius.
const MIN_CLEAR: f32 = ROBOT_RADIUS + 0.01;
/// Near the start and the goal the robot may be closer to things, m.
const NEAR_CLEAR: f32 = 0.40;
/// Smallest clearance of a route round standing robots, m.
const TIGHT_CLEAR: f32 = 0.40;
const NEAR_RADIUS: f32 = 0.8;
/// Lines are straightened only where they stay this far from solids, m.
const SMOOTH_CLEAR: f32 = 0.62;
/// Lane offset to the right of the route, m (aisles are 2.2 m wide).
const LANE: f32 = 0.4;
/// Heading error above which the robot turns on the spot, rad.
const TURN_ON_SPOT: f32 = 1.3;
/// Extra cost per metre for each robot near a cell (full weight at the robot).
const CROWD_COST: f32 = 0.6;

fn d2(a: P, b: P) -> f32 {
    (a.0 - b.0) * (a.0 - b.0) + (a.1 - b.1) * (a.1 - b.1)
}

fn lerp(a: P, b: P, t: f32) -> P {
    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
}

fn unit(a: P, b: P) -> P {
    let l = d2(a, b).sqrt().max(1e-6);
    ((b.0 - a.0) / l, (b.1 - a.1) / l)
}

/// Grid planner. Keeps its scratch memory, so repeated plans in one hall allocate
/// only when they need more than before.
#[derive(Clone, Debug)]
pub struct Planner {
    nx: usize,
    ny: usize,
    x0: f32,
    y0: f32,
    clear: Vec<f32>,
    g: Vec<f32>,
    from: Vec<u32>,
    seen: Vec<u32>,
    done: Vec<u32>,
    stamp: u32,
    min_clear: f32,
    /// Extra cost per metre of each cell, from robots (see `set_crowd`).
    crowd: Vec<f32>,
    crowded: bool,
    /// Seed of a random extra cost per cell, 0 for none.
    noise: u32,
    open: BinaryHeap<Reverse<(u32, u32)>>,
    raw: Vec<P>,
    eff: Vec<Blocker>,
    a: Vec<P>,
    b: Vec<P>,
}

impl Planner {
    pub fn new(hall: &Hall) -> Self {
        let nx = (hall.size.0 / STEP) as usize;
        let ny = (hall.size.1 / STEP) as usize;
        let (x0, y0) = (-hall.size.0 / 2.0, -hall.size.1 / 2.0);
        let clear = (0..nx * ny)
            .map(|c| {
                hall.clearance(
                    x0 + ((c % nx) as f32 + 0.5) * STEP,
                    y0 + ((c / nx) as f32 + 0.5) * STEP,
                )
            })
            .collect();
        Self {
            nx,
            ny,
            x0,
            y0,
            clear,
            g: vec![0.0; nx * ny],
            from: vec![0; nx * ny],
            seen: vec![0; nx * ny],
            done: vec![0; nx * ny],
            stamp: 0,
            min_clear: MIN_CLEAR,
            crowd: vec![0.0; nx * ny],
            crowded: false,
            noise: 0,
            open: BinaryHeap::new(),
            raw: Vec::new(),
            eff: Vec::new(),
            a: Vec::new(),
            b: Vec::new(),
        }
    }

    /// Make the next routes avoid places where robots are: cells within 3 m of any of
    /// `robots` cost more. Lasts until [`Planner::clear_crowd`].
    pub fn set_crowd(&mut self, robots: &[P]) {
        self.crowd.fill(0.0);
        self.crowded = true;
        let r = 3.0;
        let reach = (r / STEP) as isize + 1;
        for &q in robots {
            let (cx, cy) = (((q.0 - self.x0) / STEP) as isize, ((q.1 - self.y0) / STEP) as isize);
            for iy in (cy - reach).max(0)..=(cy + reach).min(self.ny as isize - 1) {
                for ix in (cx - reach).max(0)..=(cx + reach).min(self.nx as isize - 1) {
                    let c = iy as usize * self.nx + ix as usize;
                    let dist = d2(self.centre(c), q).sqrt();
                    self.crowd[c] += (1.0 - dist / r).max(0.0);
                }
            }
        }
    }

    pub fn clear_crowd(&mut self) {
        self.crowded = false;
    }

    /// A random extra cost of up to 30 % per cell, so that routes differ between
    /// calls with different seeds; 0 for none.
    pub fn set_noise(&mut self, seed: u32) {
        self.noise = seed;
    }

    fn cell(&self, p: P) -> usize {
        let ix = (((p.0 - self.x0) / STEP).floor().max(0.0) as usize).min(self.nx - 1);
        let iy = (((p.1 - self.y0) / STEP).floor().max(0.0) as usize).min(self.ny - 1);
        iy * self.nx + ix
    }

    fn centre(&self, c: usize) -> P {
        (
            self.x0 + ((c % self.nx) as f32 + 0.5) * STEP,
            self.y0 + ((c / self.nx) as f32 + 0.5) * STEP,
        )
    }

    fn free(&self, c: usize, start: P, goal: P) -> bool {
        let p = self.centre(c);
        let near =
            d2(p, start) < NEAR_RADIUS * NEAR_RADIUS || d2(p, goal) < NEAR_RADIUS * NEAR_RADIUS;
        self.clear[c] >= if near { NEAR_CLEAR } else { self.min_clear }
            && self.eff.iter().all(|b| d2(p, (b.0, b.1)) >= b.2 * b.2)
    }

    /// A* from the start cell to the goal cell; the cell centres go to `self.raw`.
    fn search(&mut self, start: P, goal: P, corner_cut: bool) -> bool {
        self.stamp += 1;
        self.open.clear();
        self.raw.clear();
        let (sc, gc) = (self.cell(start), self.cell(goal));
        if !self.free(gc, start, goal) {
            return false;
        }
        let gp = self.centre(gc);
        let h = |p: P| {
            let (dx, dy) = ((p.0 - gp.0).abs(), (p.1 - gp.1).abs());
            dx.max(dy) + 0.414 * dx.min(dy)
        };
        self.g[sc] = 0.0;
        self.seen[sc] = self.stamp;
        self.from[sc] = sc as u32;
        self.open.push(Reverse(((h(self.centre(sc)) * 64.0) as u32, sc as u32)));
        while let Some(Reverse((_, c))) = self.open.pop() {
            let c = c as usize;
            if self.done[c] == self.stamp {
                continue;
            }
            self.done[c] = self.stamp;
            if c == gc {
                let mut at = c;
                loop {
                    self.raw.push(self.centre(at));
                    if at == sc {
                        break;
                    }
                    at = self.from[at] as usize;
                }
                self.raw.reverse();
                return true;
            }
            let (ix, iy) = ((c % self.nx) as isize, (c / self.nx) as isize);
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                let (jx, jy) = (ix + dx, iy + dy);
                if jx < 0 || jy < 0 || jx >= self.nx as isize || jy >= self.ny as isize {
                    continue;
                }
                let j = jy as usize * self.nx + jx as usize;
                if self.done[j] == self.stamp || !self.free(j, start, goal) {
                    continue;
                }
                let diagonal = dx != 0 && dy != 0;
                if diagonal && !corner_cut {
                    let (a, b) =
                        (iy as usize * self.nx + jx as usize, jy as usize * self.nx + ix as usize);
                    if !self.free(a, start, goal) || !self.free(b, start, goal) {
                        continue;
                    }
                }
                // Prefer the middle of aisles.
                let mut pen = (1.3 - self.clear[j]).max(0.0) * 1.6;
                if self.crowded {
                    pen += CROWD_COST * self.crowd[j];
                }
                if self.noise != 0 {
                    let h = (j as u32 ^ self.noise).wrapping_mul(0x9E37_79B1);
                    pen += 0.3 * ((h >> 8) & 0xFFFF) as f32 / 65536.0;
                }
                let g = self.g[c] + STEP * if diagonal { 1.414 } else { 1.0 } * (1.0 + pen);
                if self.seen[j] != self.stamp || g < self.g[j] {
                    self.seen[j] = self.stamp;
                    self.g[j] = g;
                    self.from[j] = c as u32;
                    let f = g + h(self.centre(j));
                    self.open.push(Reverse(((f * 64.0) as u32, j as u32)));
                }
            }
        }
        false
    }

    /// Route from `start` to `goal`, written to `out` (cleared first). Returns whether
    /// there is one. See [`plan`].
    pub fn plan_into(
        &mut self,
        hall: &Hall,
        start: P,
        goal: P,
        blockers: &[Blocker],
        out: &mut Vec<P>,
    ) -> bool {
        out.clear();
        let inside = |p: P| p.0.abs() < hall.size.0 / 2.0 && p.1.abs() < hall.size.1 / 2.0;
        if !(inside(start) && inside(goal)) {
            return false;
        }
        // A blocker next to the start must not shut the robot in: its disc is cut
        // back to just short of the start.
        // Going round a robot may take a narrower gap than driving in an empty hall.
        self.min_clear = if blockers.is_empty() { MIN_CLEAR } else { TIGHT_CLEAR };
        self.eff.clear();
        for &(x, y, r) in blockers {
            let dist = d2(start, (x, y)).sqrt();
            self.eff.push((x, y, r.min((dist - 0.12).max(0.45))));
        }
        if !self.search(start, goal, false) && !self.search(start, goal, true) {
            return false;
        }
        // Raw cell centres, with the true ends.
        let mut pts = std::mem::take(&mut self.a);
        pts.clear();
        pts.push(start);
        let n = self.raw.len();
        pts.extend_from_slice(&self.raw[1.min(n)..n.saturating_sub(1).max(1.min(n))]);
        pts.push(goal);
        // Straighten: from each point the farthest one that is visible.
        let mut straight = std::mem::take(&mut self.b);
        straight.clear();
        straight.push(pts[0]);
        let (mut i, last) = (0, pts.len() - 1);
        while i < last {
            let mut j = last;
            while j > i + 1 && !self.line_clear(hall, pts[i], pts[j], SMOOTH_CLEAR) {
                j -= 1;
            }
            straight.push(pts[j]);
            i = j;
        }
        // Spacing of at most 2 m, so that the lane can follow the aisle.
        pts.clear();
        pts.push(straight[0]);
        for w in straight.windows(2) {
            let len = d2(w[0], w[1]).sqrt();
            let k = if len > 2.6 { (len / 2.0).ceil() as usize } else { 1 };
            for m in 1..=k {
                pts.push(lerp(w[0], w[1], m as f32 / k as f32));
            }
        }
        // Keep right.
        straight.clear();
        straight.push(pts[0]);
        for i in 1..pts.len().saturating_sub(1) {
            let at = *straight.last().unwrap();
            let (d_in, d_out) = (unit(pts[i - 1], pts[i]), unit(pts[i], pts[i + 1]));
            let (n_in, n_out) = ((d_in.1, -d_in.0), (d_out.1, -d_out.0));
            let m = (n_in.0 + n_out.0, n_in.1 + n_out.1);
            let ml = m.0.hypot(m.1);
            let m = if ml < 1e-3 { n_in } else { (m.0 / ml, m.1 / ml) };
            let scale = 1.0 / (m.0 * n_in.0 + m.1 * n_in.1).max(0.5);
            let mut chosen = pts[i];
            for off in [LANE, 0.3, 0.2, 0.1] {
                let p = (pts[i].0 + m.0 * off * scale, pts[i].1 + m.1 * off * scale);
                if hall.clearance(p.0, p.1) >= 0.68
                    && self.line_clear(hall, at, p, 0.54)
                    && self.line_clear(hall, p, pts[i + 1], 0.54)
                {
                    chosen = p;
                    break;
                }
            }
            straight.push(chosen);
        }
        straight.push(*pts.last().unwrap());
        // Chamfer the corners.
        out.push(straight[0]);
        for i in 1..straight.len() - 1 {
            let (a, v, b) = (straight[i - 1], straight[i], straight[i + 1]);
            let (d_in, d_out) = (unit(a, v), unit(v, b));
            let turn = (d_in.0 * d_out.0 + d_in.1 * d_out.1).clamp(-1.0, 1.0).acos();
            let (l_in, l_out) = (d2(a, v).sqrt(), d2(v, b).sqrt());
            let cut = 0.6f32.min(0.45 * l_in).min(0.45 * l_out);
            if turn > 0.5 && cut > 0.1 {
                let p = (v.0 - d_in.0 * cut, v.1 - d_in.1 * cut);
                let q = (v.0 + d_out.0 * cut, v.1 + d_out.1 * cut);
                if self.line_clear(hall, p, q, 0.5) {
                    out.push(p);
                    out.push(q);
                    continue;
                }
            }
            out.push(v);
        }
        out.push(*straight.last().unwrap());
        out.dedup_by(|a, b| d2(*a, *b) < 0.05 * 0.05);
        // The ends are exactly the start and the goal.
        out[0] = start;
        if out.len() < 2 {
            out.push(goal);
        }
        *out.last_mut().unwrap() = goal;
        self.a = pts;
        self.b = straight;
        true
    }

    /// Whether the line keeps `thr` (or the lesser clearance of its ends) from solids
    /// and out of the blockers.
    fn line_clear(&self, hall: &Hall, a: P, b: P, thr: f32) -> bool {
        let thr = thr.min(hall.clearance(a.0, a.1)).min(hall.clearance(b.0, b.1)) - 0.02;
        let len = d2(a, b).sqrt();
        let n = (len / 0.12).ceil().max(1.0) as usize;
        (0..=n).all(|k| {
            let p = lerp(a, b, k as f32 / n as f32);
            hall.clearance(p.0, p.1) >= thr
                && self.eff.iter().all(|e| d2(p, (e.0, e.1)) >= e.2 * e.2)
        })
    }
}

/// A route for the centre of a robot from `start` to `goal`: points `[start, .., goal]`,
/// at least `MIN_CLEAR` (about 0.5 m) from every solid except near the ends, and out of
/// the `blockers`. `None` if there is no way: goal inside a solid, shut in, or occupied.
/// Builds the grid on every call; use a [`Planner`] to plan many routes in a hall.
pub fn plan(hall: &Hall, start: P, goal: P, blockers: &[Blocker]) -> Option<Vec<P>> {
    let mut out = Vec::new();
    Planner::new(hall).plan_into(hall, start, goal, blockers, &mut out).then_some(out)
}

// --- driver --------------------------------------------------------------------

/// Cruise speed, m/s (the robot can do 1.5).
pub const CRUISE: f32 = 1.2;
/// Deceleration the speed profile plans for, m/s2. On wet floor robots slide past.
const DECEL: f32 = 0.5;
/// Lateral acceleration allowed in curves, m/s2.
const LATERAL: f32 = 0.8;
/// Largest increase and decrease of the commanded speed, m/s2.
const SLEW_UP: f32 = 1.0;
const SLEW_DOWN: f32 = 1.5;
/// A goal counts as reached this close, m.
const GOAL_RADIUS: f32 = 0.5;
/// Speed the profile wants at the goal, m/s.
const END_SPEED: f32 = 0.3;
/// Centre distance to keep from a robot ahead, and from a robot to give way to, m.
const GAP: f32 = 1.15;
const YIELD_GAP: f32 = 2.0;
/// A robot closer than this to the route ahead is in the way, m.
const CORRIDOR: f32 = 0.7;
/// Distance at which robots pass each other, m: a robot nearer than this to the
/// route ahead makes us swerve.
const SWERVE_WIDTH: f32 = 1.0;
/// Seconds without moving before the first recovery, and between recoveries; after
/// `GIVE_UP` the robot takes a new goal.
const STUCK: f32 = 3.0;
const GIVE_UP: f32 = 12.0;
/// Goals are at least this far from the robot, m.
const MIN_GOAL_DISTANCE: f32 = 4.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    /// Standing at a goal for this long, s.
    Dwell(f32),
    Drive,
    /// Backing up for this long, s.
    Reverse(f32),
}

#[derive(Clone, Debug)]
struct Driver {
    rng: Rng,
    mode: Mode,
    route: Vec<P>,
    /// Speed allowed at each route point, m/s.
    vlim: Vec<f32>,
    seg: usize,
    goal: P,
    reached: u64,
    stuck: f32,
    recoveries: u32,
    replan_cooldown: f32,
    /// Last commanded speed.
    lin: f32,
    /// Integral of the yaw-rate error, rad/s.
    yaw_i: f32,
    /// Sideways shift of the path being followed, m, left positive: swerving round
    /// robots in the way.
    shift: f32,
    /// The robot that is making this one wait, if any.
    waiting_for: Option<usize>,
}

/// One driver per robot of a world. The rules:
///
/// 1. Keep right: routes run in the right-hand lane of aisles, so opposite traffic
///    passes. Corners are cut with a chamfer and taken slowly.
/// 2. Keep distance: a robot ahead in the way (within 0.85 m of the route ahead, now or
///    in 0.8 s) limits the speed so that the robot can stop `GAP` behind it, at 0.5 m/s2;
///    a robot ahead that moves the same way is followed at its speed.
/// 3. Give way: for a robot that is stopped, or that comes towards or across and has
///    the lower index, the stopping distance is `YIELD_GAP`; the lower index goes on
///    without braking for a robot that moves.
/// 4. Blocked for 3 s (not moving, not turning): plan again with the stopped robots
///    nearby as obstacles; if the blocker has the lower index back up for about a
///    second first. Every 3 s more the same; after 12 s take a new goal. A goal that
///    another robot stands on is replaced by a new one when we are within 3 m.
#[derive(Clone, Debug)]
pub struct Traffic {
    planner: Planner,
    drivers: Vec<Driver>,
    commands: Vec<Command>,
    pos: Vec<P>,
    vel: Vec<P>,
    blockers: Vec<Blocker>,
    tmp: Vec<P>,
    abandoned: u64,
}

impl Traffic {
    pub fn new(world: &World, seed: u64) -> Self {
        let n = world.robots().len();
        let planner = Planner::new(world.hall());
        let drivers = (0..n)
            .map(|i| {
                let mut rng = Rng::new(mix(seed ^ mix(0x7AFF + i as u64)));
                let wait = rng.range(0.0, 1.0);
                Driver {
                    rng,
                    mode: Mode::Dwell(wait),
                    route: Vec::with_capacity(64),
                    vlim: Vec::with_capacity(64),
                    seg: 0,
                    goal: (world.robot(i).x, world.robot(i).y),
                    reached: 0,
                    stuck: 0.0,
                    recoveries: 0,
                    replan_cooldown: 0.0,
                    lin: 0.0,
                    yaw_i: 0.0,
                    shift: 0.0,
                    waiting_for: None,
                }
            })
            .collect();
        Self {
            planner,
            drivers,
            commands: vec![Command::default(); n],
            pos: vec![(0.0, 0.0); n],
            vel: vec![(0.0, 0.0); n],
            blockers: Vec::with_capacity(16),
            tmp: Vec::with_capacity(64),
            abandoned: 0,
        }
    }

    /// The route of a robot, `[where it was when planned, .., goal]`.
    pub fn route(&self, robot: usize) -> &[P] {
        &self.drivers[robot].route
    }

    pub fn goal(&self, robot: usize) -> P {
        self.drivers[robot].goal
    }

    /// Goals reached by all robots.
    pub fn goals_reached(&self) -> u64 {
        self.drivers.iter().map(|d| d.reached).sum()
    }

    /// Goals reached by one robot.
    pub fn robot_goals(&self, robot: usize) -> u64 {
        self.drivers[robot].reached
    }

    /// Goals given up because another robot stood on them.
    pub fn goals_abandoned(&self) -> u64 {
        self.abandoned
    }

    /// Seconds this robot has not moved while it wanted to.
    pub fn stuck_time(&self, robot: usize) -> f32 {
        self.drivers[robot].stuck
    }

    /// Whether the robot is standing at a goal on purpose.
    pub fn dwelling(&self, robot: usize) -> bool {
        matches!(self.drivers[robot].mode, Mode::Dwell(_))
    }

    /// The robot that is making this one wait, if any.
    pub fn waiting_for(&self, robot: usize) -> Option<usize> {
        self.drivers[robot].waiting_for
    }

    fn observe(&mut self, world: &World) {
        for (i, r) in world.robots().iter().enumerate() {
            let (s, c) = r.yaw.sin_cos();
            let (vx, vy) = r.com_velocity();
            self.pos[i] = (r.x, r.y);
            self.vel[i] = (c * vx - s * vy, s * vx + c * vy);
        }
    }

    /// Send a robot to a given goal now (for tests and experiments). Plans round
    /// robots with an empty battery; returns whether there is a route.
    pub fn set_goal(&mut self, world: &World, robot: usize, goal: P) -> bool {
        self.observe(world);
        self.fill_blockers(robot, world, false);
        let d = &mut self.drivers[robot];
        let ok = self.planner.plan_into(
            world.hall(),
            self.pos[robot],
            goal,
            &self.blockers,
            &mut self.tmp,
        );
        if ok {
            std::mem::swap(&mut d.route, &mut self.tmp);
            d.goal = goal;
            d.mode = Mode::Drive;
            d.stuck = 0.0;
            d.recoveries = 0;
            set_profile(d);
        }
        ok
    }

    /// Commands for the next control step. Call once per [`World::step`].
    pub fn commands(&mut self, world: &World) -> &[Command] {
        let n = self.drivers.len();
        assert_eq!(world.robots().len(), n);
        self.observe(world);
        for i in 0..n {
            self.commands[i] = self.drive(i, world);
        }
        &self.commands
    }

    /// Robots to plan round: those with an empty battery wherever they are, and, if
    /// `near`, those that stand still within 2.5 m.
    fn fill_blockers(&mut self, i: usize, world: &World, near: bool) {
        self.blockers.clear();
        for j in 0..self.pos.len() {
            if j == i {
                continue;
            }
            let close = d2(self.pos[i], self.pos[j]) < 2.5 * 2.5;
            let still = self.vel[j].0.hypot(self.vel[j].1) < 0.25;
            if world.robot(j).battery.cut_off || (near && close && still) {
                self.blockers.push((self.pos[j].0, self.pos[j].1, BLOCKER_RADIUS));
            }
        }
    }

    /// Plan a new route to the goal. Returns whether it worked.
    fn replan(&mut self, i: usize, world: &World, near: bool) -> bool {
        self.fill_blockers(i, world, near);
        let d = &mut self.drivers[i];
        let ok = self.planner.plan_into(
            world.hall(),
            self.pos[i],
            d.goal,
            &self.blockers,
            &mut self.tmp,
        );
        if ok {
            std::mem::swap(&mut d.route, &mut self.tmp);
            set_profile(d);
        }
        ok
    }

    fn new_goal(&mut self, i: usize, world: &World) {
        let hall = world.hall();
        self.fill_blockers(i, world, false);
        let d = &mut self.drivers[i];
        d.stuck = 0.0;
        d.recoveries = 0;
        d.waiting_for = None;
        self.planner.set_crowd(&self.pos);
        self.planner.set_noise(d.rng.next_u64() as u32 | 1);
        for _ in 0..30 {
            let g = (d.rng.range(-0.5, 0.5) * hall.size.0, d.rng.range(-0.5, 0.5) * hall.size.1);
            if hall.clearance(g.0, g.1) < 0.8
                || d2(g, self.pos[i]) < MIN_GOAL_DISTANCE * MIN_GOAL_DISTANCE
            {
                continue;
            }
            if self.planner.plan_into(hall, self.pos[i], g, &self.blockers, &mut self.tmp) {
                std::mem::swap(&mut d.route, &mut self.tmp);
                d.goal = g;
                d.mode = Mode::Drive;
                d.lin = d.lin.max(0.0);
                set_profile(d);
                break;
            }
        }
        self.planner.clear_crowd();
        self.planner.set_noise(0);
        if d.mode != Mode::Drive {
            d.mode = Mode::Dwell(1.0);
        }
    }

    fn drive(&mut self, i: usize, world: &World) -> Command {
        let dt = CONTROL_STEP;
        let robot = world.robot(i);
        let p = self.pos[i];
        let speed = self.vel[i].0.hypot(self.vel[i].1);
        if robot.battery.cut_off {
            self.drivers[i].lin = 0.0;
            return Command::default();
        }
        self.drivers[i].replan_cooldown = (self.drivers[i].replan_cooldown - dt).max(0.0);
        match self.drivers[i].mode {
            Mode::Dwell(t) => {
                let d = &mut self.drivers[i];
                d.lin = 0.0;
                d.waiting_for = None;
                if t <= dt {
                    if d.route.len() >= 2 {
                        d.mode = Mode::Drive;
                    } else {
                        self.new_goal(i, world);
                    }
                    return Command::default();
                }
                d.mode = Mode::Dwell(t - dt);
                // Turn towards the next goal meanwhile.
                if d.route.len() >= 2 && speed < 0.3 {
                    let at = d.route[1];
                    let alpha = wrap_angle((at.1 - p.1).atan2(at.0 - p.0) - robot.yaw);
                    if alpha.abs() > 0.2 {
                        return Command { linear: 0.0, angular: (2.0 * alpha).clamp(-1.0, 1.0) };
                    }
                }
                return Command::default();
            }
            Mode::Reverse(t) => {
                // Back up unless something is right behind.
                let (s, c) = robot.yaw.sin_cos();
                let behind = (p.0 - 0.9 * c, p.1 - 0.9 * s);
                let blocked = world.hall().clearance(behind.0, behind.1) < 0.5
                    || (0..self.pos.len()).any(|j| j != i && d2(self.pos[j], behind) < 0.8 * 0.8);
                if t <= dt || blocked {
                    self.drivers[i].mode = Mode::Drive;
                    self.drivers[i].lin = 0.0;
                    self.replan(i, world, true);
                } else {
                    self.drivers[i].mode = Mode::Reverse(t - dt);
                }
                return Command { linear: -0.35, angular: 0.0 };
            }
            Mode::Drive => {}
        }

        // Goal reached, or occupied by a robot that is standing still.
        let to_goal = d2(p, self.drivers[i].goal).sqrt();
        if to_goal < GOAL_RADIUS {
            let d = &mut self.drivers[i];
            d.reached += 1;
            let dwell = d.rng.range(0.5, 1.5);
            self.new_goal(i, world);
            // The next route is ready; stand here for a while and turn to it.
            self.drivers[i].mode = Mode::Dwell(dwell);
            return Command::default();
        }
        if to_goal < 3.0 {
            let goal = self.drivers[i].goal;
            let occupied = (0..self.pos.len()).any(|j| {
                j != i
                    && d2(self.pos[j], goal) < 0.9 * 0.9
                    && self.vel[j].0.hypot(self.vel[j].1) < 0.3
            });
            if occupied {
                self.abandoned += 1;
                self.new_goal(i, world);
                return Command::default();
            }
        }

        // Where on the route are we?
        let (cross, target, plain, kappa, lookahead) = {
            let d = &mut self.drivers[i];
            let n = d.route.len();
            let mut best = (f32::INFINITY, d.seg);
            for k in d.seg..(d.seg + 3).min(n - 1) {
                let (a, b) = (d.route[k], d.route[k + 1]);
                let ab = (b.0 - a.0, b.1 - a.1);
                let l2 = (ab.0 * ab.0 + ab.1 * ab.1).max(1e-9);
                let t = (((p.0 - a.0) * ab.0 + (p.1 - a.1) * ab.1) / l2).clamp(0.0, 1.0);
                let dist = d2(p, lerp(a, b, t));
                if dist <= best.0 + 1e-6 {
                    best = (dist, k);
                }
            }
            d.seg = best.1;
            let cross = best.0.sqrt();
            // Pure pursuit target.
            let l = (0.6 + 0.6 * speed).clamp(0.7, 1.5);
            let (mut left, mut at, mut k) = (l, p, d.seg);
            loop {
                let b = d.route[k + 1];
                let seg_len = d2(at, b).sqrt();
                if seg_len >= left || k + 2 >= n {
                    let t = if seg_len > 1e-6 { (left / seg_len).min(1.0) } else { 1.0 };
                    at = lerp(at, b, t);
                    break;
                }
                left -= seg_len;
                at = b;
                k += 1;
            }
            let plain = {
                let (s, c) = robot.yaw.sin_cos();
                let (dx, dy) = (at.0 - p.0, at.1 - p.1);
                (c * dx + s * dy, -s * dx + c * dy)
            };
            if d.shift != 0.0 {
                let (a, b) = (d.route[k], d.route[k + 1]);
                let dir = unit(a, b);
                let mut shift = d.shift;
                while shift.abs() > 0.05
                    && world.hall().clearance(at.0 - dir.1 * shift, at.1 + dir.0 * shift) < 0.5
                {
                    shift *= 0.7;
                }
                at = (at.0 - dir.1 * shift, at.1 + dir.0 * shift);
            }
            let (s, c) = robot.yaw.sin_cos();
            let (dx, dy) = (at.0 - p.0, at.1 - p.1);
            let (tx, ty) = (c * dx + s * dy, -s * dx + c * dy);
            let kappa = 2.0 * ty / (tx * tx + ty * ty).max(0.01);
            (cross, (tx, ty), plain, kappa, l)
        };
        let _ = lookahead;
        if cross > 1.5 && self.drivers[i].replan_cooldown == 0.0 {
            self.drivers[i].replan_cooldown = 2.0;
            if self.replan(i, world, false) {
                self.drivers[i].seg = 0;
            }
        }
        let alpha = target.1.atan2(target.0);
        let alpha_plain = plain.1.atan2(plain.0);

        // Speed from the route.
        let d = &self.drivers[i];
        let n = d.route.len();
        let next = d.route[d.seg + 1];
        let to_next = d2(p, next).sqrt();
        let mut allowed =
            CRUISE.min((d.vlim[d.seg + 1] * d.vlim[d.seg + 1] + 2.0 * DECEL * to_next).sqrt());
        if d.seg + 2 == n {
            // The last point is the goal.
            allowed = allowed.min(
                (END_SPEED * END_SPEED + 2.0 * DECEL * (to_goal - GOAL_RADIUS).max(0.0)).sqrt(),
            );
        }
        allowed = allowed.min((LATERAL / kappa.abs().max(1e-3)).sqrt());

        // Other robots.
        let horizon = (2.5 + speed * speed).min(7.0);
        let mut waiting_for = None;
        let mut worst = allowed;
        // The nearest robot that is not ahead of us going our way, but near our route:
        // distance along it, and which side (left positive).
        let mut swerve: Option<(f32, f32)> = None;
        let ahead = Ahead { route: &d.route, seg: d.seg, from: p };
        for j in 0..self.pos.len() {
            if j == i || d2(p, self.pos[j]) > (horizon + 1.5) * (horizon + 1.5) {
                continue;
            }
            let vj = self.vel[j];
            let (s_wide, dir_wide, lat_wide) =
                ahead.hit(self.pos[j], vj, &[0.0, 0.8, 1.6], SWERVE_WIDTH, 0.0, 4.5);
            if s_wide.is_finite()
                && vj.0 * dir_wide.0 + vj.1 * dir_wide.1 < 0.15
                && swerve.is_none_or(|(s0, _)| s_wide < s0)
            {
                swerve = Some((s_wide, lat_wide));
            }
            let (s_hit, dir_hit, _) =
                ahead.hit(self.pos[j], vj, &[0.0, 0.8, 1.6, 2.4], CORRIDOR, d.shift, horizon);
            if !s_hit.is_finite() {
                continue;
            }
            let sp_j = vj.0.hypot(vj.1);
            let along = vj.0 * dir_hit.0 + vj.1 * dir_hit.1;
            let limit = if along > 0.15 {
                (along * along + 2.0 * DECEL * (s_hit - GAP).max(0.0)).sqrt()
            } else if sp_j > 0.15 && i < j {
                // The lower index goes on, and only brakes for what is about to be hit.
                let (s_near, _, _) =
                    ahead.hit(self.pos[j], vj, &[0.0, 0.8], CORRIDOR, d.shift, horizon);
                (2.0 * DECEL * (s_near - GAP).max(0.0)).sqrt()
            } else {
                let gap = if sp_j > 0.15 { YIELD_GAP } else { GAP };
                (2.0 * DECEL * (s_hit - gap).max(0.0)).sqrt()
            };
            if limit < worst {
                worst = limit;
                waiting_for = Some(j);
            }
        }
        let waiting_for = if worst < allowed - 0.05 { waiting_for } else { None };
        self.drivers[i].waiting_for = waiting_for;
        {
            let d = &mut self.drivers[i];
            // Pass at SWERVE_WIDTH, on the right when it is not clear which side.
            let want = match swerve {
                Some((_, lat)) if lat > -0.25 => (lat - SWERVE_WIDTH).max(-1.0),
                Some((_, lat)) => (lat + SWERVE_WIDTH).min(1.0),
                None => 0.0,
            };
            d.shift += (want - d.shift).clamp(-0.03, 0.03);
        }
        // Held up by a robot that is not going anywhere (and is not waiting for us): go
        // round it.
        let mutual = waiting_for.is_some_and(|j| self.drivers[j].waiting_for == Some(i));
        if let Some(j) = waiting_for {
            let still = self.vel[j].0.hypot(self.vel[j].1) < 0.15
                && !matches!(self.drivers[j].mode, Mode::Dwell(_));
            if worst < 0.15
                && speed < 0.3
                && still
                && !mutual
                && self.drivers[i].replan_cooldown == 0.0
            {
                self.drivers[i].replan_cooldown = 1.5;
                self.replan(i, world, true);
                return Command::default();
            }
        }
        let d = &mut self.drivers[i];
        let want = worst.min((1.3 - 1.5 * cross).max(0.3));

        // Command: slew, steer.
        let lin = if want > d.lin {
            (d.lin + SLEW_UP * dt).min(want)
        } else {
            (d.lin - SLEW_DOWN * dt).max(want)
        };
        d.lin = lin;
        let d = &mut self.drivers[i];
        let on_the_spot =
            alpha_plain.abs() > TURN_ON_SPOT || (speed < 0.3 && alpha_plain.abs() > 0.6);
        let command = if on_the_spot {
            d.lin = 0.0;
            d.yaw_i = 0.0;
            Command { linear: 0.0, angular: (2.0 * alpha_plain).clamp(-1.0, 1.0) }
        } else {
            let v = lin * alpha.cos().max(0.25);
            // A little speed is needed to steer by curvature.
            let wanted = if want > 0.05 { (kappa * v.max(0.2)).clamp(-1.5, 1.5) } else { 0.0 };
            // The robot turns less than asked (scrub, payload): a gyro loop makes up for it.
            let error = wanted - robot.yaw_rate;
            d.yaw_i = (d.yaw_i + 1.5 * error * dt).clamp(-1.0, 1.0);
            Command { linear: v, angular: (wanted + 0.5 * error + d.yaw_i).clamp(-2.0, 2.0) }
        };

        // Stuck?
        if speed < 0.1 && robot.yaw_rate.abs() < 0.3 && want < CRUISE {
            d.stuck += dt;
        } else if speed > 0.25 {
            d.stuck = 0.0;
            d.recoveries = 0;
        }
        let lower = d.waiting_for.is_some_and(|j| j < i);
        let first = if lower && mutual {
            0.4
        } else if lower {
            0.5 * STUCK
        } else {
            STUCK
        };
        if d.stuck > first + STUCK * d.recoveries as f32 {
            d.recoveries += 1;

            if d.stuck > GIVE_UP {
                self.new_goal(i, world);
            } else {
                if lower {
                    self.drivers[i].mode = Mode::Reverse(1.0 + 0.5 * self.drivers[i].rng.unit());
                } else if self.replan(i, world, true) {
                    self.drivers[i].seg = 0;
                }
            }
        }
        command
    }
}

/// Where robot `q`, moving at `vq`, is in the way of the route from `p` (which is on
/// segment `seg`) within `horizon` metres: the distance along the route and the
/// direction of the route there, for the first of the positions it is expected to
/// have after each of `times` seconds that is within `CORRIDOR` of the route.
#[derive(Clone, Copy)]
struct Ahead<'a> {
    route: &'a [P],
    seg: usize,
    from: P,
}

impl Ahead<'_> {
    fn hit(
        &self,
        q: P,
        vq: P,
        times: &[f32],
        width: f32,
        shift: f32,
        horizon: f32,
    ) -> (f32, P, f32) {
        let (route, seg, p) = (self.route, self.seg, self.from);
        let (mut best, mut dir_best, mut lat_best) = (f32::INFINITY, (1.0, 0.0), 0.0);
        for &t in times {
            let q = (q.0 + t * vq.0, q.1 + t * vq.1);
            let (mut acc, mut a, mut k) = (0.0, p, seg);
            while k + 1 < route.len() && acc < horizon {
                let b = route[k + 1];
                let len = d2(a, b).sqrt();
                if len > 1e-4 {
                    let dir = ((b.0 - a.0) / len, (b.1 - a.1) / len);
                    let rel = (q.0 - a.0, q.1 - a.1);
                    let raw = rel.0 * dir.0 + rel.1 * dir.1;
                    if raw >= 0.0 || acc > 0.0 {
                        let along = raw.clamp(0.0, len);
                        let lat = dir.0 * rel.1 - dir.1 * rel.0;
                        let off = (rel.0 - dir.0 * along).hypot(rel.1 - dir.1 * along);
                        let eff = if raw == along { (lat - shift).abs() } else { off };
                        if eff < width && acc + along < best {
                            best = acc + along;
                            dir_best = dir;
                            lat_best = lat;
                        }
                    }
                }
                acc += len;
                a = b;
                k += 1;
            }
        }
        (best, dir_best, lat_best)
    }
}

/// Speed limits at the points of the route: corners slow, the end slowest, and
/// from the end backwards what the deceleration allows.
fn set_profile(d: &mut Driver) {
    let n = d.route.len();
    d.seg = 0;
    d.vlim.clear();
    d.vlim.resize(n, CRUISE);
    d.vlim[n - 1] = END_SPEED;
    for i in 1..n - 1 {
        let (a, b, c) = (d.route[i - 1], d.route[i], d.route[i + 1]);
        let (u, v) = (unit(a, b), unit(b, c));
        let turn = (u.0 * v.0 + u.1 * v.1).clamp(-1.0, 1.0).acos();
        d.vlim[i] = (CRUISE * (1.0 - turn / 2.2)).clamp(0.3, CRUISE);
    }
    for i in (0..n - 1).rev() {
        let len = d2(d.route[i], d.route[i + 1]).sqrt();
        let next = d.vlim[i + 1];
        d.vlim[i] = d.vlim[i].min((next * next + 2.0 * DECEL * len).sqrt());
    }
}

// --- measuring -------------------------------------------------------------------

/// Statistics of a run of a fleet, collected one control step at a time.
#[derive(Clone, Debug)]
pub struct FleetStats {
    pub robots: usize,
    pub steps: u64,
    moving_speed_sum: f64,
    moving_steps: u64,
    /// Seconds each robot has been stopped without being at a goal.
    stopped: Vec<f32>,
    pub max_blocked_share: f32,
    pub ever_blocked: Vec<bool>,
    /// Contacts that began, counted once for a solid or wall and once for each of the
    /// two robots in a robot-robot contact.
    pub robot_contacts: u64,
    pub solid_contacts: u64,
    pub peak_force: f32,
    /// Robot-steps spent slowed by another robot, and standing at a goal.
    pub waiting_steps: u64,
    pub dwell_steps: u64,
    previous: Vec<(usize, Other)>,
    current: Vec<(usize, Other)>,
}

impl FleetStats {
    pub fn new(robots: usize) -> Self {
        Self {
            robots,
            steps: 0,
            moving_speed_sum: 0.0,
            moving_steps: 0,
            stopped: vec![0.0; robots],
            max_blocked_share: 0.0,
            ever_blocked: vec![false; robots],
            robot_contacts: 0,
            solid_contacts: 0,
            peak_force: 0.0,
            waiting_steps: 0,
            dwell_steps: 0,
            previous: Vec::new(),
            current: Vec::new(),
        }
    }

    /// Call after each [`World::step`].
    pub fn observe(&mut self, world: &World, traffic: &Traffic) {
        self.steps += 1;
        let mut blocked = 0;
        let mut alive = 0;
        for (i, r) in world.robots().iter().enumerate() {
            if r.battery.cut_off {
                continue;
            }
            alive += 1;
            if traffic.dwelling(i) {
                self.dwell_steps += 1;
            } else if traffic.waiting_for(i).is_some() {
                self.waiting_steps += 1;
            }
            let (vx, vy) = r.com_velocity();
            let speed = vx.hypot(vy);
            if speed > 0.1 {
                self.moving_speed_sum += speed as f64;
                self.moving_steps += 1;
            }
            if speed < 0.1 && !traffic.dwelling(i) {
                self.stopped[i] += CONTROL_STEP;
            } else if speed >= 0.1 {
                self.stopped[i] = 0.0;
            }
            if self.stopped[i] > 30.0 {
                blocked += 1;
                self.ever_blocked[i] = true;
            }
        }
        if alive > 0 {
            self.max_blocked_share = self.max_blocked_share.max(blocked as f32 / alive as f32);
        }
        self.current.clear();
        for c in world.contacts() {
            self.peak_force = self.peak_force.max(c.peak_force);
            self.current.push((c.robot, c.other));
            if !self.previous.contains(&(c.robot, c.other)) {
                match c.other {
                    Other::Robot(_) => self.robot_contacts += 2,
                    _ => self.solid_contacts += 1,
                }
            }
        }
        std::mem::swap(&mut self.previous, &mut self.current);
    }

    /// Mean speed of robots that move (above 0.1 m/s), m/s.
    pub fn mean_moving_speed(&self) -> f32 {
        (self.moving_speed_sum / self.moving_steps.max(1) as f64) as f32
    }

    /// Contacts per robot and minute.
    pub fn contacts_per_robot_minute(&self) -> f32 {
        let minutes = self.steps as f32 * CONTROL_STEP / 60.0;
        (self.robot_contacts + self.solid_contacts) as f32
            / (self.robots as f32 * minutes).max(1e-6)
    }

    /// Seconds robot `i` has been stopped away from a goal.
    pub fn stopped_time(&self, i: usize) -> f32 {
        self.stopped[i]
    }
}
