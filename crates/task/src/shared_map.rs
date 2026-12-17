//! The shared map of phase 5 (docs/SHARED_MAP.md): robots report what they felt about the floor
//! at the places they passed, and the reports of a group of robots are fused into a grid of
//! beliefs that a driver can read for the points of its route ahead.
//!
//! **Where the information comes from, and nowhere else.**
//! * A *report* is made from the robot's own sensor readings only (13 numbers per control
//!   step: odometry, wheel speeds, motor currents, previous action; see [`WINDOW_FEATURES`]) in
//!   the window from 2 s before to 2 s after the moment `tau` at which the robot was at the
//!   place reported ([`Hindsight`]). It exists 2 s after `tau`, is then delayed by a time
//!   drawn from `Dirt::delay` (0.2 to 1 s), is lost with probability `Dirt::loss` (5%) and
//!   carries a position with an error of `Dirt::pos_sigma` (3 cm). The map is changed by nothing
//!   but such reports, applied at their arrival time in the order of arrival, then of making
//!   (which is the order of the robot indices): [`MapWorld::update`] does not get the floor.
//! * In [`Mode::Oracle`] (driver E*) the map is instead written from the true grip of the cells
//!   around every robot at every step, no delay or loss; it fades like the real one. That needs
//!   the floor and is a separate function ([`MapWorld::update_oracle`]).
//! * A robot that is replaced after an incident has a new body, so the readings of its window
//!   and the reports not yet made are gone; the map belongs to the group's job and continues.
//!   The same holds for a group of one (E-own): its map continues, with only its own reports.
//!
//! **What a report says.** The log-odds of the hindsight sensor's probability of slippery floor
//! minus those of its base rate: the evidence of the readings, not an opinion. Driving steadily
//! over a wet floor feels like driving over a dry one, so the sensor says "base rate" and the
//! report is zero. Readings of one pass overlap in time; a robot's reports to one cell within
//! `PASS_S` seconds count once, the one with the most evidence.
//!
//! **Fusion.** Per cell the sum of the evidence (weighted by the kernel `exp(-d^2/2 sigma^2)` of
//! the distance of the report to the cell and by a gain) and the sum of its size ("information"),
//! both fading with time constant `tau` towards "unknown". `Fusion::Latest` and `Fusion::Max`
//! are variants for the comparison of step 1.
//!
//! Everything is per world and handled by one thread in a fixed order, so results do not depend
//! on the number of threads.

use crate::env::{OBS, PREVIEW, PREVIEW_S, TaskEnv, WINDOW_FEATURES, o};
use crate::policy::{Policy, field};
use crate::route::DS;
use gripmap_sim::rng::Rng;
use gripmap_sim::world::World;

/// Cell size of the map, m.
pub const CELL: f32 = 0.25;
/// Half length of the hindsight window in control steps (2 s), and its length.
pub const HIND_HALF: usize = 20;
pub const HIND_LEN: usize = 2 * HIND_HALF + 1;
/// The sensor sees every second reading of the window.
pub const HIND_ROWS: usize = HIND_HALF + 1;
pub const HIND_IN: usize = HIND_ROWS * WINDOW_FEATURES;
/// A robot makes a report every this many control steps (0.3 s).
pub const REPORT_EVERY: u64 = 3;
/// Reports of one robot to one cell within this time (s) belong to one pass.
pub const PASS_S: f32 = 3.0;
/// Values per robot given to a driver: for each of the 12 route points the probability that the
/// floor is slippery (2 p - 1) and how much is known.
pub const MAP_FEATURES: usize = 2 * PREVIEW;
/// Evidence written by the oracle map, and the grip below which a place is slippery.
const ORACLE_E: f32 = 5.0;
const SLICK: f32 = 0.3;
/// Cells within this many cells of a report receive it.
const REACH: i32 = 2;
const LATERAL: [f32; 3] = [0.0, 0.25, -0.25];

fn logit(p: f32) -> f32 {
    let p = p.clamp(1e-5, 1.0 - 1e-5);
    (p / (1.0 - p)).ln()
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// How the evidence of several reports is fused in a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fusion {
    /// Log-odds add up (one pass counts once).
    Sum,
    /// The last report replaces what the cell held.
    Latest,
    /// The cell keeps the evidence of the largest size.
    Max,
}

/// Parameters of the fusion, fitted on training worlds (`examples/map_quality.rs`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapParams {
    /// Fade time constant, s.
    pub tau: f32,
    /// Spread of a report to neighbouring cells, m (0: only its own cell).
    pub sigma: f32,
    /// Weight of the evidence.
    pub gain: f32,
    /// Probability of slippery floor in a cell where nothing is known.
    pub prior: f32,
    /// Information (sum of the sizes of the evidence) at which "known" is 63%.
    pub info0: f32,
    /// Largest evidence of one report.
    pub e_max: f32,
    /// Largest size of the evidence a cell can hold.
    pub clip: f32,
    /// Base rate of the hindsight sensor: the probability it says when the readings tell nothing.
    pub base: f32,
    pub fusion: Fusion,
}

impl Default for MapParams {
    fn default() -> Self {
        Self {
            tau: 300.0,
            sigma: 0.25,
            gain: 0.6,
            prior: 0.05,
            info0: 1.5,
            e_max: 6.0,
            clip: 6.0,
            base: 0.03,
            fusion: Fusion::Sum,
        }
    }
}

impl MapParams {
    /// `tau=300,sigma=0.25,...` (missing names keep the default).
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut p = Self::default();
        for kv in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once('=').ok_or(format!("expected name=value in '{kv}'"))?;
            let f = || v.parse::<f32>().map_err(|e| format!("{kv}: {e}"));
            match k {
                "tau" => p.tau = f()?,
                "sigma" => p.sigma = f()?,
                "gain" => p.gain = f()?,
                "prior" => p.prior = f()?,
                "info0" => p.info0 = f()?,
                "e_max" => p.e_max = f()?,
                "clip" => p.clip = f()?,
                "base" => p.base = f()?,
                "fusion" => {
                    p.fusion = match v {
                        "sum" => Fusion::Sum,
                        "latest" => Fusion::Latest,
                        "max" => Fusion::Max,
                        _ => return Err(format!("fusion {v}")),
                    }
                }
                _ => return Err(format!("unknown map parameter '{k}'")),
            }
        }
        Ok(p)
    }

    pub fn to_text(&self) -> String {
        format!(
            "tau={:?},sigma={:?},gain={:?},prior={:?},info0={:?},e_max={:?},clip={:?},base={:?},fusion={}",
            self.tau,
            self.sigma,
            self.gain,
            self.prior,
            self.info0,
            self.e_max,
            self.clip,
            self.base,
            match self.fusion {
                Fusion::Sum => "sum",
                Fusion::Latest => "latest",
                Fusion::Max => "max",
            }
        )
    }
}

/// The imperfections of reporting: the specification's real-world dirt by default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dirt {
    /// Standard deviation of the position of a report, m (per axis).
    pub pos_sigma: f32,
    /// A report arrives this long after it was made (uniform), s.
    pub delay: (f32, f32),
    /// Share of reports lost.
    pub loss: f32,
    /// The first robot of every group always reports this evidence instead (a broken sensor):
    /// positive "slippery", negative "dry".
    pub bad: Option<f32>,
}

impl Default for Dirt {
    fn default() -> Self {
        Self { pos_sigma: 0.03, delay: (0.2, 1.0), loss: 0.05, bad: None }
    }
}

/// How the robots of a world are divided into sharing groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Groups {
    /// Groups of this many robots (1: every robot has its own map, E-own).
    Size(usize),
    /// Per world, one of 1, 2, 5, 10 drawn from the world's seed (for training).
    Random,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Reports,
    /// True grip of the places robots are at (E*).
    Oracle,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapConfig {
    pub params: MapParams,
    pub dirt: Dirt,
    pub groups: Groups,
    pub mode: Mode,
}

impl Default for MapConfig {
    fn default() -> Self {
        Self {
            params: MapParams::default(),
            dirt: Dirt::default(),
            groups: Groups::Size(10),
            mode: Mode::Reports,
        }
    }
}

/// The network that makes reports: logit of the probability that the floor under the robot was
/// slippery (soft rubber grip below 0.3), from 21 readings (every second one of the 41 from 2 s
/// before to 2 s after), oldest first, 13 numbers each.
///
/// What a report says is the evidence of the readings: that logit minus the logit of what the
/// *situation* alone says ([`situation_inputs`]: odometry and commands, not wheels and currents),
/// i.e. "knowing nothing in that driving situation". Without a situation net the constant base
/// rate of the parameters is used instead.
#[derive(Clone, Debug, PartialEq)]
pub struct Hindsight {
    pub net: Policy,
    pub situation: Option<Policy>,
}

/// Readings of the window that say what the robot is doing (odometry and the previous action,
/// per reading numbers 0, 1, 2, 11, 12 of 13), and not what its tyres feel.
pub fn situation_inputs() -> Vec<usize> {
    (0..HIND_ROWS).flat_map(|k| [0usize, 1, 2, 11, 12].map(|f| k * WINDOW_FEATURES + f)).collect()
}

impl Hindsight {
    pub fn new(net: Policy) -> Self {
        Self { net, situation: None }
    }

    pub fn logit(&self, input: &[f32], sc: &mut [Vec<f32>; 2]) -> f32 {
        let mut out = [0.0f32; 1];
        self.net.act_with(input, &mut out, sc, false);
        out[0]
    }

    /// Logit of the situation alone for the same window (`sel` is `situation_inputs()`).
    pub fn situation_logit(
        &self,
        input: &[f32],
        sel: &[usize],
        tmp: &mut Vec<f32>,
        sc: &mut [Vec<f32>; 2],
    ) -> Option<f32> {
        let net = self.situation.as_ref()?;
        tmp.clear();
        tmp.extend(sel.iter().map(|&j| input[j]));
        let mut out = [0.0f32; 1];
        net.act_with(tmp, &mut out, sc, false);
        Some(out[0])
    }
}

#[derive(Clone, Debug)]
struct Cells {
    l: Vec<f32>,
    info: Vec<f32>,
    t: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
struct Report {
    arrive: f32,
    seq: u64,
    robot: usize,
    x: f32,
    y: f32,
    e: f32,
    /// When the robot was at the place.
    made: f32,
}

/// Counts for the report of costs and losses.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MapStats {
    pub made: u64,
    pub lost: u64,
    pub applied: u64,
    /// The shortest time between a robot being at a place and its report changing the map, s.
    pub min_lag: f32,
}

/// The maps of the groups of one world and what feeds them.
pub struct MapWorld {
    cfg: MapConfig,
    n: usize,
    nx: i32,
    ny: i32,
    ox: f32,
    oy: f32,
    gsize: usize,
    cells: Vec<Cells>,
    last_t: Vec<f32>,
    last_c: Vec<f32>,
    ring: Vec<f32>,
    ring_pos: Vec<(f32, f32)>,
    filled: Vec<usize>,
    head: Vec<usize>,
    pending: Vec<Report>,
    due: Vec<Report>,
    seq: u64,
    steps: u64,
    rng: Rng,
    sc: [Vec<f32>; 2],
    input: Vec<f32>,
    sel: Vec<usize>,
    tmp: Vec<f32>,
    pub stats: MapStats,
}

/// Group size of a world for `Groups`.
pub fn group_size(groups: Groups, seed: u64) -> usize {
    match groups {
        Groups::Size(g) => g.max(1),
        Groups::Random => {
            [1, 2, 5, 10][(gripmap_sim::variety::mix(seed ^ 0x6772_6F75) % 4) as usize]
        }
    }
}

impl MapWorld {
    pub fn new(cfg: MapConfig, hall_size: (f32, f32), robots: usize, seed: u64) -> Self {
        let nx = (hall_size.0 / CELL).ceil() as i32 + 1;
        let ny = (hall_size.1 / CELL).ceil() as i32 + 1;
        let gsize = group_size(cfg.groups, seed);
        let ngroups = robots.div_ceil(gsize);
        let nc = (nx * ny) as usize;
        let cells = Cells { l: vec![0.0; nc], info: vec![0.0; nc], t: vec![f32::NEG_INFINITY; nc] };
        Self {
            cfg,
            n: robots,
            nx,
            ny,
            ox: -hall_size.0 / 2.0,
            oy: -hall_size.1 / 2.0,
            gsize,
            cells: vec![cells; ngroups],
            last_t: vec![f32::NEG_INFINITY; robots * nc],
            last_c: vec![0.0; robots * nc],
            ring: vec![0.0; robots * HIND_LEN * WINDOW_FEATURES],
            ring_pos: vec![(0.0, 0.0); robots * HIND_LEN],
            filled: vec![0; robots],
            head: vec![0; robots],
            pending: Vec::new(),
            due: Vec::new(),
            seq: 0,
            steps: 0,
            rng: Rng::new(gripmap_sim::variety::mix(seed ^ 0x006D_6170)),
            sc: [Vec::new(), Vec::new()],
            input: vec![0.0; HIND_IN],
            sel: situation_inputs(),
            tmp: Vec::new(),
            stats: MapStats { min_lag: f32::INFINITY, ..MapStats::default() },
        }
    }

    pub fn group_of(&self, robot: usize) -> usize {
        robot / self.gsize
    }
    pub fn groups(&self) -> usize {
        self.cells.len()
    }
    pub fn group_size(&self) -> usize {
        self.gsize
    }
    pub fn dims(&self) -> (i32, i32) {
        (self.nx, self.ny)
    }
    pub fn config(&self) -> &MapConfig {
        &self.cfg
    }

    fn cell_of(&self, x: f32, y: f32) -> Option<(i32, i32)> {
        let (cx, cy) =
            (((x - self.ox) / CELL).floor() as i32, ((y - self.oy) / CELL).floor() as i32);
        (cx >= 0 && cy >= 0 && cx < self.nx && cy < self.ny).then_some((cx, cy))
    }
    /// Index of the cell containing `(x, y)`, if inside the hall.
    pub fn cell_index(&self, x: f32, y: f32) -> Option<usize> {
        self.cell_of(x, y).map(|(cx, cy)| self.index(cx, cy))
    }
    /// Centre of cell `idx`.
    pub fn cell_centre(&self, idx: usize) -> (f32, f32) {
        let (cx, cy) = (idx as i32 % self.nx, idx as i32 / self.nx);
        (self.ox + (cx as f32 + 0.5) * CELL, self.oy + (cy as f32 + 0.5) * CELL)
    }
    pub fn n_cells(&self) -> usize {
        (self.nx * self.ny) as usize
    }
    fn index(&self, cx: i32, cy: i32) -> usize {
        (cy * self.nx + cx) as usize
    }

    /// Faded evidence and information of the cell of group `g` containing `(x, y)` at time
    /// `now` (zeros outside the hall).
    pub fn read(&self, g: usize, x: f32, y: f32, now: f32) -> (f32, f32) {
        let Some((cx, cy)) = self.cell_of(x, y) else { return (0.0, 0.0) };
        let c = &self.cells[g];
        let k = self.index(cx, cy);
        if c.info[k] == 0.0 && c.l[k] == 0.0 {
            return (0.0, 0.0);
        }
        let f = (-(now - c.t[k]) / self.cfg.params.tau).exp();
        (c.l[k] * f, c.info[k] * f)
    }

    /// Probability that the floor at `(x, y)` is slippery according to the map of group `g`,
    /// and how much is known there (0 to 1).
    pub fn belief(&self, g: usize, x: f32, y: f32, now: f32) -> (f32, f32) {
        let p = &self.cfg.params;
        let (l, info) = self.read(g, x, y, now);
        (sigmoid(logit(p.prior) + l), 1.0 - (-info / p.info0).exp())
    }

    /// One control step of the world: `t` is its time, `pos` the robots' positions (what their
    /// localisation says before the error of a report is added), `rows` their observation rows
    /// of width `width` (the readings are at `o::MOTION`), `fresh` the robots replaced since the
    /// last step. Makes the reports that can be made now, and applies those that arrive.
    pub fn update(
        &mut self,
        t: f32,
        pos: &[(f32, f32)],
        rows: &[f32],
        width: usize,
        fresh: &[bool],
        hind: &Hindsight,
    ) {
        self.push_readings(pos, rows, width, fresh);
        self.make_reports(t, hind);
        self.apply_due(t);
        self.steps += 1;
    }

    fn push_readings(&mut self, pos: &[(f32, f32)], rows: &[f32], width: usize, fresh: &[bool]) {
        for i in 0..self.n {
            if fresh[i] {
                self.filled[i] = 0;
                self.head[i] = 0;
            }
            let h = self.head[i];
            let at = (i * HIND_LEN + h) * WINDOW_FEATURES;
            self.ring[at..at + WINDOW_FEATURES].copy_from_slice(
                &rows[i * width + o::MOTION..i * width + o::MOTION + WINDOW_FEATURES],
            );
            self.ring_pos[i * HIND_LEN + h] = pos[i];
            self.head[i] = (h + 1) % HIND_LEN;
            self.filled[i] = (self.filled[i] + 1).min(HIND_LEN);
        }
    }

    fn make_reports(&mut self, t: f32, hind: &Hindsight) {
        let (params, dirt) = (self.cfg.params, self.cfg.dirt);
        if self.cfg.mode != Mode::Reports {
            return;
        }
        let base = logit(params.base);
        for i in 0..self.n {
            if self.filled[i] < HIND_LEN || !(self.steps + i as u64).is_multiple_of(REPORT_EVERY) {
                continue;
            }
            // The oldest reading is at `head`; the place passed 2 s ago is the middle one.
            let oldest = self.head[i];
            let tau_pos = self.ring_pos[i * HIND_LEN + (oldest + HIND_HALF) % HIND_LEN];
            let (lost, delay, nx, ny) = (
                self.rng.unit(),
                self.rng.range(dirt.delay.0, dirt.delay.1.max(dirt.delay.0)),
                self.rng.gaussian(),
                self.rng.gaussian(),
            );
            self.stats.made += 1;
            if lost < dirt.loss {
                self.stats.lost += 1;
                continue;
            }
            let e = match dirt.bad {
                Some(b) if i % self.gsize == 0 => b,
                _ => {
                    for k in 0..HIND_ROWS {
                        let src = (i * HIND_LEN + (oldest + 2 * k) % HIND_LEN) * WINDOW_FEATURES;
                        self.input[k * WINDOW_FEATURES..(k + 1) * WINDOW_FEATURES]
                            .copy_from_slice(&self.ring[src..src + WINDOW_FEATURES]);
                    }
                    let z = hind.logit(&self.input, &mut self.sc);
                    let z0 = hind
                        .situation_logit(&self.input, &self.sel, &mut self.tmp, &mut self.sc)
                        .unwrap_or(base);
                    (z - z0).clamp(-params.e_max, params.e_max)
                }
            };
            self.seq += 1;
            self.pending.push(Report {
                arrive: t + delay,
                seq: self.seq,
                robot: i,
                x: tau_pos.0 + dirt.pos_sigma * nx,
                y: tau_pos.1 + dirt.pos_sigma * ny,
                e,
                made: t - HIND_HALF as f32 * crate::env::DT,
            });
        }
    }

    fn apply_due(&mut self, now: f32) {
        self.due.clear();
        let (pending, due) = (&mut self.pending, &mut self.due);
        pending.retain(|r| {
            if r.arrive <= now {
                due.push(*r);
                false
            } else {
                true
            }
        });
        self.due.sort_by(|a, b| a.arrive.total_cmp(&b.arrive).then(a.seq.cmp(&b.seq)));
        for k in 0..self.due.len() {
            let r = self.due[k];
            self.apply(&r, now);
        }
    }

    fn apply(&mut self, r: &Report, now: f32) {
        let p = self.cfg.params;
        self.stats.applied += 1;
        self.stats.min_lag = self.stats.min_lag.min(now - r.made);
        let g = r.robot / self.gsize;
        let Some((cx0, cy0)) = self.cell_of(r.x, r.y) else { return };
        let nc = (self.nx * self.ny) as usize;
        for cy in (cy0 - REACH).max(0)..=(cy0 + REACH).min(self.ny - 1) {
            for cx in (cx0 - REACH).max(0)..=(cx0 + REACH).min(self.nx - 1) {
                let w = if p.sigma <= 0.0 {
                    if cx == cx0 && cy == cy0 { 1.0 } else { 0.0 }
                } else {
                    let (qx, qy) = (
                        self.ox + (cx as f32 + 0.5) * CELL - r.x,
                        self.oy + (cy as f32 + 0.5) * CELL - r.y,
                    );
                    (-(qx * qx + qy * qy) / (2.0 * p.sigma * p.sigma)).exp()
                };
                if w < 0.05 {
                    continue;
                }
                let k = (cy * self.nx + cx) as usize;
                let lk = r.robot * nc + k;
                let old_c = if now - self.last_t[lk] < PASS_S { self.last_c[lk] } else { 0.0 };
                // Within one pass the report with the most evidence counts (a later report that
                // feels nothing does not erase an earlier one that felt the slip).
                let mut c = p.gain * w * r.e;
                if c.abs() < old_c.abs() {
                    c = old_c;
                }
                let cell = &mut self.cells[g];
                let f =
                    if cell.t[k].is_finite() { (-(now - cell.t[k]) / p.tau).exp() } else { 0.0 };
                let (l, info) = (cell.l[k] * f, cell.info[k] * f);
                let (nl, ni) = match p.fusion {
                    Fusion::Sum => (l + c - old_c, (info + c.abs() - old_c.abs()).max(0.0)),
                    Fusion::Latest => (c, c.abs()),
                    Fusion::Max => {
                        if c.abs() > l.abs() {
                            (c, c.abs().max(info))
                        } else {
                            (l, info.max(c.abs()))
                        }
                    }
                };
                cell.l[k] = nl.clamp(-p.clip, p.clip);
                cell.info[k] = ni;
                cell.t[k] = now;
                self.last_t[lk] = now;
                self.last_c[lk] = c;
            }
        }
    }

    /// E*: write the true state of the cells within 0.5 m of every robot (the soft rubber grip
    /// at the cell, now), in the order of the robots. Only in `Mode::Oracle`.
    pub fn update_oracle(&mut self, world: &World, fresh: &[bool]) {
        let _ = fresh;
        if self.cfg.mode != Mode::Oracle {
            return;
        }
        let now = world.time() as f32;
        for i in 0..self.n {
            let r = world.robot(i);
            let Some((cx0, cy0)) = self.cell_of(r.x, r.y) else { continue };
            let g = i / self.gsize;
            for cy in (cy0 - REACH).max(0)..=(cy0 + REACH).min(self.ny - 1) {
                for cx in (cx0 - REACH).max(0)..=(cx0 + REACH).min(self.nx - 1) {
                    let (qx, qy) =
                        (self.ox + (cx as f32 + 0.5) * CELL, self.oy + (cy as f32 + 0.5) * CELL);
                    if (qx - r.x).hypot(qy - r.y) > 0.5 {
                        continue;
                    }
                    let k = (cy * self.nx + cx) as usize;
                    if now - self.cells[g].t[k] < 0.5 {
                        continue;
                    }
                    let slick = world.floor().contact(qx, qy, now).mu() < SLICK;
                    let cell = &mut self.cells[g];
                    cell.l[k] = if slick { ORACLE_E } else { -ORACLE_E };
                    cell.info[k] = ORACLE_E;
                    cell.t[k] = now;
                }
            }
        }
        self.steps += 1;
    }

    /// A checksum of the state, for tests.
    pub fn checksum(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for c in &self.cells {
            for v in c.l.iter().chain(&c.info).chain(&c.t) {
                h = (h ^ v.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        h
    }

    /// Cells with any information, summed over groups (for tests and statistics).
    pub fn cells_with_info(&self) -> usize {
        self.cells.iter().map(|c| c.info.iter().filter(|&&x| x > 0.0).count()).sum()
    }

    /// Whether the first reading ring of robot `i` holds a full window.
    pub fn window_full(&self, i: usize) -> bool {
        self.filled[i] == HIND_LEN
    }
}

/// The maps of all worlds of a [`TaskEnv`].
pub struct SharedMaps {
    pub cfg: MapConfig,
    pub hind: Hindsight,
    pub worlds: Vec<MapWorld>,
    last_time: Option<f64>,
    pub threads: usize,
}

impl SharedMaps {
    pub fn new(cfg: MapConfig, hind: Hindsight, threads: usize) -> Self {
        Self { cfg, hind, worlds: Vec::new(), last_time: None, threads }
    }

    /// Bring the maps up to the state of `env` (call once after every `env.step`, and once at
    /// the start; a second call at the same time is ignored).
    pub fn update(&mut self, env: &TaskEnv) {
        let time = env.time();
        if self.last_time == Some(time) {
            return;
        }
        self.last_time = Some(time);
        let per = env.robots_per_world();
        if self.worlds.is_empty() {
            self.worlds = (0..env.worlds())
                .map(|w| {
                    let (world, _) = env.world_of(w * per);
                    MapWorld::new(self.cfg, world.hall().size, per, env.config().world_seed(w))
                })
                .collect();
        }
        let width = env.obs_size();
        let hind = &self.hind;
        let mode = self.cfg.mode;
        let work = |w: usize, mw: &mut MapWorld| {
            let (world, _) = env.world_of(w * per);
            let fresh = &env.fresh()[w * per..(w + 1) * per];
            match mode {
                Mode::Reports => {
                    let pos: Vec<(f32, f32)> =
                        (0..per).map(|k| (world.robot(k).x, world.robot(k).y)).collect();
                    mw.update(
                        world.time() as f32,
                        &pos,
                        &env.obs()[w * per * width..(w + 1) * per * width],
                        width,
                        fresh,
                        hind,
                    );
                }
                Mode::Oracle => mw.update_oracle(world, fresh),
            }
        };
        let nw = self.worlds.len();
        let threads = self.threads.clamp(1, nw.max(1));
        if threads == 1 {
            for (w, mw) in self.worlds.iter_mut().enumerate() {
                work(w, mw);
            }
            return;
        }
        let per_thread = nw.div_ceil(threads);
        std::thread::scope(|s| {
            for (c, chunk) in self.worlds.chunks_mut(per_thread).enumerate() {
                let work = &work;
                s.spawn(move || {
                    for (k, mw) in chunk.iter_mut().enumerate() {
                        work(c * per_thread + k, mw);
                    }
                });
            }
        });
    }

    /// The map values of robot `i` for its route ahead: for each preview point the most
    /// slippery of the cells on the route and 0.25 m to either side, as 2 p - 1 and how
    /// much is known there. `MAP_FEATURES` numbers.
    pub fn features(&self, env: &TaskEnv, i: usize, out: &mut [f32]) {
        let per = env.robots_per_world();
        let (w, k) = (i / per, i % per);
        let mw = &self.worlds[w];
        let g = mw.group_of(k);
        let v = env.view(i);
        let now = env.world_of(i).0.time() as f32;
        let route = v.route;
        let len = v.length;
        let s0 = v.s.clamp(0.0, len);
        for (j, ds) in PREVIEW_S.iter().enumerate() {
            let (q, _) = route.at(s0 + ds);
            let idx = (((s0 + ds).min(len) / DS).round() as usize).min(route.p.len() - 1);
            let n = route.normal(idx);
            let mut best = (-1.0f32, 0.0f32);
            for d in LATERAL {
                let (p, kn) = mw.belief(g, q.0 + n.0 * d, q.1 + n.1 * d, now);
                if p > best.0 {
                    best = (p, kn);
                }
            }
            out[2 * j] = 2.0 * best.0 - 1.0;
            out[2 * j + 1] = best.1;
        }
    }

    /// Probability of slippery floor at route point `idx` of robot `i` (the most slippery of
    /// the three cells across the route) and how much is known; for rule drivers.
    pub fn route_belief(&self, env: &TaskEnv, i: usize, idx: usize) -> (f32, f32) {
        let per = env.robots_per_world();
        let (w, k) = (i / per, i % per);
        let mw = &self.worlds[w];
        let g = mw.group_of(k);
        let now = env.world_of(i).0.time() as f32;
        let route = env.view(i).route;
        let idx = idx.min(route.p.len() - 1);
        let (q, n) = (route.p[idx], route.normal(idx));
        let mut best = (-1.0f32, 0.0f32);
        for d in LATERAL {
            let (p, kn) = mw.belief(g, q.0 + n.0 * d, q.1 + n.1 * d, now);
            if p > best.0 {
                best = (p, kn);
            }
        }
        best
    }
}

/// Offset of the map values in the observation of E (after the base row and the sensor features).
pub const MAP_AT: usize = OBS + crate::model::SENSOR_FEATURES;

/// Serialise the parameters for a policy file header.
pub fn header_fields(cfg: &MapConfig) -> String {
    format!(
        "\"map\":\"{}\",\"mode\":\"{}\"",
        cfg.params.to_text(),
        match cfg.mode {
            Mode::Reports => "reports",
            Mode::Oracle => "oracle",
        }
    )
}

pub fn parse_header(header: &str) -> Result<MapConfig, String> {
    let text = field(header, "map").ok_or("map")?.trim_matches('"');
    let params = MapParams::parse(text)?;
    let mode = match field(header, "mode") {
        Some("\"reports\"") => Mode::Reports,
        Some("\"oracle\"") => Mode::Oracle,
        _ => return Err("mode".into()),
    };
    Ok(MapConfig { params, mode, ..MapConfig::default() })
}
