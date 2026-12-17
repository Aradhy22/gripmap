//! Phase 6a: whoever mops tells the robots where (docs/PHASE6.md).
//!
//! When a stretch is mopped it is *announced* with probability `share` (a nested draw: the
//! stretches announced at share 0.5 are announced at share 1 too). The message is built from a
//! [`MopEvent`] only (when, where): never the surface, the wetness or the grip. It carries the
//! rectangle shifted by one error for the whole stretch (`pos_sigma`, per axis), arrives
//! `delay` seconds after the stretch was mopped (0.2 to 1 s; for stretches mopped before the
//! start of the run, after the start) and is lost with probability `loss`. Optionally
//! `false_share` of all messages are false: a stretch announced where nothing was mopped.
//! The cleaner is not driven physically in the task.
//!
//! Every draw of a stretch comes from a generator seeded by the world's seed and the stretch
//! itself, so the result does not depend on the order of anything, nor on the number of threads.
//! All robots of the hall receive the messages, whatever group they share reports in.
//!
//! What a driver gets ([`Announcer::features`]): for each of the 12 points of the route ahead
//! one number: `exp(-age / tau)` of the most recent announced stretch that contains the point
//! (the route point or the points 0.25 m to either side), where age is the time since the
//! stretch was mopped; 0 if no announcement covers it.

use crate::env::{MopEvent, PREVIEW, PREVIEW_S, TaskEnv};
use crate::route::DS;
use gripmap_sim::rng::Rng;
use gripmap_sim::variety::mix;

/// Values per robot.
pub const ANNOUNCE_FEATURES: usize = PREVIEW;
const LATERAL: [f32; 3] = [0.0, 0.25, -0.25];
/// Announcements older than this are dropped, s (three times the longest drying time).
const KEEP: f32 = 1800.0;

/// The share of stretches that are announced in a hall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Share {
    Fixed(f32),
    /// Per world one of 0, 0.5 and 1, drawn from the seed of the world (for training).
    Random,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnnounceConfig {
    pub share: Share,
    /// Standard deviation of the error of the position of a stretch, m (per axis, one error
    /// for the whole stretch).
    pub pos_sigma: f32,
    pub delay: (f32, f32),
    pub loss: f32,
    /// Share of all announcements that are false (0: none).
    pub false_share: f32,
    /// Time constant of the fading of the feature, s.
    pub tau: f32,
}

impl Default for AnnounceConfig {
    fn default() -> Self {
        Self {
            share: Share::Fixed(1.0),
            pos_sigma: 0.1,
            delay: (0.2, 1.0),
            loss: 0.05,
            false_share: 0.0,
            tau: 120.0,
        }
    }
}

pub fn world_share(share: Share, seed: u64) -> f32 {
    match share {
        Share::Fixed(x) => x,
        Share::Random => [0.0, 0.5, 1.0][(mix(seed ^ 0x7368_6172) % 3) as usize],
    }
}

#[derive(Clone, Copy, Debug)]
struct Ann {
    arrive: f32,
    seq: u64,
    time: f32,
    rect: [f32; 4],
}

/// The announcements of one world.
pub struct AnnWorld {
    cfg: AnnounceConfig,
    share: f32,
    seed: u64,
    hall: (f32, f32),
    seen: Vec<(u32, u32, u32)>,
    pending: Vec<Ann>,
    delivered: Vec<Ann>,
    seq: u64,
    /// Number of messages made, lost and delivered (for tests and statistics).
    pub made: u64,
    pub lost: u64,
}

impl AnnWorld {
    pub fn new(cfg: AnnounceConfig, seed: u64, hall: (f32, f32)) -> Self {
        Self {
            cfg,
            share: world_share(cfg.share, seed),
            seed,
            hall,
            seen: Vec::new(),
            pending: Vec::new(),
            delivered: Vec::new(),
            seq: 0,
            made: 0,
            lost: 0,
        }
    }

    pub fn share(&self) -> f32 {
        self.share
    }

    /// Take in the mop events at time `now` and deliver the messages that have arrived.
    pub fn update(&mut self, now: f32, events: &[MopEvent]) {
        for m in events {
            let key = (m.time.to_bits(), m.x0.to_bits(), m.y0.to_bits());
            if self.seen.contains(&key) {
                continue;
            }
            self.seen.push(key);
            let mut rng = Rng::new(mix(self.seed
                ^ mix(((key.0 as u64) << 32) | key.1 as u64)
                ^ mix(key.2 as u64)));
            // The order of the draws is fixed, whatever is announced.
            let (u_share, u_lost) = (rng.unit(), rng.unit());
            let delay = rng.range(self.cfg.delay.0, self.cfg.delay.1.max(self.cfg.delay.0));
            let (dx, dy) =
                (rng.gaussian() * self.cfg.pos_sigma, rng.gaussian() * self.cfg.pos_sigma);
            let (u_false, fx, fy, fl, fa) =
                (rng.unit(), rng.unit(), rng.unit(), rng.unit(), rng.unit());
            if u_share >= self.share {
                continue;
            }
            self.made += 1;
            let at = m.time.max(0.0) + delay;
            if u_lost < self.cfg.loss {
                self.lost += 1;
            } else {
                self.seq += 1;
                self.pending.push(Ann {
                    arrive: at,
                    seq: self.seq,
                    time: m.time,
                    rect: [m.x0 + dx, m.y0 + dy, m.x1 + dx, m.y1 + dy],
                });
            }
            let f = self.cfg.false_share;
            if f > 0.0 && u_false < f / (1.0 - f) {
                // a stretch where nothing was mopped: random place, 1.6 to 3.6 m long, 2 m wide
                let (cx, cy) = ((fx - 0.5) * self.hall.0, (fy - 0.5) * self.hall.1);
                let (len, wid) = (1.6 + 2.0 * fl, 2.0);
                let (hx, hy) =
                    if fa < 0.5 { (len / 2.0, wid / 2.0) } else { (wid / 2.0, len / 2.0) };
                self.seq += 1;
                self.pending.push(Ann {
                    arrive: at,
                    seq: self.seq,
                    time: m.time,
                    rect: [cx - hx, cy - hy, cx + hx, cy + hy],
                });
            }
        }
        if !self.pending.is_empty() {
            let mut due: Vec<Ann> = Vec::new();
            self.pending.retain(|a| {
                if a.arrive <= now {
                    due.push(*a);
                    false
                } else {
                    true
                }
            });
            due.sort_by(|a, b| a.arrive.total_cmp(&b.arrive).then(a.seq.cmp(&b.seq)));
            self.delivered.extend(due);
        }
        self.delivered.retain(|a| now - a.time < KEEP);
    }

    /// The feature at a point: fading recency of the newest announcement covering it.
    pub fn at(&self, x: f32, y: f32, now: f32) -> f32 {
        let mut best = 0.0f32;
        for a in &self.delivered {
            if x >= a.rect[0] && x <= a.rect[2] && y >= a.rect[1] && y <= a.rect[3] {
                best = best.max((-(now - a.time).max(0.0) / self.cfg.tau).exp());
            }
        }
        best
    }

    /// Delivered announcements: arrival, mop time, rectangle (for tests and statistics).
    pub fn delivered(&self) -> Vec<(f32, f32, [f32; 4])> {
        self.delivered.iter().map(|a| (a.arrive, a.time, a.rect)).collect()
    }

    pub fn checksum(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for a in &self.delivered {
            for v in [a.arrive, a.time, a.rect[0], a.rect[1], a.rect[2], a.rect[3]] {
                h = (h ^ v.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        h
    }
}

/// The announcements of all worlds of a [`TaskEnv`].
pub struct Announcer {
    pub cfg: AnnounceConfig,
    pub worlds: Vec<AnnWorld>,
    last_time: Option<f64>,
}

impl Announcer {
    pub fn new(cfg: AnnounceConfig) -> Self {
        Self { cfg, worlds: Vec::new(), last_time: None }
    }

    /// Bring the announcements up to the state of `env` (once after every step and once at the
    /// start; a second call at the same time is ignored).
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
                    AnnWorld::new(self.cfg, env.config().world_seed(w), world.hall().size)
                })
                .collect();
        }
        let now = time as f32;
        for (w, aw) in self.worlds.iter_mut().enumerate() {
            aw.update(now, &env.mop_events(w));
        }
    }

    /// `ANNOUNCE_FEATURES` numbers for robot `i`, for the 12 points of its route ahead.
    pub fn features(&self, env: &TaskEnv, i: usize, out: &mut [f32]) {
        let per = env.robots_per_world();
        let aw = &self.worlds[i / per];
        let v = env.view(i);
        let now = env.world_of(i).0.time() as f32;
        let (route, len) = (v.route, v.length);
        let s0 = v.s.clamp(0.0, len);
        for (j, ds) in PREVIEW_S.iter().enumerate() {
            let (q, _) = route.at(s0 + ds);
            let idx = (((s0 + ds).min(len) / DS).round() as usize).min(route.p.len() - 1);
            let n = route.normal(idx);
            out[j] = LATERAL
                .iter()
                .map(|d| aw.at(q.0 + n.0 * d, q.1 + n.1 * d, now))
                .fold(0.0, f32::max);
        }
    }
}
