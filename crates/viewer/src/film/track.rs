//! The whole run of a clip, simulated once before anything is drawn: where the robot is at every
//! control step, when the safety system cuts in and what the sensor says. The cameras, the
//! person and the time warp are made from it, so that they can look ahead in time.

use std::path::Path;

use crate::layout::Layout;

use super::stage::{DriverKind, Plan, Run};
use gripmap_sim::CONTROL_STEP;

#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    /// Simulated time after this control step, s.
    pub t: f32,
    pub x: f32,
    pub y: f32,
    pub yaw: f32,
    /// Speed over the floor, m/s.
    pub v: f32,
    /// Distance along the route, m.
    pub s: f32,
    /// Protective stop: 0 none, 1 braking, 2 held.
    pub stop: u8,
    pub command: (f32, f32),
    /// Sensor's probability of slick floor (NaN without sensor).
    pub p_slippery: f32,
    pub touched: bool,
    /// What the shared map believes 2.5 m ahead: probability of slippery floor and how much is
    /// known there (NaN without a map).
    pub map_p: f32,
    pub map_known: f32,
}

pub struct Track {
    pub samples: Vec<Sample>,
    /// The other robots of a pair (poses and speeds only), one list per robot.
    pub others: Vec<Vec<Sample>>,
    /// Time at which the safety system cut in, and where the robot was.
    pub trigger: Option<(f32, (f32, f32))>,
    /// Where the stop was triggered, from the task itself: distances are measured from here.
    pub stop_from: (f32, f32),
    /// When it came to rest after the trigger, s.
    pub rest_t: Option<f32>,
    /// Distance from the trigger to rest, m, also beyond the limit, and whether the 0.70 m
    /// were passed.
    pub stop_distance: f32,
    pub stop_failed: bool,
    /// When the robot first went beyond the 0.70 m while still moving.
    pub fail_t: Option<f32>,
    pub trip: Option<gripmap_task::Trip>,
    /// Trips of the other robots of a pair.
    pub other_trips: Vec<gripmap_task::Trip>,
    /// Time at which the trip ended (incident or goal), s.
    pub ended_at: Option<f32>,
}

impl Track {
    /// Run the stage until the trip has ended and the robot has come to rest, or `limit` s.
    pub fn record(
        layout: &Layout,
        plan: Plan,
        kind: &DriverKind,
        models: &Path,
        limit: f32,
    ) -> Result<Self, String> {
        let mut run = Run::new(layout, plan, kind, models)?;
        let mut tr = Track {
            samples: vec![Sample {
                t: 0.0,
                x: plan.start_x,
                y: crate::film::stage::START.1,
                yaw: 0.0,
                v: 0.0,
                s: 0.0,
                stop: 0,
                command: (0.0, 0.0),
                p_slippery: f32::NAN,
                touched: false,
                map_p: f32::NAN,
                map_known: f32::NAN,
            }],
            others: Vec::new(),
            trigger: None,
            stop_from: (0.0, 0.0),
            rest_t: None,
            stop_distance: 0.0,
            stop_failed: false,
            fail_t: None,
            trip: None,
            other_trips: Vec::new(),
            ended_at: None,
        };
        for k in 1..run.env.len() {
            let o = run.env.world_of(0).0.robot(k);
            let mut q = tr.samples[0];
            (q.x, q.y, q.yaw) = (o.x, o.y, o.yaw);
            tr.others.push(vec![q]);
        }
        let n_others = run.env.len() - 1;
        let mut t = 0.0f32;
        let mut calm = 0.0f32;
        let mut last_map = (f32::NAN, f32::NAN);
        let mut last_map_other = (f32::NAN, f32::NAN);
        while t < limit {
            let mut out = Vec::with_capacity(5);
            run.step(|world, infos| {
                out.push((world.robots().to_vec(), infos.to_vec()));
            });
            let p = run.p_slippery.unwrap_or(f32::NAN);
            let n_out = out.len();
            for (n_i, (robots, infos)) in out.into_iter().enumerate() {
                let (r, info) = (&robots[0], &infos[0]);
                t += CONTROL_STEP;
                // The map changes once per task step: read it at the last control step of it.
                if n_i + 1 == n_out {
                    last_map = run
                        .map_belief(0, r.x + 2.5 * r.yaw.cos(), r.y + 2.5 * r.yaw.sin())
                        .unwrap_or((f32::NAN, f32::NAN));
                }
                let (map_p, map_known) = last_map;
                let (vx, vy) = r.velocity();
                let v = vx.hypot(vy);
                if info.stop == 1 && tr.trigger.is_none() {
                    tr.trigger = Some((t, (r.x, r.y)));
                    tr.stop_from = info.stop_from;
                }
                if tr.trigger.is_some() && tr.rest_t.is_none() {
                    tr.stop_distance = (r.x - tr.stop_from.0).hypot(r.y - tr.stop_from.1);
                    if v < 0.03 {
                        tr.rest_t = Some(t);
                    }
                }
                if info.stop_failed && tr.fail_t.is_none() {
                    tr.fail_t = Some(t);
                }
                tr.stop_failed |= info.stop_failed;
                tr.samples.push(Sample {
                    t,
                    x: r.x,
                    y: r.y,
                    yaw: r.yaw,
                    v,
                    s: info.s,
                    stop: info.stop,
                    command: (info.command.linear, info.command.angular),
                    p_slippery: p,
                    touched: info.touched,
                    map_p,
                    map_known,
                });
                if n_i + 1 == n_out && robots.len() > 1 {
                    let o = &robots[1];
                    last_map_other = run
                        .map_belief(1, o.x + 2.5 * o.yaw.cos(), o.y + 2.5 * o.yaw.sin())
                        .unwrap_or((f32::NAN, f32::NAN));
                }
                for (k, o) in robots.iter().enumerate().skip(1) {
                    let (ox, oy) = o.velocity();
                    tr.others[k - 1].push(Sample {
                        t,
                        x: o.x,
                        y: o.y,
                        yaw: o.yaw,
                        v: ox.hypot(oy),
                        s: infos[k].s,
                        stop: infos[k].stop,
                        command: (infos[k].command.linear, infos[k].command.angular),
                        p_slippery: f32::NAN,
                        touched: infos[k].touched,
                        map_p: if k == 1 { last_map_other.0 } else { f32::NAN },
                        map_known: if k == 1 { last_map_other.1 } else { f32::NAN },
                    });
                }
                if v < 0.02 && r.yaw_rate.abs() < 0.05 {
                    calm += CONTROL_STEP;
                } else {
                    calm = 0.0;
                }
            }
            tr.other_trips.clone_from(&run.other_trips);
            if tr.trip.is_none()
                && let Some(trip) = run.trip
            {
                tr.trip = Some(trip);
                tr.ended_at = Some(t);
            }
            if tr.trip.is_some() && calm > 1.0 && tr.other_trips.len() >= n_others {
                break;
            }
        }
        Ok(tr)
    }

    /// The robot `select` of a fleet of `n` (the viewer's traffic mode), for `seconds`.
    pub fn record_fleet(
        layout: &Layout,
        seed: u64,
        n: usize,
        select: usize,
        seconds: f32,
    ) -> Result<Self, String> {
        let mut sim = crate::sim::Sim::fleet(n, seed, layout)?;
        sim.select(select);
        let mut samples = Vec::new();
        let mut push = |sim: &crate::sim::Sim| {
            let r = sim.robot();
            let (vx, vy) = r.velocity();
            samples.push(Sample {
                t: sim.time,
                x: r.x,
                y: r.y,
                yaw: r.yaw,
                v: vx.hypot(vy),
                s: 0.0,
                stop: 0,
                command: (sim.command.linear, sim.command.angular),
                p_slippery: f32::NAN,
                touched: false,
                map_p: f32::NAN,
                map_known: f32::NAN,
            });
        };
        push(&sim);
        while sim.time < seconds {
            sim.step();
            push(&sim);
        }
        Ok(Track {
            samples,
            others: Vec::new(),
            trigger: None,
            stop_from: (0.0, 0.0),
            rest_t: None,
            stop_distance: 0.0,
            stop_failed: false,
            fail_t: None,
            trip: None,
            other_trips: Vec::new(),
            ended_at: None,
        })
    }

    /// Distance covered since the stop was triggered, m: zero before, constant after rest.
    pub fn stopping(&self, t: f32) -> f32 {
        let Some((from, _)) = self.trigger else { return 0.0 };
        if t < from {
            return 0.0;
        }
        let s = self.at(t.min(self.rest_t.unwrap_or(t)));
        (s.x - self.stop_from.0).hypot(s.y - self.stop_from.1)
    }

    /// The same run seen from the other robot `k` (0 is the first of the others): its samples
    /// become the main ones, the first robot's the others'.
    pub fn following(&self, k: usize) -> Track {
        Track {
            samples: self.others[k].clone(),
            others: vec![self.samples.clone()],
            trigger: self.trigger,
            stop_from: self.stop_from,
            rest_t: self.rest_t,
            stop_distance: self.stop_distance,
            stop_failed: self.stop_failed,
            fail_t: self.fail_t,
            trip: self.other_trips.first().copied(),
            other_trips: Vec::new(),
            ended_at: self.ended_at,
        }
    }

    pub fn duration(&self) -> f32 {
        self.samples.last().map_or(0.0, |s| s.t)
    }

    /// The robot at simulated time `t` (linear between control steps; held after the end).
    pub fn at(&self, t: f32) -> Sample {
        let n = self.samples.len();
        let u = (t / CONTROL_STEP).clamp(0.0, (n - 1) as f32);
        let i = (u as usize).min(n - 2);
        let f = u - i as f32;
        let (a, b) = (self.samples[i], self.samples[i + 1]);
        let mix = |p: f32, q: f32| p + (q - p) * f;
        let turn = gripmap_sim::robot::wrap_angle(b.yaw - a.yaw);
        Sample {
            t,
            x: mix(a.x, b.x),
            y: mix(a.y, b.y),
            yaw: a.yaw + turn * f,
            v: mix(a.v, b.v),
            s: mix(a.s, b.s),
            stop: if f < 0.5 { a.stop } else { b.stop },
            command: (mix(a.command.0, b.command.0), mix(a.command.1, b.command.1)),
            p_slippery: mix(a.p_slippery, b.p_slippery),
            touched: a.touched || b.touched,
            map_p: mix(a.map_p, b.map_p),
            map_known: mix(a.map_known, b.map_known),
        }
    }

    /// Gaussian-weighted position of the robot at time `t`, with the standard deviation
    /// `sigma` in seconds (the same smoothing before and after, so a camera that uses it does
    /// not lag behind and does not shake).
    pub fn smooth(&self, t: f32, sigma: f32) -> (f32, f32) {
        // The weights follow `t` continuously: rounding `t` to a control step would hold the
        // camera still for one frame in six at 60 frames per second (control steps are 50 Hz).
        let (mut sx, mut sy, mut sw) = (0.0f32, 0.0f32, 0.0f32);
        let n = (3.0 * sigma / CONTROL_STEP).ceil() as i32 + 1;
        let base = (t / CONTROL_STEP).floor() as i32;
        for k in base - n..=base + n {
            let i = k.clamp(0, self.samples.len() as i32 - 1) as usize;
            let dt = k as f32 * CONTROL_STEP - t;
            let w = (-0.5 * (dt / sigma).powi(2)).exp();
            sx += w * self.samples[i].x;
            sy += w * self.samples[i].y;
            sw += w;
        }
        (sx / sw, sy / sw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera that follows the smoothed path moves at every frame of a 60 fps film, by the
    /// same amount when the robot drives at constant speed (no frame where it stands still).
    #[test]
    fn the_smoothed_path_moves_at_every_frame() {
        let samples: Vec<Sample> = (0..400)
            .map(|k| {
                let t = k as f32 * CONTROL_STEP;
                Sample {
                    t,
                    x: 1.2 * t,
                    v: 1.2,
                    p_slippery: f32::NAN,
                    map_p: f32::NAN,
                    map_known: f32::NAN,
                    ..Sample::default()
                }
            })
            .collect();
        let tr = Track {
            samples,
            others: Vec::new(),
            trigger: None,
            stop_from: (0.0, 0.0),
            rest_t: None,
            stop_distance: 0.0,
            stop_failed: false,
            fail_t: None,
            trip: None,
            other_trips: Vec::new(),
            ended_at: None,
        };
        let xs: Vec<f32> = (60..360).map(|f| tr.smooth(f as f32 / 60.0, 0.3).0).collect();
        for w in xs.windows(2) {
            let step = w[1] - w[0];
            assert!((step - 1.2 / 60.0).abs() < 1e-3, "step {step}, expected {}", 1.2 / 60.0);
        }
    }
}
