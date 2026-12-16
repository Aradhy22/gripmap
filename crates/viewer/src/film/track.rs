//! The whole run of a clip, simulated once before anything is drawn: where the robot is at every
//! control step, when the safety system cuts in and what the sensor says. The cameras, the
//! person and the time warp are made from it, so that they can look ahead in time.

use std::path::Path;

use crate::layout::Layout;

use super::stage::{DriverKind, Plan, Run};
use fleet_sim::CONTROL_STEP;

#[derive(Clone, Copy, Debug)]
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
}

pub struct Track {
    pub samples: Vec<Sample>,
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
    pub trip: Option<fleet_task::Trip>,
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
            }],
            trigger: None,
            stop_from: (0.0, 0.0),
            rest_t: None,
            stop_distance: 0.0,
            stop_failed: false,
            fail_t: None,
            trip: None,
            ended_at: None,
        };
        let mut t = 0.0f32;
        let mut calm = 0.0f32;
        while t < limit {
            let mut out = Vec::with_capacity(5);
            run.step(|world, info| {
                out.push((world.robot(0).clone(), *info));
            });
            let p = run.p_slippery.unwrap_or(f32::NAN);
            for (r, info) in out {
                t += CONTROL_STEP;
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
                });
                if v < 0.02 && r.yaw_rate.abs() < 0.05 {
                    calm += CONTROL_STEP;
                } else {
                    calm = 0.0;
                }
            }
            if tr.trip.is_none()
                && let Some(trip) = run.trip
            {
                tr.trip = Some(trip);
                tr.ended_at = Some(t);
            }
            if tr.trip.is_some() && calm > 1.0 {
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
            });
        };
        push(&sim);
        while sim.time < seconds {
            sim.step();
            push(&sim);
        }
        Ok(Track {
            samples,
            trigger: None,
            stop_from: (0.0, 0.0),
            rest_t: None,
            stop_distance: 0.0,
            stop_failed: false,
            fail_t: None,
            trip: None,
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
        let turn = fleet_sim::robot::wrap_angle(b.yaw - a.yaw);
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
        }
    }

    /// Gaussian-weighted position of the robot at time `t`, with the standard deviation
    /// `sigma` in seconds (the same smoothing before and after, so a camera that uses it does
    /// not lag behind and does not shake).
    pub fn smooth(&self, t: f32, sigma: f32) -> (f32, f32) {
        let (mut sx, mut sy, mut sw) = (0.0f32, 0.0f32, 0.0f32);
        let n = (3.0 * sigma / CONTROL_STEP) as i32;
        let centre = (t / CONTROL_STEP).round() as i32;
        for k in -n..=n {
            let i = (centre + k).clamp(0, self.samples.len() as i32 - 1) as usize;
            let dt = k as f32 * CONTROL_STEP;
            let w = (-0.5 * (dt / sigma).powi(2)).exp();
            sx += w * self.samples[i].x;
            sy += w * self.samples[i].y;
            sw += w;
        }
        (sx / sw, sy / sw)
    }
}
