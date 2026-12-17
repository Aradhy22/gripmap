//! Is it worth knowing how slippery the floor is? A scripted driver follows the same routes
//! with three kinds of knowledge: none, the grip under its wheels, the grip ahead.
//! The results that shaped the project's task are in docs/PLAN.md.
//!
//! `cargo run --release -p gripmap-sim --example value_of_grip` (about a minute)

use gripmap_sim::{CONTROL_STEP, Command, TyreParams, plan, rng::Rng, variety::Split, world::*};
type P = (f32, f32);
const G: f32 = 9.81;
const DS: f32 = 0.1;
#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Blind,
    Feels,
    Map,
}
#[derive(Clone, Copy)]
struct Scene {
    name: &'static str,
    smoothing: usize,
    slick: usize,
    vmax: f32,
}

fn dist(a: P, b: P) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// Evenly spaced, smoothed path with curvature.
fn smooth(route: &[P], passes: usize) -> (Vec<P>, Vec<f32>) {
    let mut p = vec![route[0]];
    for w in route.windows(2) {
        let n = (dist(w[0], w[1]) / DS).ceil().max(1.0) as usize;
        for k in 1..=n {
            let t = k as f32 / n as f32;
            p.push((w[0].0 + (w[1].0 - w[0].0) * t, w[0].1 + (w[1].1 - w[0].1) * t));
        }
    }
    for _ in 0..passes {
        let q = p.clone();
        for i in 1..p.len() - 1 {
            p[i] = (
                0.25 * q[i - 1].0 + 0.5 * q[i].0 + 0.25 * q[i + 1].0,
                0.25 * q[i - 1].1 + 0.5 * q[i].1 + 0.25 * q[i + 1].1,
            );
        }
    }
    let n = p.len();
    let k = (0..n)
        .map(|i| {
            let (a, b, c) = (p[i.saturating_sub(3)], p[i], p[(i + 3).min(n - 1)]);
            let (h1, h2) = ((b.1 - a.1).atan2(b.0 - a.0), (c.1 - b.1).atan2(c.0 - b.0));
            let d = gripmap_sim::robot::wrap_angle(h2 - h1);
            if i < 3 || i + 3 >= n { 0.0 } else { d / (0.5 * (dist(a, b) + dist(b, c))).max(1e-3) }
        })
        .collect();
    (p, k)
}

struct Out {
    speed: f32,
    err95: f32,
    worst: f32,
    over: f32,
    done: bool,
    hits: usize,
}

fn run(seed: u64, mode: Mode, a: f32, sc: Scene) -> Option<Out> {
    let mut w = World::new(WorldConfig {
        robots: 1,
        seed,
        split: Split::Test,
        hall: None,
        robot_contacts: false,
        puddles: true,
    });
    let mut rng = Rng::new(seed ^ 0xABCD);
    let r = w.robot(0);
    let start = (r.x, r.y);
    let mut route = None;
    for _ in 0..50 {
        let g = w.hall().random_free_pose(&mut rng, 0.25);
        if dist(start, (g.0, g.1)) > 9.0 {
            route = plan(w.hall(), start, (g.0, g.1), &[]);
            if route.is_some() {
                break;
            }
        }
    }
    let (p, k) = smooth(&route?, sc.smoothing);
    let n = p.len();
    // start aligned with the path
    {
        let r = w.robot_mut(0);
        r.yaw = (p[5].1 - p[0].1).atan2(p[5].0 - p[0].0);
    }
    let tyre: TyreParams = w.robot(0).params.tyre.clone();
    let vmax = sc.vmax;
    // Freshly mopped stretches of polished floor along the route, some at the goal.
    for z in 0..sc.slick {
        let i = if z == 0 && rng.unit() < 0.5 {
            p.len() - 1
        } else {
            (rng.unit() * (p.len() - 1) as f32) as usize
        };
        let q = p[i];
        let h = (rng.range(0.8, 1.8), rng.range(0.8, 1.8));
        w.floor_mut().fill_rect(q.0, q.1, h.0, h.1, gripmap_sim::Surface::Polished);
        w.floor_mut().spill(q.0, q.1, h.0.max(h.1) * 1.2, 0.0);
    }
    let (mut at, mut integ, mut errs, mut hits, mut vcmd) =
        (0usize, 0.0f32, vec![], 0usize, 0.0f32);
    let mut v = vec![0.0f32; n];
    let mut arrived: Option<f32> = None;
    let len = n as f32 * DS;
    for step in 0..6000 {
        let t = w.time() as f32;
        let r = w.robot(0);
        let (x, y, yaw, yr) = (r.x, r.y, r.yaw, r.yaw_rate);
        let (s, c) = yaw.sin_cos();
        // progress and cross-track error
        let hi = (at + 15).min(n - 1);
        let mut best = (f32::MAX, at);
        for (i, q) in p.iter().enumerate().take(hi + 1).skip(at) {
            let d = dist(*q, (x, y));
            if d < best.0 {
                best = (d, i);
            }
        }
        at = best.1;
        if arrived.is_none() {
            errs.push(best.0);
        }
        // Past the end: signed distance beyond the goal along the final direction.
        let e = (p[n - 1].0 - p[n - 5].0, p[n - 1].1 - p[n - 5].1);
        let el = e.0.hypot(e.1).max(1e-3);
        let beyond = ((x - p[n - 1].0) * e.0 + (y - p[n - 1].1) * e.1) / el;
        let (vx, vy) = r.velocity();
        if at + 3 >= n && vx.hypot(vy) < 0.02 && arrived.is_some() || t > 110.0 {
            errs.sort_by(|a, b| a.total_cmp(b));
            let m = errs.len();
            return Some(Out {
                speed: len / arrived.unwrap_or(t).max(0.1),
                err95: errs[m * 95 / 100],
                worst: errs[m - 1],
                over: beyond.max(0.0),
                done: arrived.is_some(),
                hits,
            });
        }
        if arrived.is_none() && beyond > -0.15 && at + 8 >= n {
            arrived = Some(t);
        }
        if step % 25 == 0 {
            let grip = |q: P| tyre.grip(&w.floor().contact(q.0, q.1, t));
            let here = (0..4)
                .map(|i| {
                    let q = r.wheel_world(i);
                    grip(q)
                })
                .sum::<f32>()
                / 4.0;
            let acc: Vec<f32> = (0..n)
                .map(|i| match mode {
                    Mode::Blind => a,
                    Mode::Feels => a * G * here,
                    Mode::Map => {
                        let (u, d) = (p[i.saturating_sub(2)], p[(i + 2).min(n - 1)]);
                        let l = dist(u, d).max(1e-3);
                        let (nx, ny) = (-(d.1 - u.1) / l, (d.0 - u.0) / l);
                        let q = p[i];
                        let m = [0.0, 0.25, -0.25]
                            .iter()
                            .map(|o| grip((q.0 + nx * o, q.1 + ny * o)))
                            .fold(f32::MAX, f32::min);
                        a * G * m
                    }
                })
                .collect();
            for i in 0..n {
                v[i] = vmax.min((acc[i] / k[i].abs().max(1e-3)).sqrt());
            }
            v[n - 1] = 0.0;
            for i in (0..n - 1).rev() {
                v[i] = v[i].min((v[i + 1] * v[i + 1] + 2.0 * acc[i].min(2.0) * DS).sqrt());
            }
        }
        let look = 0.45 + 0.35 * vcmd;
        let mut j = at;
        while j + 1 < n && dist(p[j], (x, y)) < look {
            j += 1;
        }
        let (dx, dy) = (p[j].0 - x, p[j].1 - y);
        let (fx, fy) = (c * dx + s * dy, -s * dx + c * dy);
        let l2 = (fx * fx + fy * fy).max(0.04);
        let ahead = (at + (vcmd * 0.12 / DS) as usize).min(n - 1);
        let heading = fy.atan2(fx);
        let mut target = v[at].min(v[ahead]);
        if arrived.is_none() {
            target = target.max(0.12)
        } else {
            target = 0.0
        }
        if heading.abs() > 1.0 {
            target = 0.0;
        }
        vcmd += (target - vcmd).clamp(-4.0 * CONTROL_STEP, 1.2 * CONTROL_STEP);
        let want = if heading.abs() > 1.0 {
            1.2 * heading.signum()
        } else {
            (vcmd.max(0.15) * 2.0 * fy / l2).clamp(-2.0, 2.0)
        };
        integ = (integ + 3.0 * (want - yr) * CONTROL_STEP).clamp(-1.5, 1.5);
        let cmd = Command { linear: vcmd, angular: want + 0.5 * (want - yr) + integ };
        w.step(&[cmd]);
        hits += w.contacts().len().min(1);
    }
    None
}

fn main() {
    let runs: u64 = 400;
    let scenes = [
        Scene { name: "as before", smoothing: 60, slick: 0, vmax: 1.5 },
        Scene { name: "mopped floor, gentle turns", smoothing: 60, slick: 3, vmax: 1.5 },
        Scene { name: "mopped floor, tight turns", smoothing: 8, slick: 3, vmax: 1.5 },
    ];
    for sc in scenes {
        println!(
            "\n== {}\n{:<6}{:>5} | speed  err95  worst>30cm  overshoot: mean  >20cm | incident runs | fail touch",
            sc.name, "mode", "a"
        );
        for (mode, list) in [
            (Mode::Blind, vec![0.1, 0.2, 0.35, 0.6, 1.0, 1.8, 3.0]),
            (Mode::Feels, vec![0.15, 0.25, 0.4, 0.6, 0.8, 1.0]),
            (Mode::Map, vec![0.15, 0.25, 0.4, 0.6, 0.8, 1.0]),
        ] {
            for a in list {
                let outs: Vec<Out> = std::thread::scope(|s| {
                    let hs: Vec<_> = (0..8u64)
                        .map(|h| {
                            s.spawn(move || {
                                (0..runs)
                                    .filter(|s| s % 8 == h)
                                    .filter_map(|s| run(s * 7 + 1, mode, a, sc))
                                    .collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
                });
                let n = outs.len() as f32;
                let pc = |f: &dyn Fn(&Out) -> bool| {
                    100.0 * outs.iter().filter(|o| f(o)).count() as f32 / n
                };
                let me = |f: &dyn Fn(&Out) -> f32| outs.iter().map(f).sum::<f32>() / n;
                println!(
                    "{:<6}{a:>5.2} | {:>5.2} {:>6.3} {:>8.1}% {:>15.3} {:>6.1}% | {:>8.1}% | {:>4} {:>4}",
                    format!("{mode:?}"),
                    me(&|o| o.speed),
                    me(&|o| o.err95),
                    pc(&|o| o.worst > 0.3),
                    me(&|o| o.over),
                    pc(&|o| o.over > 0.2),
                    pc(&|o| o.worst > 0.3 || o.over > 0.2 || o.hits > 0 || !o.done),
                    outs.iter().filter(|o| !o.done).count(),
                    outs.iter().filter(|o| o.hits > 0).count()
                );
            }
        }
    }
}
