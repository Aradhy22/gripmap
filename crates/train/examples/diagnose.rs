#![allow(clippy::needless_range_loop)]
//! What a driver does differently (phase 4 diagnosis), on validation worlds with the caution
//! fixed per driver:
//!   1. speed in the 3 s before, on, and after a slick stretch (own-tyre grip under the robot
//!      below 0.3), with and without protective-stop time;
//!   2. trip speed and incidents by the robot's own tyre factor (thirds of the wet factor);
//!   3. trips 1-5 of a robot against trip 21 onwards (trips counted from the start of its life);
//!   4. braking and wiggling on straight, free stretches: deceleration events, action jerk,
//!      steering correction.
//!
//!     diagnose [--robots N] [--steps T] [--threads K] NAME=FILE:c ...
use gripmap_task::model::Model;
use gripmap_task::*;

struct Run {
    name: String,
    c: f32,
    speed: Vec<Vec<f32>>,
    slick: Vec<Vec<bool>>,
    ps: Vec<Vec<bool>>,
    sdist: Vec<Vec<f32>>,
    a: Vec<Vec<[f32; 2]>>,
    straight: Vec<Vec<bool>>,
    life_trip: Vec<Vec<u16>>,
    trips: Vec<(usize, u32, Trip, usize)>,
    tyre: Vec<(f32, f32)>,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str, d: usize| -> usize {
        args.iter().position(|x| x == k).map_or(d, |p| args[p + 1].parse().unwrap())
    };
    let (robots, steps, threads) =
        (get("--robots", 640), get("--steps", 6000), get("--threads", 16));
    let mut runs = vec![];
    for spec in args.iter().filter(|a| a.contains('=') && !a.starts_with("--")) {
        let (name, rest) = spec.split_once('=').unwrap();
        let (file, c) = rest.rsplit_once(':').unwrap();
        let c: f32 = c.parse().unwrap();
        let model = Model::load(file).unwrap();
        let mut cfg = TaskConfig::validation(robots / 10, 10);
        cfg.threads = threads;
        cfg.extra = Extra { window: model.window(), ..Extra::default() };
        if let Model::Mlp { policy, .. } = &model {
            cfg.extra =
                gripmap_task::model::extra_for_width(policy.obs).expect("observation width");
        }
        let mut env = TaskEnv::new(cfg);
        env.set_caution(Some(c));
        let mut driver = model.driver(threads);
        let n = env.len();
        let mut r = Run {
            name: name.into(),
            c,
            speed: vec![Vec::with_capacity(steps); n],
            slick: vec![Vec::with_capacity(steps); n],
            ps: vec![Vec::with_capacity(steps); n],
            sdist: vec![Vec::with_capacity(steps); n],
            a: vec![Vec::with_capacity(steps); n],
            straight: vec![Vec::with_capacity(steps); n],
            life_trip: vec![Vec::with_capacity(steps); n],
            trips: vec![],
            tyre: (0..n).map(|i| (env.truth(i).tyre_dry, env.truth(i).tyre_wet)).collect(),
        };
        let mut acts = vec![0.0f32; n * ACTIONS];
        let mut trip_no = vec![0u32; n];
        let mut since = vec![0.0f32; n];
        let w = env.obs_size();
        for step in 0..steps {
            driver.act(&env, &mut acts);
            for i in 0..n {
                let row = &env.obs()[i * w..(i + 1) * w];
                let t = env.truth(i);
                r.speed[i].push(env.privileged()[i * PRIVILEGED + p::VELOCITY] * 1.5);
                r.slick[i].push(t.grip_own < SLICK_GRIP && t.wetness > 0.3);
                r.ps[i].push(row[o::STOP] > 0.5);
                let sl = r.slick[i][r.slick[i].len() - 1];
                since[i] = if sl {
                    since[i] + r.speed[i][r.speed[i].len() - 1].max(0.0) * 0.1
                } else {
                    0.0
                };
                r.sdist[i].push(if sl { since[i] } else { -1.0 });
                r.a[i].push([acts[2 * i], acts[2 * i + 1]]);
                // free and straight: small curvature on the next 3 preview points, goal far
                let curv = (0..3).map(|k| row[k * 3 + 2].abs()).fold(0.0f32, f32::max);
                r.straight[i].push(curv < 0.15 && row[o::GOAL] * 10.0 > 3.0);
                r.life_trip[i].push(trip_no[i].min(60000) as u16);
            }
            env.step(&acts);
            for t in env.trips() {
                r.trips.push((t.robot, trip_no[t.robot], *t, step));
                trip_no[t.robot] =
                    if t.incident == Incident::None { trip_no[t.robot] + 1 } else { 0 };
            }
        }
        runs.push(r);
    }
    for r in &runs {
        println!(
            "\n=== {} (c = {}), {} robots x {} steps, {} trips",
            r.name,
            r.c,
            r.speed.len(),
            steps,
            r.trips.len()
        );
        // 1. slick stretches
        let (mut pre, mut on, mut on_free, mut post, mut k_ev) =
            ([0.0f64; 4], 0.0f64, 0.0f64, 0.0f64, 0usize);
        let (mut n_on, mut n_on_free) = (0.0f64, 0.0f64);
        let _ = &mut pre;
        let mut pre_s = [0.0f64; 3]; // 3 s before in thirds
        for i in 0..r.speed.len() {
            let sl = &r.slick[i];
            let mut t = 30;
            while t + 1 < steps {
                if sl[t] && !sl[t - 1] && sl[t - 30..t].iter().all(|x| !x) {
                    let mut e = t;
                    while e < steps && sl[e] {
                        e += 1;
                    }
                    if e + 30 > steps {
                        break;
                    }
                    if sl[e..e + 30].iter().all(|x| !x) && e - t >= 3 {
                        k_ev += 1;
                        for q in 0..3 {
                            pre_s[q] += (t - 30 + 10 * q..t - 20 + 10 * q)
                                .map(|x| r.speed[i][x] as f64)
                                .sum::<f64>()
                                / 10.0;
                        }
                        for x in t..e {
                            on += r.speed[i][x] as f64 / (e - t) as f64;
                        }
                        let free: Vec<f64> =
                            (t..e).filter(|&x| !r.ps[i][x]).map(|x| r.speed[i][x] as f64).collect();
                        if !free.is_empty() {
                            on_free += free.iter().sum::<f64>() / free.len() as f64;
                            n_on_free += 1.0;
                        }
                        n_on += 1.0;
                        post += (e..e + 30).map(|x| r.speed[i][x] as f64).sum::<f64>() / 30.0;
                        let _ = &mut pre;
                    }
                    t = e;
                } else {
                    t += 1;
                }
            }
        }
        let k = k_ev.max(1) as f64;
        println!(
            "1. slick stretches (clean entries and exits): {k_ev}\n   speed m/s: 3-2 s before {:.3}, 2-1 s before {:.3}, 1-0 s before {:.3} | on the stretch {:.3} (without protective-stop time {:.3}) | 3 s after {:.3}",
            pre_s[0] / k,
            pre_s[1] / k,
            pre_s[2] / k,
            on / n_on.max(1.0),
            on_free / n_on_free.max(1.0),
            post / k
        );
        // 2. by tyre factor, thirds
        let mut wet: Vec<f32> = r.tyre.iter().map(|x| x.1).collect();
        wet.sort_by(|a, b| a.total_cmp(b));
        let cuts = [wet[wet.len() / 3], wet[2 * wet.len() / 3]];
        println!(
            "2. by the robot's own wet tyre factor (thirds: < {:.2}, < {:.2}, above):",
            cuts[0], cuts[1]
        );
        for g in 0..3 {
            let sel: Vec<&(usize, u32, Trip, usize)> = r
                .trips
                .iter()
                .filter(|t| {
                    let f = r.tyre[t.0].1;
                    (if f < cuts[0] {
                        0
                    } else if f < cuts[1] {
                        1
                    } else {
                        2
                    }) == g
                })
                .collect();
            let n = sel.len().max(1) as f64;
            let sp = sel.iter().map(|t| t.2.speed() as f64).sum::<f64>() / n;
            let inc = sel.iter().filter(|t| t.2.incident != Incident::None).count() as f64 / n;
            let slick: Vec<_> = sel.iter().filter(|t| t.2.crossed_slick).collect();
            let sp_s =
                slick.iter().map(|t| t.2.speed() as f64).sum::<f64>() / slick.len().max(1) as f64;
            let nr = r
                .tyre
                .iter()
                .filter(|x| {
                    let f = x.1;
                    (if f < cuts[0] {
                        0
                    } else if f < cuts[1] {
                        1
                    } else {
                        2
                    }) == g
                })
                .count();
            println!(
                "   third {g} ({nr} robots, {} trips): speed {:.3}, incidents {:.2}%, trips crossing slick: speed {:.3}",
                sel.len(),
                sp,
                100.0 * inc,
                sp_s
            );
        }
        // 3. first trips against later ones
        println!("3. by the number of the trip in the robot's life:");
        for (lo, hi) in [(0u32, 5u32), (5, 10), (10, 20), (20, 1000)] {
            let sel: Vec<&(usize, u32, Trip, usize)> =
                r.trips.iter().filter(|t| t.1 >= lo && t.1 < hi).collect();
            let n = sel.len().max(1) as f64;
            let sp = sel.iter().map(|t| t.2.speed() as f64).sum::<f64>() / n;
            let inc = sel.iter().filter(|t| t.2.incident != Incident::None).count() as f64 / n;
            let slick: Vec<_> = sel.iter().filter(|t| t.2.crossed_slick).collect();
            let sp_s =
                slick.iter().map(|t| t.2.speed() as f64).sum::<f64>() / slick.len().max(1) as f64;
            println!(
                "   trips {:>2}-{:>3}: n {:>6}, speed {:.3}, incidents {:.2}%, slick-crossing trips speed {:.3} (n {})",
                lo + 1,
                if hi >= 1000 { 999 } else { hi },
                sel.len(),
                sp,
                100.0 * inc,
                sp_s,
                slick.len()
            );
        }
        // 5. protective stops by where in a slick stretch they come
        {
            let mut cls = [(0usize, 0usize); 3]; // (stops, failed) for: first metre, later, off a stretch
            let class_of = |i: usize, t: usize| -> usize {
                let d = r.sdist[i][t];
                if d < 0.0 {
                    2
                } else if d <= 1.0 {
                    0
                } else {
                    1
                }
            };
            let mut last = vec![usize::MAX; r.speed.len()];
            // walk through time, so that the last trigger before a trip ends is known
            let mut by_robot: Vec<Vec<&(usize, u32, Trip, usize)>> = vec![vec![]; r.speed.len()];
            for t in &r.trips {
                by_robot[t.0].push(t);
            }
            for i in 0..r.speed.len() {
                let mut tr = by_robot[i].iter().peekable();
                for t in 1..steps {
                    if r.ps[i][t] && !r.ps[i][t - 1] {
                        cls[class_of(i, t)].0 += 1;
                        last[i] = t;
                    }
                    while let Some(x) = tr.peek() {
                        if x.3 != t {
                            break;
                        }
                        if x.2.incident == Incident::Stop && last[i] != usize::MAX {
                            cls[class_of(i, last[i])].1 += 1;
                        }
                        tr.next();
                    }
                }
            }
            let tot: usize = cls.iter().map(|c| c.0).sum();
            println!(
                "5. protective stops ({tot}): where in a slick stretch (distance driven since entering it):"
            );
            for (k, nm) in ["within the first metre", "later in the stretch", "not on a stretch"]
                .iter()
                .enumerate()
            {
                println!(
                    "   {nm:<24} {:>5} stops ({:.0}%), failed {:.2}%",
                    cls[k].0,
                    100.0 * cls[k].0 as f64 / tot.max(1) as f64,
                    100.0 * cls[k].1 as f64 / cls[k].0.max(1) as f64
                );
            }
        }
        // 4. braking and wiggling on straight free stretches
        println!(
            "4. straight free stretches (speed > 0.4 m/s, no protective stop): braking events = deceleration over 1 m/s2 for a step"
        );
        for (label, on_slick, early) in [
            ("dry, trips 1-5", false, Some(true)),
            ("dry, trips 21+", false, Some(false)),
            ("slick", true, None),
        ] {
            let (mut rows, mut brake, mut jerk, mut steer) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for i in 0..r.speed.len() {
                for t in 1..steps {
                    let ok = r.straight[i][t]
                        && !r.ps[i][t]
                        && r.speed[i][t] > 0.4
                        && r.slick[i][t] == on_slick
                        && match early {
                            Some(true) => r.life_trip[i][t] < 5,
                            Some(false) => r.life_trip[i][t] >= 20,
                            None => true,
                        };
                    if ok {
                        rows += 1.0;
                        brake += ((r.speed[i][t - 1] - r.speed[i][t]) / 0.1 > 1.0) as u8 as f64;
                        jerk += (r.a[i][t][0] - r.a[i][t - 1][0]).abs() as f64;
                        steer += r.a[i][t][1].abs() as f64;
                    }
                }
            }
            let n = rows.max(1.0);
            println!(
                "   {label:<15} rows {:>8}: braking events {:.2}% of steps, mean |change of speed action| {:.4}, mean |steering correction| {:.3}",
                rows as u64,
                100.0 * brake / n,
                jerk / n,
                steer / n
            );
        }
    }
}
