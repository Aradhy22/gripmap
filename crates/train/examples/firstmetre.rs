//! Protective stops in the first metre of a slippery stretch and later in it, split by whether
//! this robot, or another robot of its group, had crossed the stretch since it was mopped
//! (phase 5). Test worlds, caution fixed per driver.
//!
//!     firstmetre [--robots N] [--steps T] [--threads K] [--group G] NAME=FILE:c[,gN] ...
//!
//! "Before" counts robots that were on the mopped stretch earlier in the run (stretches mopped
//! before the run started count as not crossed). `--group` is the size of the groups used for
//! this classification (default 10, whatever the driver shares).
use gripmap_task::model::{MappedDriver, Model};
use gripmap_task::shared_map::Groups;
use gripmap_task::*;
use std::collections::HashMap;

#[derive(Default, Clone, Copy)]
struct Cnt {
    stops: u32,
    failed: u32,
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str, d: usize| -> usize {
        a.iter().position(|x| x == k).map_or(d, |p| a[p + 1].parse().unwrap())
    };
    let (robots, steps, threads, group) =
        (get("--robots", 640), get("--steps", 6000), get("--threads", 12), get("--group", 10));
    for spec in a.iter().filter(|s| s.contains('=') && !s.starts_with("--")) {
        let (name, rest) = spec.split_once('=').unwrap();
        let (file, opts) = rest.rsplit_once(':').unwrap();
        let mut c = 0.5f32;
        let mut g: Option<usize> = None;
        let mut share: Option<f32> = None;
        for o in opts.split(',') {
            if let Some(x) = o.strip_prefix("share") {
                share = Some(x.parse().unwrap());
            } else if let Some(x) = o.strip_prefix('g') {
                g = Some(x.parse().unwrap());
            } else {
                c = o.trim_start_matches('c').parse().unwrap();
            }
        }
        let model = Model::load(file).unwrap();
        let mut cfg = TaskConfig::test(robots / 10, 10);
        cfg.first_world = get("--first-world", gripmap_task::TEST_FIRST);
        cfg.threads = threads;
        cfg.extra.window = model.window();
        if let Model::Mlp { policy, .. } = &model {
            cfg.extra =
                gripmap_task::model::extra_for_width(policy.obs).expect("observation width");
        }
        let mut env = TaskEnv::new(cfg);
        env.set_caution(Some(c));
        let mut driver: Box<dyn Driver> = match &model {
            Model::Mapped(m) => {
                let mut d = MappedDriver::new(m.clone(), threads);
                if let Some(g) = g {
                    d.config.groups = Groups::Size(g);
                }
                if let (Some(x), Some(a)) = (share, d.announce.as_mut()) {
                    a.share = gripmap_task::announce::Share::Fixed(x);
                }
                Box::new(d)
            }
            m => m.driver(threads),
        };
        let n = env.len();
        let per = env.robots_per_world();
        let w = env.obs_size();
        let mut acts = vec![0.0f32; n * ACTIONS];
        // per (world, mop) and robot: entries, first entry time, whether inside now
        type Key = (usize, u32, u32);
        let mut reg: HashMap<Key, Vec<(u32, f32, bool, f32)>> = HashMap::new();
        let mut since = vec![-1.0f32; n];
        let mut was_ps = vec![false; n];
        let mut last: Vec<Option<(usize, usize)>> = vec![None; n]; // (class in stretch, status)
        // [first metre, later][status own, others, nobody]
        let mut cnt = [[Cnt::default(); 3]; 2];
        let mut off = Cnt::default();
        for step in 0..steps {
            driver.act(&env, &mut acts);
            let time = env.time() as f32;
            for i in 0..n {
                let (world, k) = env.world_of(i);
                let (wi, r) = (i / per, world.robot(k));
                // robot inside which mopped stretches
                for m in env.mops(wi) {
                    let key = (wi, m.time.to_bits(), m.x0.to_bits());
                    let inside = r.x >= m.x0 && r.x <= m.x1 && r.y >= m.y0 && r.y <= m.y1;
                    let e =
                        reg.entry(key).or_insert_with(|| vec![(0, f32::INFINITY, false, 0.0); per]);
                    let rec = &mut e[k];
                    if inside && !rec.2 {
                        rec.0 += 1;
                        if rec.0 == 1 {
                            rec.1 = time;
                        }
                        rec.3 = time;
                    }
                    rec.2 = inside;
                }
                let t = env.truth(i);
                let slick = t.grip_own < SLICK_GRIP && t.wetness > 0.3;
                let speed = env.privileged()[i * PRIVILEGED + p::VELOCITY] * 1.5;
                since[i] = if slick { since[i].max(0.0) + speed.max(0.0) * 0.1 } else { -1.0 };
                let ps = env.obs()[i * w + o::STOP] > 0.5;
                if ps && !was_ps[i] {
                    // status: which stretch is the robot on
                    let mut status = 2usize;
                    let mut found = false;
                    for m in env.mops(wi) {
                        if r.x >= m.x0 && r.x <= m.x1 && r.y >= m.y0 && r.y <= m.y1 {
                            let key = (wi, m.time.to_bits(), m.x0.to_bits());
                            let e = &reg[&key];
                            let me = e[k];
                            let g0 = k / group * group;
                            let others = (g0..(g0 + group).min(per))
                                .filter(|&q| q != k)
                                .any(|q| e[q].1 < me.3 && e[q].0 > 0);
                            status = if me.0 >= 2 {
                                0
                            } else if others {
                                1
                            } else {
                                2
                            };
                            found = true;
                            break;
                        }
                    }
                    let _ = found;
                    last[i] = if since[i] < 0.0 {
                        None
                    } else {
                        Some((usize::from(since[i] > 1.0), status))
                    };
                    match last[i] {
                        Some((c, s)) => cnt[c][s].stops += 1,
                        None => off.stops += 1,
                    }
                }
                was_ps[i] = ps;
            }
            env.step(&acts);
            for tr in env.trips() {
                if tr.incident == Incident::Stop {
                    match last[tr.robot] {
                        Some((c, s)) => cnt[c][s].failed += 1,
                        None => off.failed += 1,
                    }
                }
            }
            let _ = step;
        }
        println!(
            "== {name} (c = {c}{}), {n} robots x {steps} steps",
            g.map_or(String::new(), |g| format!(", groups of {g}"))
        );
        let label = [
            "this robot crossed it before",
            "only others of the group crossed it before",
            "nobody crossed it before",
        ];
        for (ci, cn) in ["first metre", "later in the stretch"].iter().enumerate() {
            let tot: u32 = cnt[ci].iter().map(|c| c.stops).sum();
            let fail: u32 = cnt[ci].iter().map(|c| c.failed).sum();
            println!("  {cn}: {tot} stops, failed {:.2}%", 100.0 * fail as f64 / tot.max(1) as f64);
            for s in 0..3 {
                let c = cnt[ci][s];
                println!(
                    "     {:<44} {:>5} stops, failed {:>3} = {:.2}%",
                    label[s],
                    c.stops,
                    c.failed,
                    100.0 * c.failed as f64 / c.stops.max(1) as f64
                );
            }
        }
        println!(
            "  not on a stretch: {} stops, failed {:.2}%",
            off.stops,
            100.0 * off.failed as f64 / off.stops.max(1) as f64
        );
    }
}
