//! Tune the rule driver A+ (the rules of F0 with the shared map's expected grip in place of the
//! true one) the way `tune.rs` tuned A and F0: the same number of parameter sets, the same search
//! (the first half random, the second half around the best three, the best five measured again
//! on other validation worlds, the best of those on a third set), plus the numbers of the map's
//! grip (`mu_slick`, `p_unknown`). The map is the fitted one (reports of all 10 robots).
//!
//!     tune_aplus HIND.bin "map params" [sets] [trips] [seed]
use gripmap_sim::rng::Rng;
use gripmap_task::rules::{A_PLUS_GRIP_START, F0_PARAMS, MapGrip, MapRules, Params};
use gripmap_task::score::*;
use gripmap_task::shared_map::{Groups, Hindsight, MapConfig, MapParams, SharedMaps};
use gripmap_task::*;
use std::sync::Mutex;

/// Search ranges of the parameters other than the knob: (low, high, geometric).
const RANGES: [(f32, f32, bool); 14] = [
    (1.0, 1.5, false),  // vmax
    (0.4, 3.0, true),   // brake_ratio
    (0.2, 2.0, true),   // goal_ratio
    (0.0, 0.25, false), // stop_margin
    (0.08, 0.4, true),  // creep
    (0.0, 0.5, false),  // react_time
    (0.0, 0.3, false),  // react_dist
    (0.1, 0.9, false),  // corner_window
    (0.15, 0.7, false), // corner_floor
    (0.0, 1.5, false),  // err_gain
    (0.05, 0.6, true),  // slip_thr
    (0.3, 0.9, false),  // slip_ratio
    (0.2, 2.5, true),   // slip_hold
    (0.2, 3.0, true),   // stop_ratio
];
const GAMMA: (f32, f32) = (0.5, 1.8);

struct Ctx {
    hind: Hindsight,
    map: MapParams,
}

fn encode(p: &Params, g: &MapGrip) -> Vec<f32> {
    let vals = [
        p.vmax,
        p.brake_ratio,
        p.goal_ratio,
        p.stop_margin,
        p.creep,
        p.react_time,
        p.react_dist,
        p.corner_window,
        p.corner_floor,
        p.err_gain,
        p.slip_thr,
        p.slip_ratio,
        p.slip_hold,
        p.stop_ratio,
    ];
    let mut x: Vec<f32> = vals
        .iter()
        .zip(RANGES)
        .map(|(v, (lo, hi, geo))| {
            let t = if geo { (v / lo).ln() / (hi / lo).ln() } else { (v - lo) / (hi - lo) };
            t.clamp(0.0, 1.0)
        })
        .collect();
    x.push(((p.grip_power - GAMMA.0) / (GAMMA.1 - GAMMA.0)).clamp(0.0, 1.0));
    x.push(((g.mu_slick - 0.05) / 0.25).clamp(0.0, 1.0));
    x.push((g.p_unknown / 0.5).clamp(0.0, 1.0));
    x
}

fn decode(x: &[f32], knob: f32) -> (Params, MapGrip) {
    let v = |i: usize| {
        let (lo, hi, geo) = RANGES[i];
        let t = x[i].clamp(0.0, 1.0);
        if geo { lo * (hi / lo).powf(t) } else { lo + (hi - lo) * t }
    };
    (
        Params {
            vmax: v(0),
            a_corner: knob,
            brake_ratio: v(1),
            goal_ratio: v(2),
            stop_margin: v(3),
            creep: v(4),
            react_time: v(5),
            react_dist: v(6),
            corner_window: v(7),
            corner_floor: v(8),
            err_gain: v(9),
            slip_thr: v(10),
            slip_ratio: v(11),
            slip_hold: v(12),
            stop_ratio: v(13),
            grip_power: GAMMA.0 + (GAMMA.1 - GAMMA.0) * x[14].clamp(0.0, 1.0),
        },
        MapGrip {
            mu_dry: 0.6,
            mu_slick: 0.05 + 0.25 * x[15].clamp(0.0, 1.0),
            p_unknown: 0.5 * x[16].clamp(0.0, 1.0),
        },
    )
}

/// The family: A+ at corner allowance `knob`.
struct APlus<'a> {
    params: Params,
    grip: MapGrip,
    ctx: &'a Ctx,
}

impl Family for APlus<'_> {
    fn name(&self) -> String {
        "A+".into()
    }
    fn driver(&self, knob: f32) -> Box<dyn Driver> {
        let cfg =
            MapConfig { params: self.ctx.map, groups: Groups::Size(10), ..MapConfig::default() };
        Box::new(MapRules::new(
            Params { a_corner: knob, ..self.params },
            self.grip,
            SharedMaps::new(cfg, self.ctx.hind.clone(), 1),
        ))
    }
    fn grip_known(&self) -> bool {
        false
    }
    fn knob_range(&self) -> (f32, f32) {
        (0.08, 40.0)
    }
}

/// Speed at the target share of incidents and the knob there, from at most seven runs.
fn objective(x: &[f32], ctx: &Ctx, cfg: &TaskConfig, trips: usize, knob0: f32) -> (f32, f32, f32) {
    let run_at = |k: f32| {
        let (params, grip) = decode(x, 1.0);
        let fam = APlus { params, grip, ctx };
        let c = cfg.clone();
        let mut d = fam.driver(k);
        let tr = run(&c, d.as_mut(), None, trips);
        let s = summarize(&tr);
        (k, s.incidents, s.speed)
    };
    let (lo_k, hi_k) = (0.05f32, 40.0f32);
    let mut pts = vec![run_at(knob0.clamp(lo_k, hi_k))];
    for _ in 0..6 {
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let below = pts.iter().rposition(|p| p.1 <= TARGET);
        let above = below.map_or(Some(0), |b| (b + 1 < pts.len()).then_some(b + 1));
        match (below, above) {
            (Some(b), Some(a)) if pts[a].1 > TARGET => {
                // Bracketed: close enough in knob, or interpolate.
                if pts[a].0 / pts[b].0 < 1.12 {
                    break;
                }
                let f = ((TARGET - pts[b].1) / (pts[a].1 - pts[b].1).max(1e-6)).clamp(0.1, 0.9);
                pts.push(run_at(pts[b].0 * (pts[a].0 / pts[b].0).powf(f)));
            }
            (Some(b), None) => {
                if pts[b].0 >= hi_k {
                    break;
                }
                pts.push(run_at((pts[b].0 * 1.7).min(hi_k)));
            }
            (None, Some(a)) => {
                if pts[a].0 <= lo_k {
                    break;
                }
                pts.push(run_at((pts[a].0 / 1.7).max(lo_k)));
            }
            _ => break,
        }
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    match pts.iter().rposition(|p| p.1 <= TARGET) {
        Some(b) if b + 1 < pts.len() => {
            let (p, q) = (pts[b], pts[b + 1]);
            let f = ((TARGET - p.1) / (q.1 - p.1).max(1e-6)).clamp(0.0, 1.0);
            (p.2 + (q.2 - p.2) * f, p.0 * (q.0 / p.0).powf(f), TARGET)
        }
        Some(b) => (pts[b].2, pts[b].0, pts[b].1),
        // Never below 5%: the speed is no use; rank by incidents.
        None => (0.0, pts[0].0, pts[0].1),
    }
}

fn parallel<T: Send, F: Fn(usize) -> T + Sync>(n: usize, threads: usize, f: F) -> Vec<T> {
    let next = Mutex::new(0usize);
    let out: Mutex<Vec<(usize, T)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = {
                        let mut g = next.lock().unwrap();
                        let i = *g;
                        *g += 1;
                        i
                    };
                    if i >= n {
                        break;
                    }
                    let r = f(i);
                    out.lock().unwrap().push((i, r));
                }
            });
        }
    });
    let mut v = out.into_inner().unwrap();
    v.sort_by_key(|x| x.0);
    v.into_iter().map(|x| x.1).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (hind, base) = Hindsight::load(&a[0]).unwrap();
    let mut map = MapParams::parse(&a[1]).unwrap();
    if !a[1].contains("base=") {
        map.base = base;
    }
    let ctx = Ctx { hind, map };
    let num = |k: usize, d: u64| a.get(k).and_then(|s| s.parse::<u64>().ok()).unwrap_or(d);
    let (sets, trips, seed) = (num(2, 90) as usize, num(3, 2500) as usize, num(4, 1));
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(14);
    let world_set = |first: usize, worlds: usize, threads: usize| {
        let mut c = TaskConfig::validation(worlds, 10);
        c.first_world = first;
        c.threads = threads;
        c
    };
    let tune_cfg = world_set(0, 24, 1);
    let pick_cfg = world_set(1000, 64, 1);
    let name = "A+";
    let d = 17;
    let mut rng = Rng::new(seed * 1000 + 7);
    let t0 = std::time::Instant::now();
    let mut all: Vec<(f32, f32, Vec<f32>)> = Vec::new();
    let start = encode(&F0_PARAMS, &A_PLUS_GRIP_START);
    let half = sets / 2;
    let cands: Vec<Vec<f32>> = (0..half)
        .map(|i| if i == 0 { start.clone() } else { (0..d).map(|_| rng.unit()).collect() })
        .collect();
    let res = parallel(half, threads, |i| {
        objective(&cands[i], &ctx, &tune_cfg, trips, F0_PARAMS.a_corner)
    });
    for (c, r) in cands.iter().zip(&res) {
        all.push((r.0, r.1, c.clone()));
    }
    println!(
        "{name}: random half done, best {:.3} m/s in {:?}",
        all.iter().map(|x| x.0).fold(0.0, f32::max),
        t0.elapsed()
    );
    let mut left = sets - half;
    while left > 0 {
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        let k = left.min(threads);
        let cands: Vec<Vec<f32>> = (0..k)
            .map(|i| {
                all[i % 3].2.iter().map(|x| (x + 0.12 * rng.gaussian()).clamp(0.0, 1.0)).collect()
            })
            .collect();
        let knobs: Vec<f32> = (0..k).map(|i| all[i % 3].1).collect();
        let res = parallel(k, threads, |i| objective(&cands[i], &ctx, &tune_cfg, trips, knobs[i]));
        for (c, r) in cands.iter().zip(&res) {
            all.push((r.0, r.1, c.clone()));
        }
        left -= k;
        println!(
            "{name}: {} of {sets} sets, best {:.3}",
            sets - left,
            all.iter().map(|x| x.0).fold(0.0, f32::max)
        );
    }
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    all.truncate(5);
    let picked = parallel(all.len(), threads.min(5), |i| {
        objective(&all[i].2, &ctx, &pick_cfg, trips * 4, all[i].1)
    });
    let (k, r) = picked.iter().enumerate().max_by(|a, b| a.1.0.total_cmp(&b.1.0)).unwrap();
    let (p, g) = decode(&all[k].2, r.1);
    println!(
        "{name}: chosen: {:.3} m/s at knob {:.3} on the selection worlds (search {:.3})",
        r.0, r.1, all[k].0
    );
    let fam = APlus { params: p, grip: g, ctx: &ctx };
    let mut cfg = world_set(3000, 96, threads);
    cfg.threads = threads;
    // the map driver runs on one thread inside; the worlds are stepped on `threads`
    let tr = run(&cfg, fam.driver(p.a_corner).as_mut(), None, 20_000);
    let s = summarize(&tr);
    println!(
        "{name}: fresh validation worlds, {} trips: {:.3} m/s at {:.2}% incidents; on slippery trips {:.2}%, others {:.2}%  [{:.0?} in all]",
        s.trips,
        s.speed,
        100.0 * s.incidents,
        100.0 * s.incidents_slick,
        100.0 * s.incidents_dry,
        t0.elapsed()
    );
    println!("pub const A_PLUS_PARAMS: Params = {:#?};", p);
    println!("pub const A_PLUS_MAP_GRIP: MapGrip = {:#?};", g);
}
