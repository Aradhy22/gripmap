#![allow(clippy::needless_range_loop)]
//! Quality of the shared map by itself (phase 5, step 1), with robots driven by a phase 4 driver
//! (D) that ignores the map: for the 12 points of the route ahead of every robot (every fifth
//! step) the map's probability of slippery floor against the true floor, for many variants of
//! the fusion at once (each variant has its own maps fed by its own reports).
//!
//!     map_quality --hind H.bin --driver models/D2.policy --c 0.685 --split train|validation
//!                 --worlds 64 --steps 4500 --group 10 --variants grid|NAME:params;...
//!
//! Reports for every variant, over all steps and over the settled part (after `--settle` s):
//! log loss and Brier score against the constant best guess ("skill" is the share of the loss of
//! the constant that is removed), calibration by bins, share of the floor ahead that is known,
//! share of slippery points that the map flags (p > 0.5) and of dry points it flags falsely, and
//! for entries of a slippery stretch into the view (5 m ahead) the share that the map flagged.
use gripmap_task::model::Model;
use gripmap_task::shared_map::*;
use gripmap_task::*;

#[derive(Default, Clone)]
struct Q {
    n: f64,
    y: f64,
    ll: f64,
    brier: f64,
    known: f64,
    slick_flag: f64,
    dry_flag: f64,
    slick_known: f64,
    bins: [[f64; 3]; 7],
    ev: f64,
    ev_flag: f64,
    ev_known: f64,
}

const EDGES: [f32; 6] = [0.02, 0.05, 0.1, 0.3, 0.6, 0.9];

impl Q {
    fn add(&mut self, p: f32, k: f32, y: bool) {
        let pc = p.clamp(1e-4, 1.0 - 1e-4) as f64;
        let yf = y as u8 as f64;
        self.n += 1.0;
        self.y += yf;
        self.ll -= yf * pc.ln() + (1.0 - yf) * (1.0 - pc).ln();
        self.brier += (pc - yf).powi(2);
        self.known += (k > 0.5) as u8 as f64;
        if y {
            self.slick_flag += (p > 0.5) as u8 as f64;
            self.slick_known += (k > 0.5) as u8 as f64;
        } else {
            self.dry_flag += (p > 0.5) as u8 as f64;
        }
        let b = EDGES.iter().position(|&e| p < e).unwrap_or(6);
        self.bins[b][0] += 1.0;
        self.bins[b][1] += p as f64;
        self.bins[b][2] += yf;
    }
}

fn const_ll(rate: f64) -> f64 {
    let r = rate.clamp(1e-6, 1.0 - 1e-6);
    -(r * r.ln() + (1.0 - r) * (1.0 - r).ln())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str, d: &str| -> String {
        a.iter().position(|x| x == k).map_or(d.to_string(), |p| a[p + 1].clone())
    };
    let (hind, base) = Hindsight::load(&get("--hind", "")).unwrap();
    let threads: usize = get("--threads", "12").parse().unwrap();
    let worlds: usize = get("--worlds", "64").parse().unwrap();
    let steps: usize = get("--steps", "4500").parse().unwrap();
    let settle: f64 = get("--settle", "200").parse().unwrap();
    let c: f32 = get("--c", "0.685").parse().unwrap();
    let group: usize = get("--group", "10").parse().unwrap();
    let model = Model::load(get("--driver", "models/D2.policy")).unwrap();
    let mut cfg = match get("--split", "train").as_str() {
        "validation" => TaskConfig::validation(worlds, 10),
        _ => TaskConfig {
            worlds,
            base_seed: get("--seed", "9100").parse().unwrap(),
            ..TaskConfig::default()
        },
    };
    cfg.threads = threads;
    cfg.extra.window = model.window();
    let mut env = TaskEnv::new(cfg);
    env.set_caution(Some(c));
    let mut driver = model.driver(threads);
    // variants
    let dirt = Dirt::default();
    let mut variants: Vec<(String, MapParams, Dirt)> = vec![];
    let spec = get("--variants", "grid");
    let defaults = MapParams { base, ..MapParams::default() };
    if spec == "grid" {
        let mut add = |f: Fusion, tau: f32, sigma: f32, gain: f32, clip: f32| {
            let n = match f {
                Fusion::Sum => "sum",
                Fusion::Latest => "latest",
                Fusion::Max => "max",
            };
            let p = MapParams { tau, sigma, gain, clip, prior: 0.04, fusion: f, ..defaults };
            variants.push((
                format!("{n} tau={tau} sigma={sigma} gain={gain} clip={clip}"),
                p,
                dirt,
            ));
        };
        for tau in [60.0f32, 200.0, 600.0] {
            for sigma in [0.25f32, 0.5] {
                for gain in [0.5f32, 1.0] {
                    for clip in [2.0f32, 5.0] {
                        add(Fusion::Sum, tau, sigma, gain, clip);
                    }
                }
            }
        }
        for tau in [60.0f32, 200.0] {
            for sigma in [0.25f32, 0.5] {
                for gain in [1.0f32, 1.5, 2.0] {
                    add(Fusion::Max, tau, sigma, gain, 6.0);
                }
            }
        }
        for tau in [200.0f32, 600.0] {
            for sigma in [0.0f32, 0.5] {
                for gain in [1.0f32, 1.5] {
                    add(Fusion::Latest, tau, sigma, gain, 6.0);
                }
            }
        }
    } else {
        for part in spec.split(';') {
            let (name, p) = part.split_once(':').unwrap_or((part, ""));
            let mut mp = MapParams::parse(p).unwrap();
            if !p.contains("base=") {
                mp.base = base;
            }
            variants.push((name.to_string(), mp, dirt));
        }
    }
    let mut maps: Vec<SharedMaps> = variants
        .iter()
        .map(|(_, p, d)| {
            SharedMaps::new(
                MapConfig {
                    params: *p,
                    dirt: *d,
                    groups: Groups::Size(group),
                    mode: Mode::Reports,
                },
                hind.clone(),
                threads,
            )
        })
        .collect();
    let nv = variants.len();
    let n = env.len();
    let mut all = vec![Q::default(); nv];
    let mut settled = vec![Q::default(); nv];
    let mut prev_slick = vec![false; n];
    let mut acts = vec![0.0f32; n * ACTIONS];
    let t0 = std::time::Instant::now();
    let mut t_maps = 0.0f64;
    for m in maps.iter_mut() {
        m.update(&env);
    }
    for step in 0..steps {
        driver.act(&env, &mut acts);
        env.step(&acts);
        let tm = std::time::Instant::now();
        for m in maps.iter_mut() {
            m.update(&env);
        }
        t_maps += tm.elapsed().as_secs_f64();
        if step % 5 != 0 {
            continue;
        }
        let time = env.time();
        let tf = time as f32;
        for i in 0..n {
            let v = env.view(i);
            let (world, _) = env.world_of(i);
            let len = v.length;
            let s0 = v.s.clamp(0.0, len);
            // truth and map beliefs at the preview points
            let mut truth = [false; 12];
            let mut pts = [[(0.0f32, 0.0f32); 3]; 12];
            for (j, ds) in PREVIEW_S.iter().enumerate() {
                let (q, _) = v.route.at(s0 + ds);
                let idx = (((s0 + ds).min(len) / DS).round() as usize).min(v.route.p.len() - 1);
                let nrm = v.route.normal(idx);
                for (l, d) in [0.0f32, 0.25, -0.25].iter().enumerate() {
                    pts[j][l] = (q.0 + nrm.0 * d, q.1 + nrm.1 * d);
                }
                truth[j] = pts[j].iter().any(|p| world.floor().contact(p.0, p.1, tf).mu() < 0.3);
            }
            let now_slick = truth.iter().any(|&x| x);
            let entry = now_slick && !prev_slick[i];
            prev_slick[i] = now_slick;
            let per = env.robots_per_world();
            for (vi, m) in maps.iter().enumerate() {
                let mw = &m.worlds[i / per];
                let g = mw.group_of(i % per);
                let mut first_slick: Option<(f32, f32)> = None;
                for j in 0..12 {
                    let mut best = (-1.0f32, 0.0f32);
                    for p in pts[j] {
                        let (pp, kk) = mw.belief(g, p.0, p.1, tf);
                        if pp > best.0 {
                            best = (pp, kk);
                        }
                    }
                    all[vi].add(best.0, best.1, truth[j]);
                    if time >= settle {
                        settled[vi].add(best.0, best.1, truth[j]);
                    }
                    if truth[j] && first_slick.is_none() {
                        first_slick = Some(best);
                    }
                }
                if entry {
                    let (p, k) = first_slick.unwrap();
                    let (flag, known) = ((p > 0.5) as u8 as f64, (k > 0.5) as u8 as f64);
                    all[vi].ev += 1.0;
                    all[vi].ev_flag += flag;
                    all[vi].ev_known += known;
                    if time >= settle {
                        settled[vi].ev += 1.0;
                        settled[vi].ev_flag += flag;
                        settled[vi].ev_known += known;
                    }
                }
            }
        }
    }
    eprintln!(
        "{} robots x {steps} steps, {nv} variants: {:.0?} (maps {:.0}s)",
        n,
        t0.elapsed(),
        t_maps
    );
    let stat = |q: &Q| {
        let cl = const_ll(q.y / q.n.max(1.0));
        let skill = 1.0 - (q.ll / q.n.max(1.0)) / cl;
        (skill, q.ll / q.n.max(1.0), q.brier / q.n.max(1.0))
    };
    let mut order: Vec<usize> = (0..nv).collect();
    order.sort_by(|&x, &y| stat(&settled[y]).0.total_cmp(&stat(&settled[x]).0));
    println!(
        "split {} worlds {worlds} steps {steps} group {group} driver {} c {c}; slick share of route points ahead {:.2}% (settled {:.2}%)",
        get("--split", "train"),
        get("--driver", "models/D2.policy"),
        100.0 * all[0].y / all[0].n,
        100.0 * settled[0].y / settled[0].n
    );
    println!(
        "variant | skill(all) skill(settled) logloss brier | known% flagged-slick% false-alarm% | entries flagged% known%"
    );
    for &vi in &order {
        let (sa, _, _) = stat(&all[vi]);
        let (ss, ll, br) = stat(&settled[vi]);
        let q = &settled[vi];
        println!(
            "{} | {:.3} {:.3} {:.4} {:.4} | {:.1} {:.1} {:.2} | {} {:.1} {:.1}",
            variants[vi].0,
            sa,
            ss,
            ll,
            br,
            100.0 * q.known / q.n,
            100.0 * q.slick_flag / q.y.max(1.0),
            100.0 * q.dry_flag / (q.n - q.y).max(1.0),
            q.ev as u64,
            100.0 * q.ev_flag / q.ev.max(1.0),
            100.0 * q.ev_known / q.ev.max(1.0)
        );
    }
    if !get("--calibration", "").is_empty() || nv <= 4 {
        for &vi in order.iter().take(nv.min(4)) {
            println!(
                "calibration of {} (settled): bin (p<{:?}) n, mean p, true rate",
                variants[vi].0, EDGES
            );
            for (b, x) in settled[vi].bins.iter().enumerate() {
                println!(
                    "   bin {b}: n {:>9} mean p {:.4} true {:.4}",
                    x[0] as u64,
                    x[1] / x[0].max(1.0),
                    x[2] / x[0].max(1.0)
                );
            }
        }
    }
}
