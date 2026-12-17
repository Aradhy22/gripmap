#![allow(clippy::needless_range_loop)]
//! Phase 6a, before training G: how much of the slippery floor coming into view is announced or
//! flagged by the map, for shares 0, 0.5 and 1, and which time constant of the fading of the
//! announcement predicts slippery floor best. Robots are driven by an E policy (its own map).
//!
//!   announce_quality --driver FILE --c C [--split train|validation] [--worlds 64] [--steps 4500]
use gripmap_task::announce::*;
use gripmap_task::model::{MappedDriver, Model};
use gripmap_task::shared_map::Groups;
use gripmap_task::*;

const TAUS: [f32; 7] = [30.0, 60.0, 120.0, 240.0, 480.0, 1000.0, 1e9];
const SHARES: [f32; 3] = [0.0, 0.5, 1.0];

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str, d: &str| -> String {
        a.iter().position(|x| x == k).map_or(d.to_string(), |p| a[p + 1].clone())
    };
    let threads: usize = get("--threads", "12").parse().unwrap();
    let worlds: usize = get("--worlds", "64").parse().unwrap();
    let steps: usize = get("--steps", "4500").parse().unwrap();
    let c: f32 = get("--c", "0.4").parse().unwrap();
    let model = Model::load(get("--driver", "")).unwrap();
    let Model::Mapped(m) = &model else { panic!("an E policy is needed") };
    let mut cfg = match get("--split", "train").as_str() {
        "validation" => TaskConfig::validation(worlds, 10),
        _ => TaskConfig { worlds, base_seed: 9100, ..TaskConfig::default() },
    };
    cfg.threads = threads;
    cfg.extra.window = model.window();
    let mut env = TaskEnv::new(cfg);
    env.set_caution(Some(c));
    let mut driver = MappedDriver::new(m.clone(), threads);
    driver.config.groups = Groups::Size(10);
    // announcers: the three shares at tau 120, and share 1 at the other time constants
    let mut anns: Vec<Announcer> = SHARES
        .iter()
        .map(|&s| Announcer::new(AnnounceConfig { share: Share::Fixed(s), ..Default::default() }))
        .collect();
    let mut tau_anns: Vec<Announcer> = TAUS
        .iter()
        .map(|&t| Announcer::new(AnnounceConfig { tau: t, ..Default::default() }))
        .collect();
    let n = env.len();
    let per = env.robots_per_world();
    let mut acts = vec![0.0f32; n * ACTIONS];
    let mut prev_slick = vec![false; n];
    // entries: [share][flagged by map, announced, either]
    let mut entries = 0.0f64;
    let mut hit = [[0.0f64; 3]; 3];
    // calibration of the feature by tau: bins of the feature, (n, slick)
    let mut bins = vec![[[0.0f64; 2]; 12]; TAUS.len()];
    let (mut pts_n, mut pts_slick) = (0.0f64, 0.0f64);
    for step in 0..steps {
        driver.act(&env, &mut acts);
        for x in anns.iter_mut().chain(tau_anns.iter_mut()) {
            x.update(&env);
        }
        if step % 5 == 0 {
            let time = env.time() as f32;
            let maps = driver.maps.as_ref().unwrap();
            for i in 0..n {
                let v = env.view(i);
                let (world, _) = env.world_of(i);
                let w = i / per;
                let mw = &maps.worlds[w];
                let g = mw.group_of(i % per);
                let len = v.length;
                let s0 = v.s.clamp(0.0, len);
                let mut truth = [false; 12];
                let mut flag = [false; 12];
                let mut pts = [[(0.0f32, 0.0f32); 3]; 12];
                for (j, ds) in PREVIEW_S.iter().enumerate() {
                    let (q, _) = v.route.at(s0 + ds);
                    let idx = (((s0 + ds).min(len) / DS).round() as usize).min(v.route.p.len() - 1);
                    let nrm = v.route.normal(idx);
                    for (l, d) in [0.0f32, 0.25, -0.25].iter().enumerate() {
                        pts[j][l] = (q.0 + nrm.0 * d, q.1 + nrm.1 * d);
                    }
                    truth[j] =
                        pts[j].iter().any(|p| world.floor().contact(p.0, p.1, time).mu() < 0.3);
                    flag[j] = pts[j].iter().any(|p| mw.belief(g, p.0, p.1, time).0 > 0.5);
                }
                let slick = truth.iter().any(|&x| x);
                let entry = slick && !prev_slick[i];
                prev_slick[i] = slick;
                if time < 200.0 {
                    continue;
                }
                if entry {
                    let j = truth.iter().position(|&x| x).unwrap();
                    entries += 1.0;
                    for (si, an) in anns.iter().enumerate() {
                        let ann = pts[j].iter().any(|p| an.worlds[w].at(p.0, p.1, time) > 0.0);
                        hit[si][0] += flag[j] as u8 as f64;
                        hit[si][1] += ann as u8 as f64;
                        hit[si][2] += (ann || flag[j]) as u8 as f64;
                    }
                }
                for j in 0..12 {
                    pts_n += 1.0;
                    pts_slick += truth[j] as u8 as f64;
                    for (ti, an) in tau_anns.iter().enumerate() {
                        let f = pts[j]
                            .iter()
                            .map(|p| an.worlds[w].at(p.0, p.1, time))
                            .fold(0.0, f32::max);
                        let b = if f == 0.0 { 0 } else { 1 + ((f * 10.999) as usize).min(10) };
                        bins[ti][b][0] += 1.0;
                        bins[ti][b][1] += truth[j] as u8 as f64;
                    }
                }
            }
        }
        env.step(&acts);
    }
    println!(
        "driver {} c {c} split {} worlds {worlds} steps {steps}; slippery stretches coming into view after 200 s: {entries}",
        get("--driver", ""),
        get("--split", "train")
    );
    println!(
        "share | missed by the map alone | missed (not announced) | missed (neither announced nor flagged)"
    );
    for (si, s) in SHARES.iter().enumerate() {
        println!(
            "{s} | {:.1}% | {:.1}% | {:.1}%",
            100.0 * (1.0 - hit[si][0] / entries),
            100.0 * (1.0 - hit[si][1] / entries),
            100.0 * (1.0 - hit[si][2] / entries)
        );
    }
    println!(
        "tau | log loss of the binned feature as a predictor of slippery floor ahead (constant: {:.4}) | slick share where announced / not",
        {
            let r = pts_slick / pts_n;
            -(r * r.ln() + (1.0 - r) * (1.0 - r).ln())
        }
    );
    for (ti, t) in TAUS.iter().enumerate() {
        let mut ll = 0.0;
        for b in &bins[ti] {
            if b[0] > 0.0 {
                let r = (b[1] / b[0]).clamp(1e-6, 1.0 - 1e-6);
                ll -= b[1] * r.ln() + (b[0] - b[1]) * (1.0 - r).ln();
            }
        }
        let ann_n: f64 = bins[ti][1..].iter().map(|b| b[0]).sum();
        let ann_s: f64 = bins[ti][1..].iter().map(|b| b[1]).sum();
        println!(
            "{t} | {:.4} | {:.1}% / {:.2}%",
            ll / pts_n,
            100.0 * ann_s / ann_n.max(1.0),
            100.0 * bins[ti][0][1] / bins[ti][0][0].max(1.0)
        );
    }
}
