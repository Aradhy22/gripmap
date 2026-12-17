#![allow(clippy::needless_range_loop)]
//! Evaluate grip sensors on recorded drives (validation worlds): error and calibration of the
//! floor grip estimate overall and by what the robot is doing, how long after entering a slick
//! stretch it notices, and the robot's own tyre factor against the number of trips.
//!
//!     eval_sensor --data VALIDATION.bin --prior "a b c d" NAME=SENSOR.bin[:kappa] ...
//!
//! `kappa` (window sensors) turns on the fusion of the tyre factor over time.
use gripmap_task::model::*;
use gripmap_task::policy::{Activation, Layer, Policy};
use gripmap_task::{OBS, o};
use gripmap_train::sensor::{Drives, label};
use rayon::prelude::*;

const SLICK: f32 = 0.30;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sit {
    Rest,
    Stop,
    Braking,
    Accel,
    Turning,
    Steady,
}
const SITS: [(Sit, &str); 6] = [
    (Sit::Steady, "steady straight"),
    (Sit::Turning, "turning"),
    (Sit::Accel, "accelerating"),
    (Sit::Braking, "braking"),
    (Sit::Stop, "protective stop"),
    (Sit::Rest, "at rest"),
];

fn situation(d: &Drives, i: usize, t: usize) -> Sit {
    let (vx, wz) = (d.lab(i, t, label::VX), d.lab(i, t, label::WZ));
    let acc = if t > 0 { (vx - d.lab(i, t - 1, label::VX)) / 0.1 } else { 0.0 };
    if d.row(i, t)[o::STOP] > 0.5 {
        Sit::Stop
    } else if vx.abs() < 0.05 && wz.abs() < 0.1 {
        Sit::Rest
    } else if acc < -0.6 {
        Sit::Braking
    } else if acc > 0.4 {
        Sit::Accel
    } else if wz.abs() > 0.4 {
        Sit::Turning
    } else {
        Sit::Steady
    }
}

#[derive(Default, Clone)]
struct Acc {
    n: f64,
    se: f64,
    se_const: f64,
    abs_g: f64,
    abs_g_const: f64,
    sigma: f64,
    z2: f64,
    in1: f64,
    in2: f64,
    nll: f64,
    nll_const: f64,
}

impl Acc {
    fn add(&mut self, y: f32, mu: f32, lv: f32, c: f32, cs: f32) {
        let (e, ec) = ((y - mu) as f64, (y - c) as f64);
        let sd = (0.5 * lv.clamp(-9.0, 3.0)).exp() as f64;
        self.n += 1.0;
        self.se += e * e;
        self.se_const += ec * ec;
        self.abs_g += (y.exp() - mu.exp()).abs() as f64;
        self.abs_g_const += (y.exp() - c.exp()).abs() as f64;
        self.sigma += sd;
        let z = e / sd;
        self.z2 += z * z;
        self.in1 += (z.abs() < 1.0) as u8 as f64;
        self.in2 += (z.abs() < 2.0) as u8 as f64;
        self.nll += 0.5 * (2.0 * sd.ln() + z * z);
        self.nll_const += 0.5 * (2.0 * (cs as f64).ln() + ec * ec / (cs as f64).powi(2));
    }
    fn print(&self, name: &str) {
        let n = self.n.max(1.0);
        println!(
            "  {name:<18} n {:>8}  rmse ln g {:.3} (const {:.3})  mae g {:.3} (const {:.3})  mean sigma {:.3}  z-sd {:.2}  in 1s {:.0}%  in 2s {:.0}%  nll {:.2} (const {:.2})",
            self.n as u64,
            (self.se / n).sqrt(),
            (self.se_const / n).sqrt(),
            self.abs_g / n,
            self.abs_g_const / n,
            self.sigma / n,
            (self.z2 / n).sqrt(),
            100.0 * self.in1 / n,
            100.0 * self.in2 / n,
            self.nll / n,
            self.nll_const / n
        );
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get =
        |k: &str| -> Option<String> { a.iter().position(|x| x == k).map(|p| a[p + 1].clone()) };
    let d = Drives::load(&get("--data").unwrap()).unwrap();
    let prior: Vec<f32> =
        get("--prior").unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect();
    let specs: Vec<&String> =
        a.iter().filter(|s| s.contains('=') && !s.starts_with("--")).collect();
    // Constant guess: the best constant on this set.
    let (mut sum, mut sum2, mut n) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..d.robots {
        for t in 0..d.steps {
            let y = d.target(i, t)[0] as f64;
            sum += y;
            sum2 += y * y;
            n += 1.0;
        }
    }
    let (c, cs) = ((sum / n) as f32, ((sum2 / n - (sum / n).powi(2)).sqrt()) as f32);
    println!(
        "validation drives: {} robots x {} steps; constant guess ln g = {c:.3} (g = {:.3}), sd {cs:.3}",
        d.robots,
        d.steps,
        c.exp()
    );
    let tyre_const = {
        let (mut s, mut s2, mut k) = ([0.0f64; 2], [0.0f64; 2], 0.0);
        for i in 0..d.robots {
            let y = d.target(i, 0);
            for j in 0..2 {
                s[j] += y[1 + j] as f64;
                s2[j] += (y[1 + j] as f64).powi(2);
            }
            k += 1.0;
        }
        [
            prior[0],
            prior[2],
            (s2[0] / k - (s[0] / k).powi(2)).sqrt() as f32,
            (s2[1] / k - (s[1] / k).powi(2)).sqrt() as f32,
        ]
    };
    println!(
        "tyre factor ln (dry, wet): prior mean {:.3} {:.3}; sd of robots on this set {:.3} {:.3}",
        prior[0], prior[2], tyre_const[2], tyre_const[3]
    );

    for spec in specs {
        let (name, rest) = spec.split_once('=').unwrap();
        let (file, kappa) = match rest.rsplit_once(':') {
            Some((f, k)) => (f, k.parse::<f32>().unwrap()),
            None => (rest, 0.0),
        };
        let sensor = SensorNet::from_bytes(&std::fs::read(file).unwrap()).unwrap();
        let window = sensor.window();
        let dummy_actor = Policy {
            obs: OBS + SENSOR_FEATURES,
            activation: Activation::Tanh,
            mean: vec![0.0; OBS + SENSOR_FEATURES],
            std: vec![1.0; OBS + SENSOR_FEATURES],
            normalise: false,
            layers: vec![Layer {
                inputs: OBS + SENSOR_FEATURES,
                outputs: 2,
                weights: vec![0.0; 2 * (OBS + SENSOR_FEATURES)],
                bias: vec![0.0; 2],
            }],
        };
        let sp = SensedPolicy {
            sensor,
            fusion: Fusion { kappa, prior: [prior[0], prior[1], prior[2], prior[3]] },
            actor: dummy_actor,
            rec: None,
        };
        let t0 = std::time::Instant::now();
        // features per row: ln g mean, log variance of it, ln tyre dry mean/certainty, wet.
        let preds: Vec<Vec<[f32; 7]>> = (0..d.robots)
            .into_par_iter()
            .map(|i| {
                let mut st = sp.new_state();
                let mut sc = Scratch::default();
                let mut row = vec![0.0f32; OBS + window * gripmap_task::WINDOW_FEATURES];
                let mut out = Vec::with_capacity(d.steps);
                for t in 0..d.steps {
                    if d.lab(i, t, label::FRESH) > 0.5 {
                        sp.clear(&mut st);
                    }
                    d.window_input(i, t, window, &mut row);
                    let f = sp.features(&mut st, &row, &mut sc);
                    // grip: mean and log variance (certainty = -0.5 lv)
                    out.push([f[0], -2.0 * f[1], f[2], f[3], f[4], f[5], f[6]]);
                }
                out
            })
            .collect();
        println!("\n=== {name} (kappa {kappa}, window {window}) [{:.0?}]", t0.elapsed());
        // overall and by situation
        let mut all = Acc::default();
        let mut by: Vec<(Acc, Acc)> = vec![(Acc::default(), Acc::default()); SITS.len()];
        let mut slick = Acc::default();
        let mut dry = Acc::default();
        let mut bins: Vec<(f64, f64, f64)> = vec![]; // (sigma, err2) for the reliability table
        for i in 0..d.robots {
            for t in 0..d.steps {
                let y = d.target(i, t)[0];
                let p = preds[i][t];
                all.add(y, p[0], p[1], c, cs);
                let k = SITS.iter().position(|s| s.0 == situation(&d, i, t)).unwrap();
                let is_slick = d.lab(i, t, label::GRIP) < SLICK;
                let tgt = if is_slick { &mut by[k].1 } else { &mut by[k].0 };
                tgt.add(y, p[0], p[1], c, cs);
                if is_slick {
                    slick.add(y, p[0], p[1], c, cs)
                } else {
                    dry.add(y, p[0], p[1], c, cs)
                }
                if (i + t) % 5 == 0 {
                    bins.push((
                        (0.5 * p[1].clamp(-9.0, 3.0)).exp() as f64,
                        ((y - p[0]) as f64).powi(2),
                        0.0,
                    ));
                }
            }
        }
        println!("floor grip (soft rubber), all rows:");
        all.print("all");
        slick.print("slick floor (<0.3)");
        dry.print("not slick");
        println!("by situation, not slick floor | slick floor:");
        for (k, (nm_, _)) in SITS.iter().map(|s| (s.1, 0)).enumerate() {
            by[k].0.print(nm_);
            by[k].1.print(&format!("{nm_} (slick)"));
        }
        bins.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!("reliability: predicted sigma deciles -> mean sigma, rms error");
        for q in 0..10 {
            let s = &bins[q * bins.len() / 10..(q + 1) * bins.len() / 10];
            let ms = s.iter().map(|x| x.0).sum::<f64>() / s.len() as f64;
            let re = (s.iter().map(|x| x.1).sum::<f64>() / s.len() as f64).sqrt();
            println!("    decile {q}: sigma {ms:.3}  rms error {re:.3}");
        }
        // probability of slick floor: calibration overall and by situation
        let sig = |z: f32| 1.0 / (1.0 + (-z).exp());
        println!("probability of slick floor (output 7): reliability, and by situation");
        let edges = [0.0f32, 0.01, 0.05, 0.2, 0.5, 0.8, 1.0001];
        let mut rel = vec![(0.0f64, 0.0f64, 0.0f64); edges.len() - 1];
        let mut sit = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64); SITS.len()];
        for i in 0..d.robots {
            for t in 0..d.steps {
                let pr = sig(preds[i][t][6]);
                let y = d.slick(i, t) as f64;
                let b = edges.windows(2).position(|e| pr >= e[0] && pr < e[1]).unwrap();
                rel[b].0 += 1.0;
                rel[b].1 += pr as f64;
                rel[b].2 += y;
                let k = SITS.iter().position(|s| s.0 == situation(&d, i, t)).unwrap();
                let e = &mut sit[k];
                e.0 += 1.0;
                e.1 += y;
                e.2 += pr as f64;
                // slick rows detected (p > 0.5) and false alarms among the others
                if y > 0.5 {
                    e.3 += 1.0;
                    e.4 += (pr > 0.5) as u8 as f64;
                } else {
                    e.5 += (pr > 0.5) as u8 as f64;
                }
            }
        }
        for (b, r) in rel.iter().enumerate() {
            println!(
                "    p in [{:.2}, {:.2}): rows {:>8}, mean predicted {:.3}, actually slick {:.3}",
                edges[b],
                edges[b + 1].min(1.0),
                r.0 as u64,
                r.1 / r.0.max(1.0),
                r.2 / r.0.max(1.0)
            );
        }
        for (k, e) in sit.iter().enumerate() {
            println!(
                "    {:<16} slick share {:.3}, mean p {:.3}; slick rows with p > 0.5: {:.0}%; other rows with p > 0.5: {:.2}%",
                SITS[k].1,
                e.1 / e.0.max(1.0),
                e.2 / e.0.max(1.0),
                100.0 * e.4 / e.3.max(1.0),
                100.0 * e.5 / (e.0 - e.3).max(1.0)
            );
        }
        // time to notice a slick stretch
        let mut delays: Vec<(f32, f32, bool)> = vec![]; // seconds, metres, noticed
        let (mut fa, mut fa_n) = (0usize, 0usize);
        for i in 0..d.robots {
            let mut t = 5;
            while t < d.steps {
                let g = |t: usize| d.lab(i, t, label::GRIP);
                let life = d.life_start(i, t);
                if g(t) < SLICK
                    && g(t - 1) >= SLICK
                    && t >= life + 5
                    && (t - 5..t).all(|q| g(q) >= 0.4)
                {
                    // entry at t; the stretch lasts while g < 0.3 (and a little after)
                    let mut e = t;
                    while e < d.steps && g(e) < SLICK && d.life_start(i, e) == life {
                        e += 1;
                    }
                    let (mut hit, mut dist) = (None, 0.0f32);
                    for q in t..(e + 3).min(d.steps) {
                        if preds[i][q][0].exp() < 0.35 {
                            hit = Some(q);
                            break;
                        }
                        dist += d.lab(i, q, label::VX).max(0.0) * 0.1;
                    }
                    if e - t >= 3 {
                        delays.push(match hit {
                            Some(q) => ((q - t) as f32 * 0.1, dist, true),
                            None => ((e - t) as f32 * 0.1, dist, false),
                        });
                    }
                    t = e;
                } else {
                    t += 1;
                }
            }
            for t in 0..d.steps {
                if d.lab(i, t, label::GRIP) > 0.5 {
                    fa_n += 1;
                    fa += (preds[i][t][0].exp() < 0.35) as usize;
                }
            }
        }
        let noticed: Vec<&(f32, f32, bool)> = delays.iter().filter(|x| x.2).collect();
        let mut ds: Vec<f32> = noticed.iter().map(|x| x.0).collect();
        ds.sort_by(|a, b| a.total_cmp(b));
        let mut dm: Vec<f32> = noticed.iter().map(|x| x.1).collect();
        dm.sort_by(|a, b| a.total_cmp(b));
        let q =
            |v: &[f32], p: f32| v.get(((v.len() as f32) * p) as usize).copied().unwrap_or(f32::NAN);
        println!(
            "slick stretches entered: {}; noticed (estimate < 0.35) before leaving: {:.0}%; delay s (25/50/75%): {:.1} {:.1} {:.1}; distance m: {:.2} {:.2} {:.2}; within 1 s: {:.0}%; false alarms on rows with grip > 0.5: {:.2}%",
            delays.len(),
            100.0 * noticed.len() as f32 / delays.len().max(1) as f32,
            q(&ds, 0.25),
            q(&ds, 0.5),
            q(&ds, 0.75),
            q(&dm, 0.25),
            q(&dm, 0.5),
            q(&dm, 0.75),
            100.0 * delays.iter().filter(|x| x.2 && x.0 <= 1.0).count() as f32
                / delays.len().max(1) as f32,
            100.0 * fa as f32 / fa_n.max(1) as f32
        );
        // tyre factor against trips: at the first row of the n-th trip of a life (n = 0: five
        // steps after the robot was made)
        println!(
            "own tyre factor (ln) vs completed trips of a life: rmse dry | wet (prior guess) | mean sigma dry | wet | in 1 sigma %"
        );
        for &want in &[0usize, 1, 2, 3, 5, 8, 12, 16, 20] {
            let (mut n, mut e, mut ep, mut sg, mut inside) =
                (0.0, [0.0f64; 2], [0.0f64; 2], [0.0f64; 2], 0.0f64);
            for i in 0..d.robots {
                let mut trips = 0usize;
                for t in 0..d.steps {
                    if d.lab(i, t, label::FRESH) > 0.5 {
                        trips = 0;
                    } else if d.lab(i, t, label::TRIP_START) > 0.5 {
                        trips += 1;
                    }
                    let at = if want == 0 {
                        t == d.life_start(i, t) + 5
                    } else {
                        trips == want && d.lab(i, t, label::TRIP_START) > 0.5
                    };
                    if at {
                        let y = d.target(i, t);
                        let p = preds[i][t];
                        n += 1.0;
                        for j in 0..2 {
                            let err = y[1 + j] - p[2 + j];
                            let sigma = (-p[4 + j]).exp();
                            e[j] += (err as f64).powi(2);
                            ep[j] += ((y[1 + j] - prior[2 * j]) as f64).powi(2);
                            sg[j] += sigma as f64;
                            inside += (err.abs() < sigma) as u8 as f64;
                        }
                    }
                }
            }
            if n > 0.0 {
                println!(
                    "    {want:>2} trips (n {:>4}): {:.3} | {:.3}  ({:.3} | {:.3})  sigma {:.3} | {:.3}  in 1 sigma {:.0}%",
                    n as u64,
                    (e[0] / n).sqrt(),
                    (e[1] / n).sqrt(),
                    (ep[0] / n).sqrt(),
                    (ep[1] / n).sqrt(),
                    sg[0] / n,
                    sg[1] / n,
                    100.0 * inside / (2.0 * n)
                );
            }
        }
    }
}
