//! The price of an incident: does the reward rank drivers correctly, and which knob setting
//! of the rules maximises the mean return at each caution? The incident price is chosen so
//! that the best policies span roughly 0.2% to 5% incidents over the caution knob, with 1%
//! well inside.
//!
//!     cargo run --release -p gripmap-task --example reward -- [trips per point]
use gripmap_task::rules::{A_PARAMS, F0_PARAMS};
use gripmap_task::score::*;
use gripmap_task::*;

/// One point of a knob curve: speed, incident share, and the return per trip without the
/// price of incidents, and the number of incident trips per trip.
#[derive(Clone, Copy)]
struct P {
    knob: f32,
    speed: f32,
    inc: f32,
    base: f32,
    time: f32,
}

fn price(c: f32, p0: f32, p1: f32) -> f32 {
    p0 * (p1 / p0).powf(c)
}

fn main() {
    let trips: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(8000);
    let mut cfg = TaskConfig::validation(48, 10);
    cfg.first_world = 2000;
    cfg.threads = 16;
    let mut curves: Vec<(String, Vec<P>)> = Vec::new();
    for seeing in [false, true] {
        let fam = RuleFamily { params: if seeing { F0_PARAMS } else { A_PARAMS }, seeing };
        let knob0 = fam.params.a_corner;
        let mut pts = Vec::new();
        for k in 0..16 {
            let knob = knob0 * 1.25f32.powi(k - 9);
            let mut c = cfg.clone();
            c.grip_known = seeing;
            let tr = run(&c, fam.driver(knob).as_mut(), Some(0.5), trips);
            let n = tr.len() as f32;
            let inc = tr.iter().filter(|t| t.incident != Incident::None).count() as f32 / n;
            // Return without the price of incidents: put back what was taken off.
            let base = tr
                .iter()
                .map(|t| t.ret + if t.incident != Incident::None { penalty(0.5) } else { 0.0 })
                .sum::<f32>()
                / n;
            let s = summarize(&tr);
            pts.push(P {
                knob,
                speed: s.speed,
                inc,
                base,
                time: tr.iter().map(|t| t.time).sum::<f32>() / n,
            });
        }
        println!(
            "{}: knob, speed, incidents, return without incident price, mean time",
            fam.name()
        );
        for p in &pts {
            println!(
                "  {:7.3} {:.3} {:6.2}% {:7.3} {:5.2}",
                p.knob,
                p.speed,
                100.0 * p.inc,
                p.base,
                p.time
            );
        }
        curves.push((fam.name(), pts));
    }
    // The optimum knob for a given price: smooth the noisy returns with a 3-point mean.
    let best = |pts: &[P], price: f32| -> P {
        let r = |i: usize| pts[i].base - price * pts[i].inc;
        let sm = |i: usize| (r(i.saturating_sub(1)) + r(i) + r((i + 1).min(pts.len() - 1))) / 3.0;
        *(0..pts.len()).max_by(|&a, &b| sm(a).total_cmp(&sm(b))).map(|i| &pts[i]).unwrap()
    };
    // Choose the two ends of the price: 5% at caution 0, 0.2% at caution 1, 1% in the middle.
    let targets = [(0.0f32, 0.05f32), (0.5, 0.01), (1.0, 0.002)];
    let mut chosen = (0.0, 0.0, f32::MAX);
    for i in 0..40 {
        for j in 0..40 {
            let p0 = 0.3 * 1.15f32.powi(i);
            let p1 = 10.0 * 1.15f32.powi(j);
            if p1 < 4.0 * p0 {
                continue;
            }
            let mut loss = 0.0;
            for (_, pts) in &curves {
                for (c, want) in targets {
                    let inc = best(pts, price(c, p0, p1)).inc.max(0.0005);
                    loss += (inc / want).ln().powi(2);
                }
            }
            if loss < chosen.2 {
                chosen = (p0, p1, loss);
            }
        }
    }
    println!(
        "\nbest price range: {:.2} (c = 0) to {:.1} (c = 1), geometric; now in env.rs: {:?}",
        chosen.0, chosen.1, PENALTY
    );
    println!(
        "\nTable at the price in env.rs ({:?}): for each caution the knob that maximises the mean return",
        PENALTY
    );
    for (name, pts) in &curves {
        println!("{name}: caution  price   best knob  speed  incidents  mean return");
        for c in [0.0f32, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0] {
            let pr = penalty(c);
            let b = best(pts, pr);
            println!(
                "    {c:.2}  {pr:7.1}  {:8.3}  {:.3}  {:6.2}%  {:7.2}",
                b.knob,
                b.speed,
                100.0 * b.inc,
                b.base - pr * b.inc
            );
        }
    }
    println!("\nTable at the suggested price ({:.2} to {:.1}):", chosen.0, chosen.1);
    for (name, pts) in &curves {
        println!("{name}: caution  price   best knob  speed  incidents  mean return");
        for c in [0.0f32, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0] {
            let pr = price(c, chosen.0, chosen.1);
            let b = best(pts, pr);
            println!(
                "    {c:.2}  {pr:7.1}  {:8.3}  {:.3}  {:6.2}%  {:7.2}",
                b.knob,
                b.speed,
                100.0 * b.inc,
                b.base - pr * b.inc
            );
        }
    }
    // Ranking: F0 above A above a bad setting, at the suggested price.
    let (a, f) = (&curves[0].1, &curves[1].1);
    for c in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
        let pr = price(c, chosen.0, chosen.1);
        let (ba, bf) = (best(a, pr), best(f, pr));
        let ret = |p: &P| p.base - pr * p.inc;
        let slow = a[0];
        let fast = a[a.len() - 1];
        println!(
            "caution {c:.2}: F0 {:.2} > A {:.2} > A slowest ({:.2}) and A fastest ({:.2}): {}",
            ret(&bf),
            ret(&ba),
            ret(&slow),
            ret(&fast),
            if ret(&bf) > ret(&ba) && ret(&ba) > ret(&slow) && ret(&ba) > ret(&fast) {
                "ranked correctly"
            } else {
                "NOT ranked correctly"
            }
        );
    }
}
