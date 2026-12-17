#![allow(clippy::needless_range_loop)]
//! Hindsight sensor against the live sensor on recorded validation drives, by driving situation:
//! log loss and Brier score of P(slippery), share of slippery moments found (P > 0.5) and false
//! alarms, and the share of slippery moments with evidence above 2 (odds 7 times the base rate).
//!
//!     eval_hindsight --data VAL.bin --hind HIND.bin --live SENSOR.bin
use gripmap_task::model::{Scratch, SensorNet};
use gripmap_task::shared_map::{HIND_IN, Hindsight};
use gripmap_task::{OBS, WINDOW_FEATURES, o};
use gripmap_train::sensor::*;

const SITS: [&str; 6] =
    ["steady straight", "turning", "accelerating", "braking", "protective stop", "at rest"];

fn situation(d: &Drives, i: usize, t: usize) -> usize {
    let (vx, wz) = (d.lab(i, t, label::VX), d.lab(i, t, label::WZ));
    let acc = if t > 0 { (vx - d.lab(i, t - 1, label::VX)) / 0.1 } else { 0.0 };
    if d.row(i, t)[o::STOP] > 0.5 {
        4
    } else if vx.abs() < 0.05 && wz.abs() < 0.1 {
        5
    } else if acc < -0.6 {
        3
    } else if acc > 0.4 {
        2
    } else if wz.abs() > 0.4 {
        1
    } else {
        0
    }
}

#[derive(Default, Clone, Copy)]
struct A {
    n: f64,
    slick: f64,
    ll: f64,
    brier: f64,
    hit: f64,
    fa: f64,
    ev: f64,
}
fn sig(z: f32) -> f64 {
    1.0 / (1.0 + (-z as f64).exp())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| a.iter().position(|x| x == k).map(|p| a[p + 1].clone()).unwrap();
    let d = Drives::load(&get("--data")).unwrap();
    let (hind, base) = Hindsight::load(&get("--hind")).unwrap();
    let live = SensorNet::from_bytes(&std::fs::read(get("--live")).unwrap()).unwrap();
    let base_logit = (base / (1.0 - base)).ln();
    let (sel, mut tmp) = (gripmap_task::shared_map::situation_inputs(), Vec::new());
    let ev_thr = 2.0;
    let mut acc = vec![[A::default(); 2]; SITS.len() + 1];
    let (mut x, mut sc, mut sc2) =
        (vec![0.0f32; HIND_IN], [Vec::new(), Vec::new()], Scratch::default());
    let mut row = vec![0.0f32; OBS + 20 * WINDOW_FEATURES];
    for i in 0..d.robots {
        for t in (0..d.steps).step_by(3) {
            if !hind_ok(&d, i, t) {
                continue;
            }
            hind_input(&d, i, t, &mut x);
            let zh = hind.logit(&x, &mut sc)
                - hind.situation_logit(&x, &sel, &mut tmp, &mut sc).unwrap_or(base_logit);
            d.window_input(i, t, 20, &mut row);
            let zraw = hind.logit(&x, &mut sc);
            let zl = live.raw(&mut [], &row, &mut sc2)[6];
            let y = d.slick(i, t) as f64;
            let s = situation(&d, i, t);
            for (k, z) in [zh, zl].into_iter().enumerate() {
                let p = sig(if k == 0 { zraw } else { z }).clamp(1e-6, 1.0 - 1e-6);
                for idx in [s, SITS.len()] {
                    let c = &mut acc[idx][k];
                    c.n += 1.0;
                    c.slick += y;
                    c.ll -= y * p.ln() + (1.0 - y) * (1.0 - p).ln();
                    c.brier += (p - y).powi(2);
                    if y > 0.5 {
                        c.hit += (p > 0.5) as u8 as f64;
                        c.ev += (if k == 0 { z > ev_thr } else { z - base_logit > ev_thr }) as u8
                            as f64;
                    } else {
                        c.fa += (p > 0.5) as u8 as f64;
                    }
                }
            }
        }
    }
    println!("base rate used by the map: {base:.4}; evidence threshold logit {ev_thr:.2}");
    println!(
        "{:<18} {:>8} {:>7} | hindsight: logloss brier found% evid>2% falsealarm% | live: logloss brier found% falsealarm%",
        "situation", "n", "slick%"
    );
    for (k, name) in SITS.iter().chain(&["all"]).enumerate() {
        let (h, l) = (acc[k][0], acc[k][1]);
        let ns = h.slick.max(1.0);
        let nd = (h.n - h.slick).max(1.0);
        println!(
            "{name:<18} {:>8} {:>6.2}% | {:.4} {:.4} {:>5.1} {:>5.1} {:>6.2} | {:.4} {:.4} {:>5.1} {:>6.2}",
            h.n as u64,
            100.0 * h.slick / h.n.max(1.0),
            h.ll / h.n.max(1.0),
            h.brier / h.n.max(1.0),
            100.0 * h.hit / ns,
            100.0 * h.ev / ns,
            100.0 * h.fa / nd,
            l.ll / l.n.max(1.0),
            l.brier / l.n.max(1.0),
            100.0 * l.hit / ns,
            100.0 * l.fa / nd
        );
    }
}
