//! Task statistics and the first check: speed against incidents for A and F0 (tuned
//! parameters), with the share of trips that cross a slippery place and the incident classes.
//!
//!     cargo run --release -p gripmap-task --example stats
use gripmap_task::rules::{A_PARAMS, F0_PARAMS};
use gripmap_task::score::*;
use gripmap_task::*;

fn main() {
    let mut cfg = TaskConfig::validation(48, 10);
    cfg.threads = 16;
    let t = std::time::Instant::now();
    for seeing in [false, true] {
        let fam = RuleFamily { params: if seeing { F0_PARAMS } else { A_PARAMS }, seeing };
        for knob in [0.3, 0.6, 1.0, 1.5, 2.5, 4.0, 7.0, 12.0] {
            let mut c = cfg.clone();
            c.grip_known = seeing;
            let mut d = fam.driver(knob);
            let trips = run(&c, d.as_mut(), None, 4000);
            let s = summarize(&trips);
            println!(
                "{} knob {knob:5.2}: trips {} speed {:.3} inc {:.4} slick {:.2} inc|slick {:.4} inc|dry {:.4} kinds {:?} classes S/C/G/T/Ti/St/O {:.4?}",
                fam.name(),
                s.trips,
                s.speed,
                s.incidents,
                s.slick,
                s.incidents_slick,
                s.incidents_dry,
                s.kinds,
                class_shares(&trips)
            );
        }
    }
    eprintln!("{:?}", t.elapsed());
}
