//! Where do the incidents on dry trips come from? Lists them for A at its setting.
//!     cargo run --release -p gripmap-task --example dry_incidents -- [driver A|F0] [knob] [trips]
use gripmap_task::rules::{A_PARAMS, F0_PARAMS};
use gripmap_task::score::*;
use gripmap_task::*;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let seeing = a.first().is_some_and(|s| s == "F0");
    let params = if seeing { F0_PARAMS } else { A_PARAMS };
    let knob: f32 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(params.a_corner);
    let n: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(20_000);
    let mut cfg = TaskConfig::validation(96, 10);
    cfg.first_world = 5000;
    cfg.threads = 16;
    cfg.grip_known = seeing;
    let fam = RuleFamily { params, seeing };
    let trips = run(&cfg, fam.driver(knob).as_mut(), None, n);
    let s = summarize(&trips);
    println!(
        "{} at knob {knob}: {} trips, {:.3} m/s, {:.2}% incidents (slippery trips {:.1}%: {:.2}%, others {:.2}%)",
        fam.name(),
        s.trips,
        s.speed,
        100.0 * s.incidents,
        100.0 * s.slick,
        100.0 * s.incidents_slick,
        100.0 * s.incidents_dry
    );
    println!(
        "incident classes (start/corner/goal/touch/time/stop/other): {:.4?}",
        class_shares(&trips)
    );
    let dry: Vec<_> =
        trips.iter().filter(|t| !t.crossed_slick && t.incident != Incident::None).collect();
    println!("{} incidents on trips that crossed no slippery mopped place:", dry.len());
    for t in dry.iter().take(60) {
        println!(
            "  {:?} world {} robot {} length {:.1} progress {:.2} time {:.1} max_error {:.2} speed {:.2} curvature {:.1} stops {} wet {} caution-free ret {:.1} class {:?}",
            t.incident,
            t.world,
            t.robot,
            t.length,
            t.progress,
            t.time,
            t.max_error,
            t.end_speed,
            t.end_curvature,
            t.stops,
            t.crossed_wet,
            t.ret,
            classify(t)
        );
    }
}
