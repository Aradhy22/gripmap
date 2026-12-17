//! Try generator settings: `explore ACTIVE TURNS GOAL_SLICK SMOOTH_LO SMOOTH_HI [TRIPS]`
use gripmap_task::rules::*;
use gripmap_task::score::*;
use gripmap_task::*;
fn main() {
    let a: Vec<f32> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let mut cfg = TaskConfig::validation(24, 10);
    cfg.threads = 16;
    cfg.mop_active = a[0];
    cfg.mop_turns = a[1];
    cfg.goal_slick = a[2];
    cfg.smoothing = (a[3] as usize, a[4] as usize);
    cfg.sharp_corners = std::env::var("SHARP").map_or(true, |v| v != "0");
    if a.len() > 7 {
        cfg.mop_length = (a[6], a[7]);
    }
    let trips = a.get(5).map_or(1200, |x| *x as usize);
    for seeing in [false, true] {
        let mut params = Params::default();
        if let Ok(v) = std::env::var("P") {
            let x: Vec<f32> = v.split(',').filter_map(|s| s.parse().ok()).collect();
            // brake_ratio, goal_ratio, stop_margin, creep, react_time, react_dist
            (
                params.brake_ratio,
                params.goal_ratio,
                params.stop_margin,
                params.creep,
                params.react_time,
                params.react_dist,
            ) = (x[0], x[1], x[2], x[3], x[4], x[5]);
        }
        let fam = RuleFamily { params, seeing };
        for knob in [0.8, 1.5, 2.2, 3.0, 4.5, 6.0, 9.0] {
            let mut c = cfg.clone();
            c.grip_known = seeing;
            let mut d = fam.driver(knob);
            let tr = run(&c, d.as_mut(), None, trips);
            let s = summarize(&tr);
            let cs = class_shares(&tr);
            println!(
                "{} knob {knob:.1}: speed {:.3} inc {:.3} slick {:.2} inc|slick {:.3} inc|dry {:.3} classes S/C/G/T/Ti/O {:.3?}",
                fam.name(),
                s.speed,
                s.incidents,
                s.slick,
                s.incidents_slick,
                s.incidents_dry,
                cs
            );
        }
    }
}
