//! Share of trips that cross a slick stretch against the density of mopping.
use gripmap_task::rules::*;
use gripmap_task::score::*;
use gripmap_task::*;
fn main() {
    for active in [0.0f32, 1.0, 2.0, 3.0, 4.5, 6.0, 9.0] {
        let mut cfg = TaskConfig::validation(24, 10);
        cfg.threads = 16;
        cfg.mop_active = active;
        let fam = RuleFamily { params: Params::default(), seeing: false };
        let mut d = fam.driver(0.6);
        let tr = run(&cfg, d.as_mut(), None, 1500);
        let s = summarize(&tr);
        println!(
            "active {active}: slick {:.2} wet {:.2} inc {:.3} speed {:.3} kinds {:?}",
            s.slick, s.wet, s.incidents, s.speed, s.kinds
        );
    }
}
