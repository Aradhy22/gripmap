//! Train the point mass with given options and compare the deterministic policy with the
//! best strategy: `tune --visible true --steps 10000000 --lr_critic 0.0005 ...`
use gripmap_train::config::Config;
use gripmap_train::envs::pointmass::*;
use gripmap_train::runner::run;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let visible = args.iter().position(|a| a == "--visible").map(|i| {
        let v = args[i + 1] == "true";
        args.drain(i..i + 2);
        v
    });
    let mut cfg = Config::from_args(&args).unwrap();
    cfg.print_every = 0;
    let visible = visible.unwrap_or(false);
    let t0 = std::time::Instant::now();
    let policy = if visible {
        run(&cfg, &mut PointMass::<true>::make(cfg.envs, cfg.seed)).unwrap().policy()
    } else {
        run(&cfg, &mut PointMass::<false>::make(cfg.envs, cfg.seed)).unwrap().policy()
    };
    println!("trained in {:.0}s; visible={visible}", t0.elapsed().as_secs_f64());
    for &c in &[0.0f32, 0.5, 1.0] {
        let trips = eval_trips(2000, c, 99);
        let sc = if visible {
            score_policy::<true>(&policy, &trips)
        } else {
            score_policy::<false>(&policy, &trips)
        };
        let (rf, st) = reference_return(&trips, visible);
        println!(
            "c={c}: policy return {:.3} inc {:.3} steps {:.1} onset {:.2} | best strategy {:.3} ({:?})",
            sc.mean_return, sc.incident_share, sc.mean_steps, sc.braking_onset, rf, st
        );
    }
}
