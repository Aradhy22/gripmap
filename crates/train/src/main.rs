//! `cargo run --release -p fleet-train -- --driver c --seed 1 --steps 20000000` or `--env pointmass --envs 512`
//! Options: see `Config` (`--help` lists them). `--config FILE` reads `name = value` lines.

use fleet_train::config::Config;
use fleet_train::envs::{bandit::Bandit, classic::*, dummy::Dummy, pointmass::PointMass};
use fleet_train::runner::run;
use fleet_train::task_env::TaskVec;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("options (name = default):\n{}", Config::default().to_text());
        println!(
            "environments: task (default; --driver b|c|f, --envs = robots), bandit, cartpole, pendulum, pointmass, pointmass_visible, dummy"
        );
        return;
    }
    let cfg = match Config::from_args(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    if cfg.threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(cfg.threads).build_global().unwrap();
    }
    let (n, seed) = (cfg.envs, cfg.seed);
    let result = match cfg.env.as_str() {
        "task" => match TaskVec::for_driver(
            &cfg.driver,
            n,
            seed,
            if cfg.threads > 0 {
                cfg.threads
            } else {
                std::thread::available_parallelism().map_or(1, |n| n.get())
            },
        ) {
            Ok(mut env) => run(&cfg, &mut env),
            Err(e) => Err(e),
        },
        "bandit" => run(&cfg, &mut Bandit::make(n, seed)),
        "cartpole" => run(&cfg, &mut CartPole::make(n, seed)),
        "pendulum" => run(&cfg, &mut Pendulum::make(n, seed)),
        "pointmass" => run(&cfg, &mut PointMass::<false>::make(n, seed)),
        "pointmass_visible" => run(&cfg, &mut PointMass::<true>::make(n, seed)),
        "dummy" => run(&cfg, &mut Dummy::make(n, seed)),
        other => Err(format!("unknown env '{other}'")),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
