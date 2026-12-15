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
        "task" if cfg.driver == "dsens" => sensed_run(&cfg),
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

/// Driver D-sensor: C with the frozen grip sensor in front.
fn sensed_run(cfg: &Config) -> Result<fleet_train::ppo::Trainer, String> {
    use fleet_task::model::{Fusion, Model, SENSOR_FEATURES, SensedPolicy, SensorNet};
    use fleet_task::{Extra, OBS};
    use fleet_train::sensed_env::SensedVec;
    let sensor = SensorNet::from_bytes(&std::fs::read(&cfg.sensor).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let prior: Vec<f32> = std::fs::read_to_string(format!("{}.prior", cfg.sensor))
        .map_err(|e| e.to_string())?
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let fusion = Fusion { kappa: cfg.kappa, prior: [prior[0], prior[1], prior[2], prior[3]] };
    let threads = if cfg.threads > 0 {
        cfg.threads
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    };
    let inner = TaskVec::for_driver_with(
        "dsens",
        cfg.envs,
        cfg.seed,
        threads,
        Extra { window: sensor.window(), ..Extra::default() },
    )?;
    // The actor is filled in at export; this one only has the right size.
    let actor = fleet_task::policy::Policy {
        obs: OBS + SENSOR_FEATURES,
        activation: fleet_task::policy::Activation::Tanh,
        mean: vec![0.0; OBS + SENSOR_FEATURES],
        std: vec![1.0; OBS + SENSOR_FEATURES],
        normalise: false,
        layers: vec![],
    };
    let _ = Model::Sensed;
    let mut env = SensedVec::new(inner, SensedPolicy { sensor, fusion, actor, rec: None });
    run(cfg, &mut env)
}
