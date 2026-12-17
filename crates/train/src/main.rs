//! `cargo run --release -p gripmap-train -- --driver c --seed 1 --steps 20000000` or `--env pointmass --envs 512`
//! Options: see `Config` (`--help` lists them). `--config FILE` reads `name = value` lines.

use gripmap_train::config::Config;
use gripmap_train::envs::{bandit::Bandit, classic::*, dummy::Dummy, pointmass::PointMass};
use gripmap_train::runner::run;
use gripmap_train::task_env::TaskVec;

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
        "task" if cfg.driver == "dsens" => sensed_run(&cfg).map(|(t, _)| t),
        "task" if cfg.driver == "emap" => mapped_run(&cfg),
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
fn sensed_run(cfg: &Config) -> Result<(gripmap_train::ppo::Trainer, ()), String> {
    let inner = sensed_env(cfg)?;
    let mut env = inner;
    run(cfg, &mut env).map(|t| (t, ()))
}

fn sensed_env(cfg: &Config) -> Result<gripmap_train::sensed_env::SensedVec, String> {
    use gripmap_task::model::{Fusion, Model, SENSOR_FEATURES, SensedPolicy, SensorNet};
    use gripmap_task::{Extra, OBS};
    use gripmap_train::sensed_env::SensedVec;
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
    let actor = gripmap_task::policy::Policy {
        obs: OBS + SENSOR_FEATURES,
        activation: gripmap_task::policy::Activation::Tanh,
        mean: vec![0.0; OBS + SENSOR_FEATURES],
        std: vec![1.0; OBS + SENSOR_FEATURES],
        normalise: false,
        layers: vec![],
    };
    let _ = Model::Sensed;
    Ok(SensedVec::new(inner, SensedPolicy { sensor, fusion, actor, rec: None }))
}

/// Drivers E and E*: the sensor of D and the shared map in front of the actor.
fn mapped_run(cfg: &Config) -> Result<gripmap_train::ppo::Trainer, String> {
    use gripmap_task::shared_map::{Groups, MapConfig, MapParams, Mode};
    let mut sensed = sensed_env(cfg)?;
    sensed.sensed.actor.obs = gripmap_train::mapped_env::W;
    let (hind, base) = gripmap_task::shared_map::Hindsight::load(&cfg.hind)?;
    let mut params = MapParams { base, ..MapParams::default() };
    if !cfg.map.is_empty() {
        params = MapParams::parse(&cfg.map)?;
        if !cfg.map.contains("base=") {
            params.base = base;
        }
    }
    let groups = match cfg.groups.as_str() {
        "random" => Groups::Random,
        n => Groups::Size(n.parse().map_err(|_| format!("groups {n}"))?),
    };
    let mode = match cfg.map_mode.as_str() {
        "reports" => Mode::Reports,
        "oracle" => Mode::Oracle,
        m => return Err(format!("map_mode {m}")),
    };
    let threads = if cfg.threads > 0 {
        cfg.threads
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    };
    let mapcfg = MapConfig { params, groups, mode, ..MapConfig::default() };
    let announce = if cfg.announce_tau > 0.0 {
        use gripmap_task::announce::{AnnounceConfig, Share};
        let share = match cfg.announce_share.as_str() {
            "random" => Share::Random,
            x => Share::Fixed(x.parse().map_err(|_| format!("announce_share {x}"))?),
        };
        Some(AnnounceConfig { share, tau: cfg.announce_tau, ..AnnounceConfig::default() })
    } else {
        None
    };
    let mut env = gripmap_train::mapped_env::MappedVec::with_announce(
        sensed, mapcfg, hind, threads, announce,
    );
    run(cfg, &mut env)
}
