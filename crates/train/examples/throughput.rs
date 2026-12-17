//! Cost of learning alone: a dummy environment of the real size (2560 robots, 80 observations,
//! 10 privileged values, 2 actions), a full PPO loop. `throughput [--option value ...]`
use gripmap_train::config::Config;
use gripmap_train::envs::dummy::Dummy;
use gripmap_train::ppo::Trainer;

/// CPU seconds used by this process so far (user + system, all threads).
fn cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let rest = stat.rsplit(')').next().unwrap_or("");
    let f: Vec<&str> = rest.split_whitespace().collect();
    let tick = 100.0;
    (f[11].parse::<f64>().unwrap_or(0.0) + f[12].parse::<f64>().unwrap_or(0.0)) / tick
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = Config::from_args(&args).unwrap();
    if !args.iter().any(|a| a == "--envs") {
        cfg.envs = 2560;
    }
    if cfg.threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(cfg.threads).build_global().unwrap();
    }
    let mut env = Dummy::make(cfg.envs, cfg.seed);
    let mut tr = Trainer::new(cfg.clone(), &env);
    for _ in 0..2 {
        tr.iterate(&mut env);
    }
    let iters = 8;
    let (mut roll, mut upd) = (0.0, 0.0);
    let t = std::time::Instant::now();
    let c0 = cpu_seconds();
    for _ in 0..iters {
        let r = tr.iterate(&mut env);
        roll += r.t_rollout;
        upd += r.t_update;
    }
    let total = t.elapsed().as_secs_f64();
    let cpu = cpu_seconds() - c0;
    let samples = (iters * cfg.envs * cfg.horizon) as f64;
    println!(
        "{} robots x {} steps, {} epochs x {} minibatches: {:.0} samples/s overall; per iteration rollout {:.3}s (policy+critic+dummy env), update {:.3}s",
        cfg.envs,
        cfg.horizon,
        cfg.epochs,
        cfg.minibatches,
        samples / total,
        roll / iters as f64,
        upd / iters as f64
    );
    println!(
        "cpu time: {:.2} core-seconds per iteration of {} samples = {:.1} microseconds of one core per sample",
        cpu / iters as f64,
        cfg.envs * cfg.horizon,
        cpu / samples * 1e6
    );
    println!(
        "update alone: {:.0} samples/s; rollout alone: {:.0} samples/s",
        samples / upd,
        samples / roll
    );
}
