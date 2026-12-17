//! All settings in one struct. Set from the command line (`--name value`) and/or a
//! text file of `name = value` lines (TOML subset: comments with `#`, strings with or
//! without quotes, no tables). Command-line options win over the file.

use std::fmt::Write as _;

macro_rules! config {
    ($( $(#[$m:meta])* $name:ident : $ty:ty = $def:expr ),* $(,)?) => {
        #[derive(Clone, Debug, PartialEq)]
        pub struct Config { $( $(#[$m])* pub $name: $ty, )* }
        impl Default for Config { fn default() -> Self { Config { $( $name: $def, )* } } }
        impl Config {
            /// Set one option by name from text.
            pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
                let key = key.trim().trim_start_matches("--").replace('-', "_");
                let value = value.trim().trim_matches('"');
                match key.as_str() {
                    $( stringify!($name) => {
                        self.$name = value.parse::<$ty>().map_err(|e| format!("{key} = {value}: {e}"))?;
                        Ok(())
                    } )*
                    _ => Err(format!("unknown option '{key}'")),
                }
            }
            /// All options as `name = value` lines.
            pub fn to_text(&self) -> String {
                let mut s = String::new();
                $( let _ = writeln!(s, "{} = {:?}", stringify!($name), self.$name); )*
                s
            }
            pub fn names() -> &'static [&'static str] { &[ $( stringify!($name) ),* ] }
        }
    };
}

config! {
    /// Seed for networks, action noise, shuffling and the environment.
    seed: u64 = 1,
    /// Worker threads (0 = all). Results do not depend on it.
    threads: usize = 0,
    /// Total samples (robot steps) to train for.
    steps: u64 = 20_000_000,
    /// Steps per robot per iteration.
    horizon: usize = 32,
    /// Passes over each batch.
    epochs: usize = 4,
    /// Minibatches per epoch.
    minibatches: usize = 16,
    /// Hidden units of both layers.
    hidden: usize = 128,
    /// Size of the GRU in front of the actor (0 = none: driver C; > 0: driver D-recurrent).
    recurrent: usize = 0,
    gamma: f32 = 0.99,
    lambda: f32 = 0.95,
    /// Actor learning rate (start value; adapts when `adaptive_lr`, which tested worse).
    lr: f32 = 3e-4,
    /// Critic learning rate.
    lr_critic: f32 = 1e-3,
    /// Adapt the actor learning rate to keep the KL near `target_kl`.
    adaptive_lr: bool = false,
    min_lr: f32 = 1e-5,
    max_lr: f32 = 2e-3,
    /// Target KL per update; the update stops early above 1.5 times this (0 = never stop).
    target_kl: f32 = 0.02,
    clip: f32 = 0.2,
    /// Clip the value change to +-this (0 = off).
    value_clip: f32 = 0.0,
    ent_coef: f32 = 0.0,
    max_grad_norm: f32 = 0.5,
    init_log_std: f32 = -0.5,
    min_log_std: f32 = -5.0,
    max_log_std: f32 = 0.5,
    normalise_advantage: bool = true,
    normalise_obs: bool = true,
    scale_rewards: bool = true,
    obs_clip: f32 = 10.0,
    /// Clip scaled rewards to +-this (0 = off: incident prices span 100x, clipping would blur them).
    reward_clip: f32 = 0.0,
    /// Steps per robot with the initial policy only to measure observation statistics.
    warmup_steps: usize = 32,
    /// Environment for the `train` binary: bandit, cartpole, pendulum, pointmass, dummy, task.
    env: String = "task".to_string(),
    /// Number of robots (task: ten per world).
    envs: usize = 2560,
    /// Driver for the task environment (b, c, f, h, r, hr, dwin, dsens ...).
    driver: String = "c".to_string(),
    /// Driver D-sensor: the grip sensor file (with `SENSOR.prior` beside it) and the weight
    /// of the fusion of the tyre estimate over time (0 = none, for a GRU sensor).
    sensor: String = "".to_string(),
    kappa: f32 = 0.0,
    /// Drivers E and E* (`--driver emap`): the hindsight sensor file, the map parameters
    /// (`tau=300,sigma=0.25,...`, see `shared_map::MapParams`), `reports` or `oracle`, and the
    /// sharing groups (`random` or a size).
    hind: String = "".to_string(),
    map: String = "".to_string(),
    map_mode: String = "reports".to_string(),
    groups: String = "random".to_string(),
    /// Driver G (phase 6a): time constant of the fading of the mop announcements, s (0 = driver E),
    /// and the announced share (`random`: 0, 0.5 or 1 per hall, or a number).
    announce_tau: f32 = 0.0,
    announce_share: String = "random".to_string(),
    /// CSV log file ("" = none).
    log: String = "".to_string(),
    /// Checkpoint file ("" = none) and how often (iterations).
    checkpoint: String = "".to_string(),
    checkpoint_every: u64 = 50,
    /// Resume from this checkpoint.
    resume: String = "".to_string(),
    /// Write the exported policy here at the end ("" = none).
    export: String = "".to_string(),
    /// Print every n iterations.
    print_every: u64 = 10,
}

impl Config {
    /// Parse `--name value` pairs; `--config FILE` loads a file first.
    pub fn from_args(args: &[String]) -> Result<Config, String> {
        let mut cfg = Config::default();
        let mut i = 0;
        let mut pairs = vec![];
        while i < args.len() {
            let a = &args[i];
            if !a.starts_with("--") {
                return Err(format!("unexpected argument '{a}'"));
            }
            if let Some((k, v)) = a.split_once('=') {
                pairs.push((k.to_string(), v.to_string()));
                i += 1;
            } else {
                let v = args.get(i + 1).ok_or(format!("missing value for {a}"))?;
                pairs.push((a.clone(), v.clone()));
                i += 2;
            }
        }
        if let Some((_, f)) = pairs.iter().find(|(k, _)| k == "--config") {
            cfg.load_file(f)?;
        }
        for (k, v) in pairs.iter().filter(|(k, _)| k != "--config") {
            cfg.set(k, v)?;
        }
        Ok(cfg)
    }

    pub fn load_file(&mut self, path: &str) -> Result<(), String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap().trim();
            if line.is_empty() {
                continue;
            }
            let (k, v) =
                line.split_once('=').ok_or(format!("{path}:{}: expected name = value", n + 1))?;
            self.set(k, v).map_err(|e| format!("{path}:{}: {e}", n + 1))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_args_and_roundtrips() {
        let args: Vec<String> =
            ["--seed", "7", "--lr=0.001", "--env", "bandit", "--adaptive-lr", "false"]
                .iter()
                .map(|s| s.to_string())
                .collect();
        let c = Config::from_args(&args).unwrap();
        assert_eq!((c.seed, c.lr, c.env.as_str(), c.adaptive_lr), (7, 0.001, "bandit", false));
        let mut d = Config::default();
        for line in c.to_text().lines() {
            let (k, v) = line.split_once('=').unwrap();
            d.set(k, v).unwrap();
        }
        assert_eq!(c, d);
        assert!(Config::from_args(&["--nope".into(), "1".into()]).is_err());
    }
}
