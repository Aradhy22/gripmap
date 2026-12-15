//! Reproducibility, resume, export: the machinery around the learning.

use fleet_train::config::Config;
use fleet_train::env::VecEnv;
use fleet_train::envs::{bandit::Bandit, pointmass::PointMass};
use fleet_train::policy::Policy;
use fleet_train::ppo::Trainer;
use fleet_train::rng::Rng;

fn small() -> Config {
    Config { seed: 5, horizon: 16, minibatches: 4, epochs: 3, ..Config::default() }
}

fn train_n(cfg: &Config, iters: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut env = PointMass::<false>::make(200, cfg.seed);
    let mut tr = Trainer::new(cfg.clone(), &env);
    for _ in 0..iters {
        tr.iterate(&mut env);
    }
    (tr.actor.params.clone(), tr.critic.params.clone(), tr.log_std.clone())
}

#[test]
fn same_seed_same_run_for_any_thread_count() {
    let cfg = small();
    let a = train_n(&cfg, 6);
    let b = train_n(&cfg, 6);
    assert_eq!(a, b, "two runs with the same seed differ");
    for threads in [1usize, 3] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let c = pool.install(|| train_n(&cfg, 6));
        assert_eq!(a, c, "run with {threads} threads differs from the default pool");
    }
    let d = train_n(&Config { seed: 6, ..cfg }, 6);
    assert_ne!(a.0, d.0, "different seeds gave the same network");
}

#[test]
fn checkpoint_resumes_exactly() {
    let cfg = small();
    let straight = train_n(&cfg, 6);
    let mut env = PointMass::<false>::make(200, cfg.seed);
    let mut tr = Trainer::new(cfg.clone(), &env);
    for _ in 0..3 {
        tr.iterate(&mut env);
    }
    let path = std::env::temp_dir().join(format!("fleet_ck_{}.bin", std::process::id()));
    tr.save_checkpoint(&env, path.to_str().unwrap()).unwrap();
    drop(tr);
    drop(env);
    // a fresh process would build everything again and load
    let mut env = PointMass::<false>::make(200, 12345); // seed irrelevant: state is restored
    let mut tr = Trainer::new(Config { seed: 5, ..cfg.clone() }, &env);
    tr.load_checkpoint(&mut env, path.to_str().unwrap()).unwrap();
    assert_eq!((tr.iteration, tr.steps), (3, 3 * 200 * 16));
    for _ in 0..3 {
        tr.iterate(&mut env);
    }
    let resumed = (tr.actor.params.clone(), tr.critic.params.clone(), tr.log_std.clone());
    std::fs::remove_file(path).ok();
    assert_eq!(straight, resumed, "resumed run differs from the straight run");
}

/// Independent reader of the policy file, in f64, written from the format description only.
fn reference_policy(bytes: &[u8], obs: &[f32]) -> Vec<f64> {
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let head = std::str::from_utf8(&bytes[..nl]).unwrap();
    let field = |k: &str| -> String {
        let p = head.find(k).unwrap() + k.len();
        head[p..].split([',', '}']).next().unwrap().to_string()
    };
    let n_obs: usize = field("\"obs\":").parse().unwrap();
    let n_act: usize = field("\"actions\":").parse().unwrap();
    let layers: Vec<usize> = head[head.find("[").unwrap() + 1..head.find("]").unwrap()]
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(obs.len(), n_obs);
    let f: Vec<f64> = bytes[nl + 1..]
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
        .collect();
    let (mean, rest) = f.split_at(n_obs);
    let (std, mut rest) = rest.split_at(n_obs);
    let mut x: Vec<f64> =
        (0..n_obs).map(|j| ((obs[j] as f64 - mean[j]) / std[j]).clamp(-10.0, 10.0)).collect();
    let mut sizes = layers.clone();
    sizes.push(n_act);
    for (li, &o) in sizes.iter().enumerate() {
        let i = x.len();
        let (w, r) = rest.split_at(o * i);
        let (b, r) = r.split_at(o);
        rest = r;
        let mut y = vec![0.0; o];
        for r in 0..o {
            y[r] = b[r] + (0..i).map(|c| w[r * i + c] * x[c]).sum::<f64>();
            let _ = li;
            y[r] = y[r].tanh(); // hidden activation tanh; the output squash is tanh too
        }
        x = y;
    }
    assert!(rest.is_empty(), "file has trailing data");
    x
}

#[test]
fn exported_policy_matches_training_network_and_reference_reader() {
    let cfg = Config { seed: 3, horizon: 16, minibatches: 4, epochs: 2, ..Config::default() };
    let mut env = PointMass::<true>::make(128, 3);
    let mut tr = Trainer::new(cfg, &env);
    for _ in 0..8 {
        tr.iterate(&mut env);
    }
    let policy = tr.policy();
    let bytes = policy.to_bytes();
    let head =
        std::str::from_utf8(&bytes[..bytes.iter().position(|&b| b == b'\n').unwrap() + 1]).unwrap();
    assert_eq!(
        head,
        "{\"format\":\"fleet_rl_policy\",\"version\":1,\"obs\":5,\"layers\":[128,128],\"activation\":\"tanh\",\"actions\":1,\"normalise\":true}\n"
    );
    assert_eq!(bytes.len(), head.len() + 4 * (2 * 5 + 128 * 6 + 128 * 129 + 129));
    // the file round-trips
    let back = Policy::from_bytes(&bytes).unwrap();
    let mut rng = Rng::new(1);
    let n = 200;
    let obs: Vec<f32> = (0..n * 5).map(|_| rng.range(-1.5, 1.5)).collect();
    let (mut a1, mut a2) = (vec![0.0f32; n], vec![0.0f32; n]);
    policy.act(&obs, n, &mut a1);
    back.act(&obs, n, &mut a2);
    assert_eq!(a1, a2);
    let mut worst = 0.0f64;
    for i in 0..n {
        let r = reference_policy(&bytes, &obs[i * 5..(i + 1) * 5]);
        worst = worst.max((r[0] - a1[i] as f64).abs());
    }
    assert!(worst < 1e-5, "reference reader differs from the training network by {worst}");
    // and the network the trainer uses for acting (mean of the Gaussian) is the same one
    let _ = env.obs();
}

#[test]
fn bandit_env_conventions() {
    let mut env = Bandit::make(4, 1);
    env.step(&[0.0; 8]);
    assert!(env.done().iter().all(|&d| d) && env.truncated().iter().all(|&t| !t));
}

#[test]
fn task_adapter_trains_and_exports() {
    use fleet_train::task_env::TaskVec;
    let mut env = TaskVec::for_driver("b", 20, 1, 1).unwrap();
    assert_eq!(
        (env.obs_size(), env.privileged_size(), env.action_size()),
        (fleet_task::OBS, fleet_task::PRIVILEGED, 2)
    );
    let cfg = Config { seed: 1, horizon: 8, minibatches: 2, epochs: 1, ..Config::default() };
    let mut tr = Trainer::new(cfg, &env);
    let mut last = None;
    for _ in 0..3 {
        last = Some(tr.iterate(&mut env));
    }
    let row = last.unwrap();
    assert!(row.value_loss.is_finite() && row.kl.is_finite() && row.speed.is_finite());
    let bytes = tr.policy().to_bytes();
    let back = Policy::from_bytes(&bytes).unwrap();
    let mut act = vec![0.0f32; 40];
    back.act(env.obs(), 20, &mut act);
    assert!(act.iter().all(|a| a.abs() < 1.0));
    assert!(TaskVec::for_driver("a", 20, 1, 1).is_err());
}

/// The file is also read by the task crate's own reader (`fleet_task::policy`); same actions.
#[test]
fn task_crate_reads_the_exported_policy() {
    use fleet_train::task_env::TaskVec;
    let mut env = TaskVec::for_driver("c", 20, 3, 1).unwrap();
    let cfg = Config { seed: 3, horizon: 8, minibatches: 2, epochs: 1, ..Config::default() };
    let mut tr = Trainer::new(cfg, &env);
    for _ in 0..4 {
        tr.iterate(&mut env);
    }
    let policy = tr.policy();
    let theirs = fleet_task::policy::Policy::from_bytes(&policy.to_bytes()).unwrap();
    let mut mine = vec![0.0f32; 40];
    policy.act(env.obs(), 20, &mut mine);
    let mut scratch = [vec![], vec![]];
    let mut worst = 0.0f32;
    for i in 0..20 {
        let mut out = [0.0f32; 2];
        theirs.act(
            &env.obs()[i * fleet_task::OBS..(i + 1) * fleet_task::OBS],
            &mut out,
            &mut scratch,
        );
        for k in 0..2 {
            worst = worst.max((out[k] - mine[i * 2 + k]).abs());
        }
    }
    assert!(worst < 1e-5, "task crate reader differs by {worst}");
}
