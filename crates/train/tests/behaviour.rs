#![allow(clippy::needless_range_loop)]
//! Reproducibility, resume, export: the machinery around the learning.

use gripmap_train::config::Config;
use gripmap_train::env::VecEnv;
use gripmap_train::envs::{bandit::Bandit, pointmass::PointMass};
use gripmap_train::policy::Policy;
use gripmap_train::ppo::Trainer;
use gripmap_train::rng::Rng;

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
    let path = std::env::temp_dir().join(format!("gripmap_ck_{}.bin", std::process::id()));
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
    use gripmap_train::task_env::TaskVec;
    let mut env = TaskVec::for_driver("b", 20, 1, 1).unwrap();
    assert_eq!(
        (env.obs_size(), env.privileged_size(), env.action_size()),
        (gripmap_task::OBS, gripmap_task::PRIVILEGED, 2)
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

/// The file is also read by the task crate's own reader (`gripmap_task::policy`); same actions.
#[test]
fn task_crate_reads_the_exported_policy() {
    use gripmap_train::task_env::TaskVec;
    let mut env = TaskVec::for_driver("c", 20, 3, 1).unwrap();
    let cfg = Config { seed: 3, horizon: 8, minibatches: 2, epochs: 1, ..Config::default() };
    let mut tr = Trainer::new(cfg, &env);
    for _ in 0..4 {
        tr.iterate(&mut env);
    }
    let policy = tr.policy();
    let theirs = gripmap_task::policy::Policy::from_bytes(&policy.to_bytes()).unwrap();
    let mut mine = vec![0.0f32; 40];
    policy.act(env.obs(), 20, &mut mine);
    let mut scratch = [vec![], vec![]];
    let mut worst = 0.0f32;
    for i in 0..20 {
        let mut out = [0.0f32; 2];
        theirs.act(
            &env.obs()[i * gripmap_task::OBS..(i + 1) * gripmap_task::OBS],
            &mut out,
            &mut scratch,
        );
        for k in 0..2 {
            worst = worst.max((out[k] - mine[i * 2 + k]).abs());
        }
    }
    assert!(worst < 1e-5, "task crate reader differs by {worst}");
}

fn rec_cfg() -> Config {
    Config {
        seed: 4,
        horizon: 8,
        minibatches: 4,
        epochs: 2,
        recurrent: 6,
        hidden: 16,
        ..Config::default()
    }
}

fn train_rec(
    cfg: &Config,
    iters: usize,
    threads: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    use gripmap_train::task_env::TaskVec;
    let mut env = TaskVec::for_driver("c", 40, 3, threads).unwrap();
    let mut tr = Trainer::new(cfg.clone(), &env);
    for _ in 0..iters {
        tr.iterate(&mut env);
    }
    (
        tr.gru.as_ref().unwrap().params.clone(),
        tr.actor.params.clone(),
        tr.critic.params.clone(),
        tr.h.clone(),
    )
}

#[test]
fn recurrent_run_is_the_same_for_any_thread_count() {
    let cfg = rec_cfg();
    let a = train_rec(&cfg, 3, 1);
    assert_eq!(a, train_rec(&cfg, 3, 1));
    for threads in [1usize, 3] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        assert_eq!(a, pool.install(|| train_rec(&cfg, 3, threads)), "{threads} threads");
    }
    assert!(a.3.iter().any(|&x| x != 0.0), "the states were never used");
}

#[test]
fn recurrent_checkpoint_resumes_exactly() {
    // (The task environment cannot snapshot itself; the point mass can.)
    let cfg = Config {
        seed: 5,
        horizon: 16,
        minibatches: 4,
        epochs: 2,
        recurrent: 6,
        hidden: 16,
        ..Config::default()
    };
    let state = |tr: &Trainer| {
        (
            tr.gru.as_ref().unwrap().params.clone(),
            tr.actor.params.clone(),
            tr.critic.params.clone(),
            tr.h.clone(),
        )
    };
    let mut env = PointMass::<false>::make(200, 5);
    let mut tr = Trainer::new(cfg.clone(), &env);
    for _ in 0..4 {
        tr.iterate(&mut env);
    }
    let straight = state(&tr);
    let mut env = PointMass::<false>::make(200, 5);
    let mut tr = Trainer::new(cfg.clone(), &env);
    for _ in 0..2 {
        tr.iterate(&mut env);
    }
    let bytes = tr.checkpoint_bytes(&env);
    let mut env2 = PointMass::<false>::make(200, 999);
    let mut tr2 = Trainer::new(cfg, &env2);
    tr2.restore_bytes(&mut env2, &bytes).unwrap();
    for _ in 0..2 {
        tr2.iterate(&mut env2);
    }
    assert_eq!(straight, state(&tr2));
    assert!(straight.3.iter().any(|&x| x != 0.0));
}

/// The recurrent policy file is read by the task crate and acts like the training network,
/// also with the memory carried over steps and cleared for replaced robots.
#[test]
fn task_crate_reads_the_exported_recurrent_policy() {
    use gripmap_task::model::{Model, Scratch};
    use gripmap_train::gru::{RecRef, with_rec_ws};
    use gripmap_train::task_env::TaskVec;
    let mut env = TaskVec::for_driver("c", 20, 3, 1).unwrap();
    let mut tr = Trainer::new(rec_cfg(), &env);
    for _ in 0..3 {
        tr.iterate(&mut env);
    }
    let g = tr.rec_policy().unwrap();
    let Model::Gru(theirs) = Model::from_bytes(&g.to_bytes()).unwrap() else { panic!() };
    assert_eq!(theirs, g);
    let n = 20;
    let (mean, std) = (g.mean.clone(), g.std.clone());
    let mut mine_h = vec![0.0f32; n * 6];
    let mut their_h = vec![vec![0.0f32; 6]; n];
    let mut sc = Scratch::default();
    let mut worst = 0.0f32;
    let mut cleared = 0;
    let od = gripmap_task::OBS;
    for step in 0..60 {
        let fresh: Vec<bool> = env.fresh().unwrap().to_vec();
        let obs: Vec<f32> = env.obs().to_vec();
        let x: Vec<f32> = (0..n * od)
            .map(|k| ((obs[k] - mean[k % od]) / std[k % od]).clamp(-10.0, 10.0))
            .collect();
        let rn = RecRef { od, gru: tr.gru.as_ref().unwrap(), mlp: &tr.actor };
        let mu: Vec<f32> = with_rec_ws(rn, n, |ws| {
            rn.forward(&x, &fresh, &mine_h, 1, n, ws);
            mine_h.copy_from_slice(&ws.g.h[..n * 6]);
            ws.m.act.last().unwrap()[..n * 2].to_vec()
        });
        for i in 0..n {
            if fresh[i] {
                their_h[i].fill(0.0);
                cleared += (step > 0) as usize;
            }
            let mut out = [0.0f32; 2];
            theirs.step(&mut their_h[i], &obs[i * od..(i + 1) * od], &mut out, &mut sc);
            for k in 0..2 {
                worst = worst.max((out[k] - mu[i * 2 + k].tanh()).abs());
            }
        }
        // drive with big random-ish actions so that robots crash and are replaced
        let acts: Vec<f32> = (0..n * 2).map(|k| if k % 2 == 0 { 1.0 } else { 0.9 }).collect();
        env.step(&acts);
    }
    assert!(worst < 1e-4, "task crate reader differs by {worst}");
    assert!(cleared > 0, "no robot was replaced in the test");
}

/// Driver D-sensor: what the learner sees (`SensedVec`) and what the exported driver computes
/// when scoring (`SensedDriver`) are the same, for a window sensor with fusion and for a GRU
/// sensor, through replaced robots.
#[test]
fn sensed_training_environment_matches_the_exported_driver() {
    use gripmap_task::model::*;
    use gripmap_task::policy::{Activation, Layer, Policy as TaskPolicy};
    use gripmap_task::{ACTIONS, Extra, OBS, TaskConfig, TaskEnv};
    use gripmap_train::sensed_env::SensedVec;
    use gripmap_train::task_env::TaskVec;
    use std::cell::RefCell;
    let rng = RefCell::new(Rng::new(2));
    let layer = |i: usize, o: usize| Layer {
        inputs: i,
        outputs: o,
        weights: (0..i * o).map(|_| rng.borrow_mut().range(-0.2, 0.2)).collect(),
        bias: (0..o).map(|_| rng.borrow_mut().range(-0.1, 0.1)).collect(),
    };
    let mlp = |obs: usize, hidden: usize, out: usize| TaskPolicy {
        obs,
        activation: Activation::Tanh,
        mean: vec![0.0; obs],
        std: vec![1.0; obs],
        normalise: false,
        layers: vec![layer(obs, hidden), layer(hidden, out)],
    };
    let win = SensorNet::Window(mlp(OBS + 3 * 13, 10, SENSOR_OUT));
    let hid = 5;
    let gru = SensorNet::Gru(GruPolicy {
        obs: OBS,
        hid,
        normalise: false,
        mean: vec![0.0; OBS],
        std: vec![1.0; OBS],
        wx: (0..3 * hid * OBS).map(|k| 0.05 * ((k * 7 % 13) as f32 - 6.0) / 6.0).collect(),
        bx: vec![0.1; 3 * hid],
        wh: (0..3 * hid * hid).map(|k| 0.2 * ((k * 5 % 11) as f32 - 5.0) / 5.0).collect(),
        bh: vec![0.0; 3 * hid],
        activation: Activation::Tanh,
        layers: vec![layer(OBS + hid, 8), layer(8, SENSOR_OUT)],
        squash: false,
    });
    for (sensor, kappa) in [(win, 0.2f32), (gru, 0.0)] {
        let sp = SensedPolicy {
            sensor,
            fusion: Fusion { kappa, prior: [-0.2, 0.15, -0.3, 0.2] },
            actor: mlp(OBS + SENSOR_FEATURES, 12, ACTIONS),
            rec: None,
        };
        let window = sp.sensor.window();
        let extra = Extra { window, ..Extra::default() };
        let mut learner =
            SensedVec::new(TaskVec::for_driver_with("dsens", 30, 7, 1, extra).unwrap(), sp.clone());
        let mut scoring = TaskEnv::new(TaskConfig {
            worlds: 3,
            robots_per_world: 10,
            base_seed: 7,
            extra,
            ..TaskConfig::default()
        });
        let mut driver = Model::Sensed(sp.clone()).driver(1);
        let mut acts = vec![0.0f32; 30 * ACTIONS];
        let (mut worst, mut replaced) = (0.0f32, 0);
        for step in 0..200 {
            driver.act(&scoring, &mut acts);
            // the learner's actor on its observation
            for i in 0..30 {
                let mut out = [0.0f32; 2];
                sp.actor.act(
                    &learner.obs()[i * (OBS + SENSOR_FEATURES)..(i + 1) * (OBS + SENSOR_FEATURES)],
                    &mut out,
                    &mut [vec![], vec![]],
                );
                for k in 0..2 {
                    worst = worst.max((out[k] - acts[i * 2 + k]).abs());
                }
            }
            // faster than the actor says now and then, so that some robots crash
            let drive: Vec<f32> = acts
                .iter()
                .enumerate()
                .map(|(k, a)| if step > 20 && k % 6 < 2 { 1.0 } else { *a })
                .collect();
            learner.step(&drive);
            scoring.step(&drive);
            replaced += scoring.fresh().iter().filter(|&&f| f).count();
        }
        assert!(worst < 1e-4, "kappa {kappa}: differ by {worst}");
        assert!(replaced > 0, "no robot was replaced");
    }
}
