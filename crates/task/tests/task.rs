//! Determinism, disjoint worlds, a follower on dry floor, and the policy file.

use gripmap_sim::variety::{self, Split};
use gripmap_task::policy::*;
use gripmap_task::rules::{BlindRules, Params, SeeingRules};
use gripmap_task::*;
use std::collections::HashSet;

fn drive(cfg: TaskConfig, steps: usize, seeing: bool) -> (Vec<f32>, Vec<f32>, Vec<Trip>, f64) {
    let mut cfg = cfg;
    cfg.grip_known = seeing;
    let mut env = TaskEnv::new(cfg);
    let mut d: Box<dyn Driver> = if seeing {
        Box::new(SeeingRules::new(Params::default()))
    } else {
        Box::new(BlindRules::new(Params::default()))
    };
    let mut acts = vec![0.0; env.len() * ACTIONS];
    let mut trips = Vec::new();
    for _ in 0..steps {
        d.act(&env, &mut acts);
        env.step(&acts);
        trips.extend_from_slice(env.trips());
    }
    (env.obs().to_vec(), env.rewards().to_vec(), trips, env.time())
}

#[test]
fn same_result_for_any_number_of_threads_and_on_every_run() {
    let base =
        TaskConfig { worlds: 5, robots_per_world: 4, threads: 1, ..TaskConfig::validation(5, 4) };
    let reference = drive(base.clone(), 400, false);
    assert!(!reference.2.is_empty());
    for threads in [1, 2, 3, 7] {
        let got = drive(TaskConfig { threads, ..base.clone() }, 400, false);
        assert_eq!(got.0, reference.0, "obs with {threads} threads");
        assert_eq!(got.1, reference.1);
        assert_eq!(got.2, reference.2, "trips with {threads} threads");
    }
    let (a, b) = (drive(base.clone(), 200, true), drive(base, 200, true));
    assert_eq!(a.0, b.0);
}

#[test]
fn a_robot_does_not_depend_on_its_neighbours() {
    // Robot 0 of the same world, with different numbers of other robots driven differently.
    let few = TaskConfig { worlds: 1, robots_per_world: 4, ..TaskConfig::validation(1, 4) };
    let mut a = TaskEnv::new(few.clone());
    let mut b = TaskEnv::new(few);
    let mut acts = vec![0.0f32; 4 * ACTIONS];
    let mut other = vec![0.0f32; 4 * ACTIONS];
    for step in 0..300 {
        let v = 0.4 + 0.5 * ((step / 20) % 2) as f32;
        for i in 0..4 {
            acts[2 * i] = v;
            acts[2 * i + 1] = 0.1;
            // The other robots of `b` get other actions, and fresh trips (they crash).
            other[2 * i] = if i == 0 { v } else { 1.0 };
            other[2 * i + 1] = if i == 0 { 0.1 } else { 1.0 };
        }
        a.step(&acts);
        b.step(&other);
        assert_eq!(a.obs()[..OBS], b.obs()[..OBS], "step {step}");
        assert_eq!(a.rewards()[0], b.rewards()[0]);
    }
}

#[test]
fn validation_test_harder_and_training_worlds_are_disjoint() {
    let n = 600;
    let seeds = |cfg: TaskConfig| -> HashSet<u64> { (0..n).map(|w| cfg.world_seed(w)).collect() };
    let sets = [
        seeds(TaskConfig::validation(n, 1)),
        seeds(TaskConfig::test(n, 1)),
        seeds(TaskConfig::harder(n, 1)),
        seeds(TaskConfig { split: Split::Train, ..TaskConfig::default() }),
    ];
    for s in &sets {
        assert_eq!(s.len(), n, "seeds repeat");
    }
    for i in 0..4 {
        for j in i + 1..4 {
            assert!(sets[i].is_disjoint(&sets[j]), "sets {i} and {j} share a world");
        }
    }
    // Training seeds are even, all others odd; the index ranges do not overlap.
    assert!(sets[3].iter().all(|s| s % 2 == 0));
    assert!(sets[..3].iter().all(|s| s.iter().all(|s| s % 2 == 1)));
    assert!(TaskConfig::validation(TEST_FIRST, 1).first_world + TEST_FIRST <= TEST_FIRST);
    let _ = variety::world_seed(0, Split::Test, 0);
}

#[test]
fn a_careful_follower_on_dry_floor_has_almost_no_incidents() {
    let cfg = TaskConfig {
        worlds: 6,
        robots_per_world: 8,
        varied: false,
        ..TaskConfig::validation(6, 8)
    };
    let mut env = TaskEnv::new(cfg);
    let mut d = BlindRules::new(Params { a_corner: 1.0, ..Params::default() });
    let mut acts = vec![0.0; env.len() * ACTIONS];
    let (mut n, mut bad) = (0, 0);
    while n < 300 {
        d.act(&env, &mut acts);
        env.step(&acts);
        for t in env.trips() {
            n += 1;
            bad += (t.incident != Incident::None) as usize;
            assert!(!t.crossed_wet, "the dry floor was wet");
        }
    }
    assert!(bad * 100 <= n, "{bad} of {n} trips had an incident");
}

#[test]
fn trips_are_long_enough_and_stay_in_the_hall() {
    let (_, _, trips, _) = drive(TaskConfig::validation(4, 5), 600, false);
    assert!(trips.len() > 10);
    for t in &trips {
        assert!(t.length >= 8.9, "route of {} m", t.length);
        assert!(t.time > 0.0 && t.progress <= t.length + 1e-3 && t.progress >= 0.0);
        assert!(t.caution >= 0.0 && t.caution <= 1.0);
    }
}

#[test]
fn set_caution_fixes_the_value_for_all_trips() {
    let mut env = TaskEnv::new(TaskConfig::validation(2, 3));
    env.set_caution(Some(0.25));
    for i in 0..env.len() {
        assert!((env.obs()[i * OBS + o::CAUTION] - (-0.5)).abs() < 1e-6);
    }
    let acts = vec![0.5; env.len() * ACTIONS];
    for _ in 0..50 {
        env.step(&acts);
    }
    for t in env.trips() {
        assert_eq!(t.caution, 0.25);
    }
    assert!(env.obs().chunks(OBS).all(|r| (r[o::CAUTION] + 0.5).abs() < 1e-6));
}

#[test]
fn done_rows_hold_the_final_observation() {
    let mut env = TaskEnv::new(TaskConfig::validation(2, 6));
    let mut d = BlindRules::new(Params::default());
    let mut acts = vec![0.0; env.len() * ACTIONS];
    let mut seen = 0;
    for _ in 0..800 {
        d.act(&env, &mut acts);
        env.step(&acts);
        assert_eq!(env.trips().len(), env.done().iter().filter(|d| **d).count());
        for i in 0..env.len() {
            if env.done()[i] {
                seen += 1;
                // The new trip starts at its beginning, the final row shows the end.
                assert!(env.obs()[i * OBS + o::GOAL] > env.final_obs(i)[o::GOAL] - 1e-6);
                assert!(env.final_obs(i).iter().all(|x| x.is_finite()));
                assert!(env.final_privileged(i).iter().all(|x| x.is_finite()));
            }
        }
        assert!(env.obs().iter().all(|x| x.is_finite()));
        assert!(env.rewards().iter().all(|x| x.is_finite()));
    }
    assert!(seen > 5);
}

fn random_policy(seed: u64, normalise: bool, activation: Activation) -> Policy {
    let mut rng = gripmap_sim::rng::Rng::new(seed);
    let sizes = [OBS, 16, 8, ACTIONS];
    let layers = sizes
        .windows(2)
        .map(|w| Layer {
            inputs: w[0],
            outputs: w[1],
            weights: (0..w[0] * w[1]).map(|_| rng.range(-0.3, 0.3)).collect(),
            bias: (0..w[1]).map(|_| rng.range(-0.1, 0.1)).collect(),
        })
        .collect();
    Policy {
        obs: OBS,
        activation,
        mean: (0..OBS).map(|_| rng.range(-0.2, 0.2)).collect(),
        std: (0..OBS).map(|_| rng.range(0.5, 1.5)).collect(),
        normalise,
        layers,
    }
}

#[test]
fn the_policy_file_round_trips_and_has_the_agreed_header() {
    for (norm, act) in [(true, Activation::Tanh), (false, Activation::Relu)] {
        let mut p = random_policy(3, norm, act);
        if !norm {
            p.mean = vec![0.0; OBS];
            p.std = vec![1.0; OBS];
        }
        let bytes = p.to_bytes();
        let header =
            std::str::from_utf8(&bytes[..bytes.iter().position(|&b| b == b'\n').unwrap()]).unwrap();
        assert!(header.starts_with(&format!(
            "{{\"format\":\"fleet_rl_policy\",\"version\":1,\"obs\":{OBS},\"layers\":[16,8],"
        )));
        assert_eq!(Policy::from_bytes(&bytes).unwrap(), p);
        let path = std::env::temp_dir().join(format!("gripmap_policy_{norm}.bin"));
        p.save(&path).unwrap();
        assert_eq!(Policy::load(&path).unwrap(), p);
        let _ = std::fs::remove_file(path);
    }
    // The line of the agreement is read.
    let agreed = b"{\"format\":\"fleet_rl_policy\",\"version\":1,\"obs\":2,\"layers\":[3],\"activation\":\"tanh\",\"actions\":1,\"normalise\":false}\n";
    let mut file = agreed.to_vec();
    // Layer 1: 3 x 2 weights and 3 biases; layer 2: 1 x 3 weights and 1 bias.
    for x in [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5] {
        file.extend_from_slice(&x.to_le_bytes());
    }
    let p = Policy::from_bytes(&file).unwrap();
    let mut out = [0.0f32];
    p.act(&[0.3, -0.2], &mut out, &mut [vec![], vec![]]);
    let h = [0.3f32.tanh(), (-0.2f32).tanh(), (0.1f32).tanh()];
    let want = (h[0] + h[1] + h[2] + 0.5).tanh();
    assert!((out[0] - want).abs() < 1e-6, "{} vs {want}", out[0]);
    // Truncated and altered files are refused.
    assert!(Policy::from_bytes(&file[..file.len() - 4]).is_err());
    assert!(Policy::from_bytes(b"nonsense\n").is_err());
}

#[test]
fn the_policy_driver_gives_the_same_actions_for_any_number_of_threads() {
    let p = random_policy(9, true, Activation::Tanh);
    let env = TaskEnv::new(TaskConfig::validation(3, 5));
    let run = |threads| {
        let mut d = PolicyDriver::new(p.clone(), threads);
        let mut a = vec![0.0; env.len() * ACTIONS];
        d.act(&env, &mut a);
        a
    };
    let one = run(1);
    assert_eq!(one, run(4));
    assert!(one.iter().all(|x| x.abs() <= 1.0 && x.is_finite()));
    assert!(one.iter().any(|x| x.abs() > 1e-3));
}
