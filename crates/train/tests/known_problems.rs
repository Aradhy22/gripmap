#![allow(clippy::needless_range_loop)]
//! PPO on problems with known answers. Release mode only (`cargo test --release`).

use gripmap_train::config::Config;
use gripmap_train::envs::{bandit::Bandit, classic::*, pointmass::*};
use gripmap_train::eval::evaluate;
use gripmap_train::policy::Policy;
use gripmap_train::runner::run;

fn cfg(steps: u64, envs: usize, seed: u64) -> Config {
    Config { steps, envs, seed, print_every: 0, ..Config::default() }
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow: run with --release")]
fn bandit_reaches_the_optimum() {
    let c = cfg(1_000_000, 256, 1);
    let tr = run(&c, &mut Bandit::make(256, 1)).unwrap();
    let r = evaluate(&mut Bandit::make(1000, 77), &tr.policy(), 1);
    println!("bandit: deterministic return {:.5} (optimum 0)", r.mean_return);
    assert!(r.mean_return > -0.003, "{}", r.mean_return);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow: run with --release")]
fn cartpole_is_solved() {
    let c = cfg(2_000_000, 256, 1);
    let tr = run(&c, &mut CartPole::make(256, 1)).unwrap();
    let r = evaluate(&mut CartPole::make(200, 55), &tr.policy(), 500);
    println!(
        "cartpole: deterministic return {:.1} over {} episodes (solved 475, best 500)",
        r.mean_return, r.episodes
    );
    assert!(r.mean_return >= 475.0, "{}", r.mean_return);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow: run with --release")]
fn pendulum_swings_up() {
    let c = cfg(6_000_000, 256, 1);
    let tr = run(&c, &mut Pendulum::make(256, 1)).unwrap();
    let r = evaluate(&mut Pendulum::make(500, 55), &tr.policy(), 200);
    println!(
        "pendulum: deterministic return {:.1} over {} episodes (good controllers about -150)",
        r.mean_return, r.episodes
    );
    assert!(r.mean_return > -200.0, "{}", r.mean_return);
}

fn slowdown_by_friction(policy: &Policy, visible: bool, c: f32) -> (f64, f64) {
    let trips = eval_trips(3000, c, 4242);
    let low: Vec<Trip> = trips.iter().copied().filter(|t| t.mu < 0.45).collect();
    let high: Vec<Trip> = trips.iter().copied().filter(|t| t.mu > 0.8).collect();
    let f = |t: &[Trip]| {
        if visible { score_policy::<true>(policy, t) } else { score_policy::<false>(policy, t) }
    };
    (f(&low).braking_onset, f(&high).braking_onset)
}

fn check_pointmass(visible: bool) {
    let c = cfg(10_000_000, 512, 2);
    let policy = if visible {
        run(&c, &mut PointMass::<true>::make(512, 2)).unwrap().policy()
    } else {
        run(&c, &mut PointMass::<false>::make(512, 2)).unwrap().policy()
    };
    let mut onsets = vec![];
    let mut incidents = vec![];
    for &caution in &[0.0f32, 0.5, 1.0] {
        let trips = eval_trips(3000, caution, 4242);
        let s = if visible {
            score_policy::<true>(&policy, &trips)
        } else {
            score_policy::<false>(&policy, &trips)
        };
        let (best, st) = reference_return(&trips, visible);
        println!(
            "pointmass visible={visible} caution {caution}: return {:.3} (best strategy {:.3}), incidents {:.3}, steps {:.1}, braking starts {:.2} m before goal [{st:?}]",
            s.mean_return, best, s.incident_share, s.mean_steps, s.braking_onset
        );
        assert!(
            s.mean_return > best - 0.25,
            "caution {caution}: return {} against best strategy {best}",
            s.mean_return
        );
        onsets.push(s.braking_onset);
        incidents.push(s.incident_share);
    }
    let (low, high) = slowdown_by_friction(&policy, visible, 0.5);
    println!(
        "pointmass visible={visible}: braking starts distance at low friction {low:.2} m, at high friction {high:.2} m"
    );
    if visible {
        assert!(low > 1.4 * high, "visible friction is not used: {low} vs {high}");
        assert!(incidents.iter().all(|&i| i < 0.1), "{incidents:?}");
    } else {
        assert!(onsets[2] > onsets[0] + 0.25, "no earlier braking with caution: {onsets:?}");
        assert!(incidents[2] < incidents[0], "{incidents:?}");
        assert!(
            low < 1.3 * high && high < 1.3 * low,
            "hidden friction should not matter: {low} vs {high}"
        );
    }
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow: run with --release")]
fn pointmass_with_hidden_friction() {
    check_pointmass(false);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow: run with --release")]
fn pointmass_with_visible_friction() {
    check_pointmass(true);
}

/// A problem that needs memory across trips: every robot has a hidden sign that is shown
/// only in the very first observation of its life (a new robot is drawn every 60 steps, and
/// a trip lasts 5 steps); the reward is +1 for an action of that sign, -1 otherwise. A policy
/// without memory gets 0 on average; a recurrent one that clears its state for replaced robots
/// and keeps it across trips gets close to 1.
struct Recall {
    n: usize,
    sign: Vec<f32>,
    age: Vec<u32>,
    obs: Vec<f32>,
    privv: Vec<f32>,
    rew: Vec<f32>,
    done: Vec<bool>,
    trunc: Vec<bool>,
    fresh: Vec<bool>,
    rng: gripmap_train::rng::Rng,
}

impl Recall {
    fn new(n: usize, seed: u64) -> Self {
        let mut e = Recall {
            n,
            sign: vec![1.0; n],
            age: vec![0; n],
            obs: vec![0.0; 2 * n],
            privv: vec![0.0; n],
            rew: vec![0.0; n],
            done: vec![false; n],
            trunc: vec![false; n],
            fresh: vec![true; n],
            rng: gripmap_train::rng::Rng::new(seed),
        };
        for i in 0..n {
            e.replace(i);
        }
        e
    }
    fn replace(&mut self, i: usize) {
        self.sign[i] = if self.rng.uniform() < 0.5 { -1.0 } else { 1.0 };
        self.age[i] = 0;
        self.fresh[i] = true;
        self.obs[2 * i] = self.sign[i];
        self.obs[2 * i + 1] = 1.0;
        self.privv[i] = self.sign[i];
    }
}

impl gripmap_train::env::VecEnv for Recall {
    fn len(&self) -> usize {
        self.n
    }
    fn obs_size(&self) -> usize {
        2
    }
    fn privileged_size(&self) -> usize {
        1
    }
    fn action_size(&self) -> usize {
        1
    }
    fn obs(&self) -> &[f32] {
        &self.obs
    }
    fn privileged(&self) -> &[f32] {
        &self.privv
    }
    fn step(&mut self, a: &[f32]) {
        self.fresh.fill(false);
        for i in 0..self.n {
            self.rew[i] = if a[i] * self.sign[i] > 0.0 { 1.0 } else { -1.0 };
            self.age[i] += 1;
            self.done[i] = self.age[i].is_multiple_of(5);
            self.obs[2 * i] = 0.0;
            if self.age[i] >= 60 {
                self.replace(i);
            }
        }
    }
    fn rewards(&self) -> &[f32] {
        &self.rew
    }
    fn done(&self) -> &[bool] {
        &self.done
    }
    fn truncated(&self) -> &[bool] {
        &self.trunc
    }
    fn final_obs(&self, i: usize) -> &[f32] {
        &self.obs[2 * i..2 * i + 2]
    }
    fn final_privileged(&self, i: usize) -> &[f32] {
        &self.privv[i..i + 1]
    }
    fn fresh(&self) -> Option<&[bool]> {
        Some(&self.fresh)
    }
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow: run with --release")]
fn recurrent_policy_remembers_across_trips_and_plain_one_cannot() {
    let mut results = vec![];
    for recurrent in [0usize, 8] {
        let c = Config { recurrent, horizon: 32, hidden: 32, ..cfg(1_500_000, 256, 1) };
        let mut env = Recall::new(256, 1);
        let mut tr = gripmap_train::ppo::Trainer::new(c.clone(), &env);
        let mut last = f64::NAN;
        while tr.steps < c.steps {
            let row = tr.iterate(&mut env);
            last = row.mean_return;
        }
        println!("recall: recurrent {recurrent}: mean return per trip (5 steps, best 5) {last:.2}");
        results.push(last);
    }
    assert!(results[0] < 1.0, "a policy without memory should not solve it: {}", results[0]);
    assert!(results[1] > 4.0, "the recurrent policy should remember: {}", results[1]);
}
