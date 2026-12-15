//! PPO on problems with known answers. Release mode only (`cargo test --release`).

use fleet_train::config::Config;
use fleet_train::envs::{bandit::Bandit, classic::*, pointmass::*};
use fleet_train::eval::evaluate;
use fleet_train::policy::Policy;
use fleet_train::runner::run;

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
