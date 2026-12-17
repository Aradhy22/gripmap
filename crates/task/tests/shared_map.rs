//! The shared map (docs/SHARED_MAP.md): where information comes from, delays, groups, memory of
//! replaced robots, and results that do not depend on the number of threads.

use gripmap_task::policy::{Activation, Layer, Policy};
use gripmap_task::shared_map::*;
use gripmap_task::*;

const W: usize = OBS;

/// Says "slippery with logit 8" when the first reading of the middle row is 1, else 0.
fn pulse_net() -> Hindsight {
    let mut w = vec![0.0f32; HIND_IN];
    w[(HIND_ROWS / 2) * WINDOW_FEATURES] = 8.0;
    Hindsight {
        situation: None,
        net: Policy {
            obs: HIND_IN,
            activation: Activation::Tanh,
            mean: vec![0.0; HIND_IN],
            std: vec![1.0; HIND_IN],
            normalise: false,
            layers: vec![Layer { inputs: HIND_IN, outputs: 1, weights: w, bias: vec![0.0] }],
        },
    }
}

fn clean(groups: Groups) -> MapConfig {
    MapConfig {
        params: MapParams { base: 0.5, prior: 0.5, clip: 20.0, ..MapParams::default() },
        dirt: Dirt { pos_sigma: 0.0, delay: (0.2, 0.2), loss: 0.0, bad: None },
        groups,
        mode: Mode::Reports,
    }
}

/// Robots drive along x at 1 m/s from x = -5, `y = 0.5 * robot`; robot `r` shows a pulse in
/// feature 0 at the steps for which `pulse(r, step)` is true.
fn run(
    mw: &mut MapWorld,
    robots: usize,
    steps: usize,
    pulse: impl Fn(usize, usize) -> bool,
    fresh_at: impl Fn(usize, usize) -> bool,
    mut each: impl FnMut(usize, &MapWorld),
) {
    let hind = pulse_net();
    for s in 0..steps {
        let mut rows = vec![0.0f32; robots * W];
        let mut pos = vec![];
        let mut fresh = vec![false; robots];
        for r in 0..robots {
            rows[r * W + o::MOTION] = pulse(r, s) as u8 as f32;
            pos.push((-5.0 + 0.1 * s as f32, 0.5 * r as f32));
            fresh[r] = s == 0 || fresh_at(r, s);
        }
        mw.update(s as f32 * 0.1, &pos, &rows, W, &fresh, &hind);
        each(s, mw);
    }
}

#[test]
fn a_report_is_about_the_place_two_seconds_ago_and_arrives_after_two_point_two() {
    let mut mw = MapWorld::new(clean(Groups::Size(10)), (24.0, 16.0), 1, 1);
    let s0 = 100usize; // (s0 + 20) is a multiple of the report interval
    let mut first = None;
    run(
        &mut mw,
        1,
        200,
        |_, s| s == s0,
        |_, _| false,
        |s, m| {
            if first.is_none() && m.cells_with_info() > 0 {
                first = Some(s);
            }
        },
    );
    let first = first.expect("the pulse must reach the map");
    // made at s0 + 20 (needs the 2 s after the place), delay 0.2 s, applied at the next step
    assert!(first >= s0 + 22, "applied at step {first}");
    assert!(first <= s0 + 24, "applied at step {first}");
    assert!(mw.stats.min_lag >= 2.15, "lag {}", mw.stats.min_lag);
    // the information is where the robot was at step s0 (x = 5), and nowhere near where it
    // was when the report was made (x = 7)
    let (_, here) = mw.read(0, 5.0, 0.0, 20.0);
    let (_, now) = mw.read(0, 7.0, 0.0, 20.0);
    assert!(here > 0.0, "nothing at the place that was reported");
    assert_eq!(now, 0.0);
    assert!(mw.cells_with_info() <= 25);
}

#[test]
fn nothing_is_known_where_no_report_came_from() {
    let mut mw = MapWorld::new(clean(Groups::Size(10)), (24.0, 16.0), 2, 1);
    // robot 0 pulses always; robot 1 never; positions differ in y by 0.5 m
    run(&mut mw, 2, 150, |r, _| r == 0, |_, _| false, |_, _| {});
    let (l1, i1) = mw.read(0, -2.0, 6.0, 15.0);
    assert_eq!((l1, i1), (0.0, 0.0));
    assert!(mw.stats.applied > 0 && mw.stats.made >= mw.stats.applied);
}

#[test]
fn groups_do_not_see_each_other() {
    let mut own = MapWorld::new(clean(Groups::Size(1)), (24.0, 16.0), 2, 1);
    run(&mut own, 2, 150, |r, _| r == 0, |_, _| false, |_, _| {});
    assert_eq!(own.groups(), 2);
    assert!(own.read(0, -1.0, 0.0, 15.0).1 > 0.0);
    assert_eq!(own.read(1, -1.0, 0.0, 15.0).1, 0.0);
    assert_eq!(own.read(1, -1.0, 0.5, 15.0).1, 0.0);
    let mut shared = MapWorld::new(clean(Groups::Size(2)), (24.0, 16.0), 2, 1);
    run(&mut shared, 2, 150, |r, _| r == 0, |_, _| false, |_, _| {});
    assert_eq!(shared.groups(), 1);
    assert!(shared.read(0, -1.0, 0.0, 15.0).1 > 0.0);
}

#[test]
fn a_pass_counts_once_but_two_robots_count_twice() {
    // One robot standing "on" a slippery place for a long time: all its reports are one pass.
    let mut one = MapWorld::new(clean(Groups::Size(10)), (24.0, 16.0), 1, 1);
    let hind = pulse_net();
    let (mut rows, mut fresh) = (vec![0.0f32; W], vec![true]);
    rows[o::MOTION] = 1.0;
    for s in 0..120 {
        one.update(s as f32 * 0.1, &[(0.1, 0.1)], &rows, W, &fresh, &hind);
        fresh[0] = false;
    }
    let e = MapParams::default().gain * 6.0;
    let (l, i) = one.read(0, 0.1, 0.1, 12.0);
    assert!((l - e).abs() < 0.05 * e && (i - e).abs() < 0.05 * e, "{l} {i} vs {e}");
    // two robots at the same place add up
    let mut two = MapWorld::new(clean(Groups::Size(10)), (24.0, 16.0), 2, 1);
    let (mut rows, mut fresh) = (vec![0.0f32; 2 * W], vec![true; 2]);
    rows[o::MOTION] = 1.0;
    rows[W + o::MOTION] = 1.0;
    for s in 0..120 {
        two.update(s as f32 * 0.1, &[(0.1, 0.1), (0.1, 0.1)], &rows, W, &fresh, &hind);
        fresh = vec![false; 2];
    }
    let (l2, _) = two.read(0, 0.1, 0.1, 12.0);
    assert!(l2 > 1.8 * e, "{l2} vs {e}");
}

#[test]
fn a_replaced_robot_makes_no_report_for_two_seconds_and_the_map_stays() {
    let mut mw = MapWorld::new(clean(Groups::Size(10)), (24.0, 16.0), 1, 1);
    let mut made_at = vec![];
    let mut info_before = 0.0;
    run(
        &mut mw,
        1,
        260,
        |_, _| true,
        |_, s| s == 150,
        |s, m| {
            made_at.push(m.stats.made);
            if s == 149 {
                info_before = m.read(0, -5.0 + 0.1 * 100.0, 0.0, 15.0).1;
            }
        },
    );
    assert!(info_before > 0.0);
    // no report is made between the replacement (step 150) and 40 steps later
    assert_eq!(made_at[150], made_at[149], "report made at replacement");
    assert_eq!(made_at[189], made_at[150], "report made in the first 4 s of a new robot");
    assert!(made_at[200] > made_at[189]);
    // the old map is still there
    assert!(mw.read(0, 5.0, 0.0, 26.0).1 > 0.0);
}

#[test]
fn the_map_changes_only_through_reports_and_oracle_needs_the_floor() {
    // Without readings that say anything there is no evidence at all.
    let mut mw = MapWorld::new(clean(Groups::Size(10)), (24.0, 16.0), 3, 1);
    run(&mut mw, 3, 200, |_, _| false, |_, _| false, |_, _| {});
    assert_eq!(mw.cells_with_info(), 0);
    // In report mode the oracle update does nothing.
    let world = gripmap_sim::world::World::new(gripmap_sim::world::WorldConfig {
        robots: 3,
        seed: 3,
        split: gripmap_sim::variety::Split::Train,
        hall: None,
        robot_contacts: false,
        puddles: false,
    });
    mw.update_oracle(&world, &[false; 3]);
    assert_eq!(mw.cells_with_info(), 0);
}

#[test]
fn losses_delays_and_a_broken_reporter() {
    let mut cfg = clean(Groups::Size(10));
    cfg.dirt.loss = 0.5;
    let mut mw = MapWorld::new(cfg, (24.0, 16.0), 1, 7);
    run(&mut mw, 1, 400, |_, _| false, |_, _| false, |_, _| {});
    let (made, lost) = (mw.stats.made as f32, mw.stats.lost as f32);
    assert!(made > 80.0 && (lost / made - 0.5).abs() < 0.2, "{lost}/{made}");
    // a broken sensor that always says "dry" at its place: strong negative evidence
    let mut cfg = clean(Groups::Size(10));
    cfg.dirt.bad = Some(-6.0);
    let mut mw = MapWorld::new(cfg, (24.0, 16.0), 2, 7);
    run(&mut mw, 2, 150, |r, _| r == 1, |_, _| false, |_, _| {});
    // robot 0 is the broken one, robot 1 (pulses) reports slippery at y = 0.5
    assert!(mw.read(0, -1.0, 0.0, 15.0).0 < -1.0);
    assert!(mw.read(0, -1.0, 0.5, 15.0).0 > 1.0 + (-1.0f32).min(0.0));
}

#[test]
fn maps_do_not_depend_on_the_number_of_threads() {
    let hind = {
        let mut w = vec![0.0f32; HIND_IN];
        for (k, v) in w.iter_mut().enumerate() {
            *v = ((k * 7919 % 101) as f32 / 101.0 - 0.5) * 0.4;
        }
        Hindsight {
            situation: None,
            net: Policy {
                obs: HIND_IN,
                activation: Activation::Tanh,
                mean: vec![0.0; HIND_IN],
                std: vec![1.0; HIND_IN],
                normalise: false,
                layers: vec![Layer { inputs: HIND_IN, outputs: 1, weights: w, bias: vec![1.0] }],
            },
        }
    };
    let go = |threads: usize| -> Vec<u64> {
        let cfg = TaskConfig { worlds: 6, threads, ..TaskConfig::default() };
        let mut env = TaskEnv::new(cfg);
        let mut maps = SharedMaps::new(
            MapConfig { groups: Groups::Random, ..MapConfig::default() },
            hind.clone(),
            threads,
        );
        let acts = vec![0.2f32; env.len() * ACTIONS];
        maps.update(&env);
        for _ in 0..150 {
            env.step(&acts);
            maps.update(&env);
        }
        maps.worlds.iter().map(|w| w.checksum()).collect()
    };
    let a = go(1);
    assert!(a.iter().all(|&c| c != go_empty()));
    assert_eq!(a, go(3));
    assert_eq!(a, go(8));
}

fn go_empty() -> u64 {
    MapWorld::new(MapConfig::default(), (24.0, 16.0), 10, 1).checksum()
}

#[test]
fn features_are_unknown_in_an_empty_map() {
    let cfg = TaskConfig { worlds: 2, ..TaskConfig::default() };
    let env = TaskEnv::new(cfg);
    let mut maps = SharedMaps::new(MapConfig::default(), pulse_net(), 1);
    maps.update(&env);
    let mut f = [9.0f32; MAP_FEATURES];
    maps.features(&env, 3, &mut f);
    let prior = MapParams::default().prior;
    for k in 0..12 {
        assert!((f[2 * k] - (2.0 * prior - 1.0)).abs() < 1e-5);
        assert_eq!(f[2 * k + 1], 0.0);
    }
}

fn mapped_policy() -> gripmap_task::model::MappedPolicy {
    use gripmap_task::model::{MappedPolicy, Model, SENSOR_FEATURES};
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/D1.policy");
    let Model::Sensed(mut sensed) = Model::load(path).unwrap() else { panic!("D1 is sensed") };
    let n = OBS + SENSOR_FEATURES + MAP_FEATURES;
    let w = |k: usize, len: usize| -> Vec<f32> {
        (0..len).map(|j| (((j * 31 + k * 17) % 97) as f32 / 97.0 - 0.5) * 0.3).collect()
    };
    sensed.actor = Policy {
        obs: n,
        activation: Activation::Tanh,
        mean: vec![0.0; n],
        std: vec![1.0; n],
        normalise: true,
        layers: vec![
            Layer { inputs: n, outputs: 16, weights: w(1, n * 16), bias: w(2, 16) },
            Layer { inputs: 16, outputs: 2, weights: w(3, 32), bias: w(4, 2) },
        ],
    };
    let mut h = pulse_net();
    h.situation = None;
    MappedPolicy { sensed, hind: h, map: MapConfig::default(), announce: None }
}

#[test]
fn a_mapped_policy_survives_a_file_and_drives_the_same_with_any_threads() {
    use gripmap_task::model::{MappedDriver, Model};
    let m = mapped_policy();
    let bytes = m.to_bytes();
    let Model::Mapped(back) = Model::from_bytes(&bytes).unwrap() else { panic!("kind") };
    assert_eq!(back, m);
    assert_eq!(back.to_bytes(), bytes);
    let go = |threads: usize, groups: Groups| -> Vec<f32> {
        let cfg = TaskConfig {
            worlds: 4,
            threads,
            extra: Extra { window: m.sensed.sensor.window(), ..Extra::default() },
            ..TaskConfig::default()
        };
        let mut env = TaskEnv::new(cfg);
        let mut d = MappedDriver::new(m.clone(), threads);
        d.config.groups = groups;
        let mut acts = vec![0.0f32; env.len() * ACTIONS];
        let mut all = vec![];
        for _ in 0..120 {
            d.act(&env, &mut acts);
            all.extend_from_slice(&acts);
            env.step(&acts);
        }
        all
    };
    let a = go(1, Groups::Size(10));
    assert_eq!(a, go(4, Groups::Size(10)));
    assert_ne!(a, go(1, Groups::Size(1)), "the map must reach the actor");
}

/// The checksums of the maps as they were when the results of phase 5 were made: a change of the
/// map that alters them also alters those results.
#[test]
fn the_maps_of_phase_5_are_reproduced_bit_for_bit() {
    let mut w = vec![0.0f32; HIND_IN];
    for (k, v) in w.iter_mut().enumerate() {
        *v = ((k * 7919 % 101) as f32 / 101.0 - 0.5) * 0.4;
    }
    let hind = Hindsight {
        situation: None,
        net: Policy {
            obs: HIND_IN,
            activation: Activation::Tanh,
            mean: vec![0.0; HIND_IN],
            std: vec![1.0; HIND_IN],
            normalise: false,
            layers: vec![Layer { inputs: HIND_IN, outputs: 1, weights: w, bias: vec![1.0] }],
        },
    };
    let params = MapParams::parse("tau=60,sigma=0.25,gain=1.5,clip=5,prior=0.12,info0=3").unwrap();
    let cfg = TaskConfig { worlds: 4, threads: 1, ..TaskConfig::default() };
    let mut env = TaskEnv::new(cfg);
    let mut maps = SharedMaps::new(
        MapConfig { params, groups: Groups::Size(10), ..MapConfig::default() },
        hind,
        1,
    );
    let acts = vec![0.3f32; env.len() * ACTIONS];
    maps.update(&env);
    for _ in 0..200 {
        env.step(&acts);
        maps.update(&env);
    }
    let sums: Vec<u64> = maps.worlds.iter().map(|w| w.checksum()).collect();
    assert_eq!(sums, PINNED);
}
const PINNED: [u64; 4] =
    [6124344807389137562, 3762373802895441853, 18411700287496122926, 10317598177169259256];

#[test]
fn a_driver_g_file_roundtrips_and_drives_the_same_with_any_threads() {
    use gripmap_task::announce::{ANNOUNCE_FEATURES, AnnounceConfig, Share};
    use gripmap_task::model::{MappedDriver, Model, SENSOR_FEATURES};
    let mut m = mapped_policy();
    let n = OBS + SENSOR_FEATURES + MAP_FEATURES + ANNOUNCE_FEATURES;
    m.sensed.actor = Policy {
        obs: n,
        activation: Activation::Tanh,
        mean: vec![0.0; n],
        std: vec![1.0; n],
        normalise: false,
        layers: vec![
            Layer {
                inputs: n,
                outputs: 6,
                weights: (0..n * 6).map(|j| ((j * 13 % 29) as f32 - 14.0) * 0.02).collect(),
                bias: vec![0.0; 6],
            },
            Layer {
                inputs: 6,
                outputs: 2,
                weights: (0..12).map(|j| (j as f32 - 6.0) * 0.1).collect(),
                bias: vec![0.0; 2],
            },
        ],
    };
    m.announce = Some(AnnounceConfig { tau: 77.0, ..AnnounceConfig::default() });
    let bytes = m.to_bytes();
    let Model::Mapped(back) = Model::from_bytes(&bytes).unwrap() else { panic!("kind") };
    assert_eq!(back, m);
    // the file of an E driver has no announcement in its header
    let e = mapped_policy();
    assert!(!String::from_utf8_lossy(&e.to_bytes()[..200]).contains("announce"));
    let go = |threads: usize, share: f32| -> Vec<f32> {
        let cfg = TaskConfig {
            worlds: 4,
            threads,
            extra: Extra { window: m.sensed.sensor.window(), ..Extra::default() },
            ..TaskConfig::default()
        };
        let mut env = TaskEnv::new(cfg);
        let mut d = MappedDriver::new(m.clone(), threads);
        d.announce = Some(AnnounceConfig { share: Share::Fixed(share), ..d.announce.unwrap() });
        let mut acts = vec![0.0f32; env.len() * ACTIONS];
        let mut all = vec![];
        for _ in 0..120 {
            d.act(&env, &mut acts);
            all.extend_from_slice(&acts);
            env.step(&acts);
        }
        all
    };
    let a = go(1, 1.0);
    assert_eq!(a, go(4, 1.0));
    assert_ne!(a, go(1, 0.0), "announcements must reach the actor");
}
