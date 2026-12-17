//! Drivers E and E*: what the learner sees (`MappedVec`) and what the exported driver computes
//! when scoring (`MappedDriver`) are the same, through replaced robots, for shared maps, for
//! maps of single robots and for the oracle map.

use gripmap_task::model::*;
use gripmap_task::policy::{Activation, Layer, Policy};
use gripmap_task::shared_map::*;
use gripmap_task::{ACTIONS, Extra, OBS, TaskConfig, TaskEnv};
use gripmap_train::env::VecEnv;
use gripmap_train::mapped_env::{MappedVec, W};
use gripmap_train::rng::Rng;
use gripmap_train::sensed_env::SensedVec;
use gripmap_train::task_env::TaskVec;
use std::cell::RefCell;

#[test]
fn mapped_training_environment_matches_the_exported_driver() {
    let rng = RefCell::new(Rng::new(5));
    let layer = |i: usize, o: usize, s: f32| Layer {
        inputs: i,
        outputs: o,
        weights: (0..i * o).map(|_| rng.borrow_mut().range(-s, s)).collect(),
        bias: (0..o).map(|_| rng.borrow_mut().range(-0.1, 0.1)).collect(),
    };
    let mlp = |obs: usize, hidden: usize, out: usize, s: f32| Policy {
        obs,
        activation: Activation::Tanh,
        mean: vec![0.0; obs],
        std: vec![1.0; obs],
        normalise: false,
        layers: vec![layer(obs, hidden, s), layer(hidden, out, s)],
    };
    use gripmap_task::announce::{ANNOUNCE_FEATURES, AnnounceConfig, Share};
    let g = Some(AnnounceConfig { share: Share::Random, tau: 90.0, ..AnnounceConfig::default() });
    for (mode, groups, announce) in [
        (Mode::Reports, Groups::Size(5), None),
        (Mode::Reports, Groups::Random, None),
        (Mode::Oracle, Groups::Size(10), None),
        (Mode::Reports, Groups::Random, g),
    ] {
        let width = W + announce.map_or(0, |_| ANNOUNCE_FEATURES);
        let sensed = SensedPolicy {
            sensor: SensorNet::Window(mlp(OBS + 3 * 13, 10, SENSOR_OUT, 0.2)),
            fusion: gripmap_task::model::Fusion { kappa: 0.0, prior: [-0.2, 0.15, -0.3, 0.2] },
            actor: mlp(width, 12, ACTIONS, 0.2),
            rec: None,
        };
        let hind = Hindsight { net: mlp(HIND_IN, 8, 1, 0.05), situation: None };
        let cfg = MapConfig {
            params: MapParams { gain: 1.5, tau: 60.0, ..MapParams::default() },
            groups,
            mode,
            ..MapConfig::default()
        };
        let policy =
            MappedPolicy { sensed: sensed.clone(), hind: hind.clone(), map: cfg, announce };
        let window = sensed.sensor.window();
        let extra = Extra { window, ..Extra::default() };
        let mut learner = MappedVec::with_announce(
            SensedVec::new(TaskVec::for_driver_with("dsens", 30, 7, 1, extra).unwrap(), sensed),
            cfg,
            hind,
            1,
            announce,
        );
        let mut scoring = TaskEnv::new(TaskConfig {
            worlds: 3,
            robots_per_world: 10,
            base_seed: 7,
            extra,
            ..TaskConfig::default()
        });
        assert_eq!(learner.obs_size(), width);
        let mut driver = Model::Mapped(policy).driver(1);
        let mut acts = vec![0.0f32; 30 * ACTIONS];
        let (mut worst, mut replaced, mut map_seen, mut ann_seen) = (0.0f32, 0, 0.0f32, 0.0f32);
        for step in 0..260 {
            driver.act(&scoring, &mut acts);
            for i in 0..30 {
                let row = &learner.obs()[i * width..(i + 1) * width];
                let mut out = [0.0f32; 2];
                learner.inner.sensed.actor.act(row, &mut out, &mut [vec![], vec![]]);
                for k in 0..2 {
                    worst = worst.max((out[k] - acts[i * 2 + k]).abs());
                }
                ann_seen = ann_seen.max(row[W..].iter().fold(0.0f32, |m, x| m.max(*x)));
                map_seen = map_seen
                    .max(row[OBS + SENSOR_FEATURES..W].iter().fold(0.0f32, |m, x| m.max(x.abs())));
            }
            let drive: Vec<f32> = acts
                .iter()
                .enumerate()
                .map(|(k, a)| if step > 20 && k % 6 < 2 { 1.0 } else { *a })
                .collect();
            learner.step(&drive);
            scoring.step(&drive);
            replaced += scoring.fresh().iter().filter(|&&f| f).count();
        }
        assert!(worst < 1e-4, "{mode:?} {groups:?}: differ by {worst}");
        assert!(replaced > 0, "no robot was replaced");
        assert!(map_seen > 0.0);
        if announce.is_some() {
            assert!(ann_seen > 0.0, "nothing was announced to the actor");
        }
    }
}
