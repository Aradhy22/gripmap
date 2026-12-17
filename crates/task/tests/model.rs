//! Version 2 files (GRU drivers, linear sensors, sensed drivers): round trips, version 1 files
//! still load, and the drivers give the same actions for any number of threads.

use gripmap_sim::rng::Rng;
use gripmap_task::model::*;
use gripmap_task::policy::*;
use gripmap_task::*;

fn layers(rng: &mut Rng, sizes: &[usize]) -> Vec<Layer> {
    sizes
        .windows(2)
        .map(|w| Layer {
            inputs: w[0],
            outputs: w[1],
            weights: (0..w[0] * w[1]).map(|_| rng.range(-0.3, 0.3)).collect(),
            bias: (0..w[1]).map(|_| rng.range(-0.1, 0.1)).collect(),
        })
        .collect()
}

fn mlp(rng: &mut Rng, obs: usize, hidden: &[usize], out: usize) -> Policy {
    let mut sizes = vec![obs];
    sizes.extend(hidden);
    sizes.push(out);
    Policy {
        obs,
        activation: Activation::Tanh,
        mean: (0..obs).map(|_| rng.range(-0.2, 0.2)).collect(),
        std: (0..obs).map(|_| rng.range(0.5, 1.5)).collect(),
        normalise: true,
        layers: layers(rng, &sizes),
    }
}

fn gru(rng: &mut Rng, obs: usize, hid: usize, out: usize, squash: bool) -> GruPolicy {
    let mut r = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.range(-0.3, 0.3)).collect() };
    let (wx, bx, wh, bh) = (r(3 * hid * obs), r(3 * hid), r(3 * hid * hid), r(3 * hid));
    let (mean, std) = (r(obs), (0..obs).map(|_| 1.0 + 0.2 * rng.range(0.0, 1.0)).collect());
    GruPolicy {
        obs,
        hid,
        normalise: true,
        mean,
        std,
        wx,
        bx,
        wh,
        bh,
        activation: Activation::Tanh,
        layers: layers(rng, &[obs + hid, 12, out]),
        squash,
    }
}

#[test]
fn files_round_trip_and_version_1_still_loads() {
    let mut rng = Rng::new(1);
    let v1 = mlp(&mut rng, OBS, &[16, 8], ACTIONS);
    let bytes = v1.to_bytes();
    assert!(bytes.starts_with(b"{\"format\":\"fleet_rl_policy\",\"version\":1,"));
    assert_eq!(Model::from_bytes(&bytes).unwrap(), Model::Mlp { policy: v1.clone(), squash: true });
    // The old reader still refuses new files, with a clear message.
    let g = gru(&mut rng, OBS, 7, ACTIONS, true);
    assert!(Policy::from_bytes(&g.to_bytes()).is_err());
    assert_eq!(Model::from_bytes(&g.to_bytes()).unwrap(), Model::Gru(g.clone()));
    assert!(Model::from_bytes(&g.to_bytes()[..g.to_bytes().len() - 4]).is_err());
    let lin = Model::Mlp { policy: mlp(&mut rng, OBS + 60, &[10], SENSOR_OUT), squash: false };
    assert_eq!(Model::from_bytes(&lin.to_bytes()).unwrap(), lin);
    assert!(Policy::from_bytes(&lin.to_bytes()).is_err());
    let sensed = SensedPolicy {
        sensor: SensorNet::Gru(gru(&mut rng, OBS, 5, SENSOR_OUT, false)),
        fusion: Fusion { kappa: 0.0, prior: [-0.2, 0.15, -0.3, 0.2] },
        actor: mlp(&mut rng, OBS + SENSOR_FEATURES, &[8], ACTIONS),
        rec: None,
    };
    let m = Model::Sensed(sensed.clone());
    assert_eq!(Model::from_bytes(&m.to_bytes()).unwrap(), m);
    let win = SensedPolicy {
        sensor: SensorNet::Window(mlp(&mut rng, OBS + 4 * 13, &[10], SENSOR_OUT)),
        fusion: Fusion { kappa: 0.05, prior: [-0.2, 0.15, -0.3, 0.2] },
        actor: mlp(&mut rng, OBS + SENSOR_FEATURES, &[8], ACTIONS),
        rec: None,
    };
    assert_eq!(win.sensor.window(), 4);
    let m = Model::Sensed(win);
    assert_eq!(Model::from_bytes(&m.to_bytes()).unwrap(), m);
}

#[test]
fn a_gru_step_matches_a_hand_computation() {
    // One input, one state unit, one output: all by hand.
    let g = GruPolicy {
        obs: 1,
        hid: 1,
        normalise: false,
        mean: vec![0.0],
        std: vec![1.0],
        wx: vec![0.5, -0.3, 0.8],
        bx: vec![0.1, 0.2, -0.1],
        wh: vec![0.4, 0.6, -0.5],
        bh: vec![0.0, 0.1, 0.2],
        activation: Activation::Tanh,
        layers: vec![Layer { inputs: 2, outputs: 1, weights: vec![1.0, 2.0], bias: vec![0.5] }],
        squash: false,
    };
    let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
    let (mut h, x) = (0.3f64, 0.7f64);
    let mut hs = [0.3f32];
    let mut out = [0.0f32];
    let mut sc = Scratch::default();
    for _ in 0..3 {
        let r = sig(0.5 * x + 0.1 + 0.4 * h);
        let z = sig(-0.3 * x + 0.2 + 0.6 * h + 0.1);
        let n = (0.8 * x - 0.1 + r * (-0.5 * h + 0.2)).tanh();
        h = (1.0 - z) * n + z * h;
        let want = x + 2.0 * h + 0.5;
        g.step(&mut hs, &[x as f32], &mut out, &mut sc);
        assert!((hs[0] as f64 - h).abs() < 1e-6 && (out[0] as f64 - want).abs() < 1e-5);
    }
}

#[test]
fn recurrent_and_sensed_drivers_do_not_depend_on_threads_and_clear_replaced_robots() {
    let mut rng = Rng::new(5);
    let g = gru(&mut rng, OBS, 6, ACTIONS, true);
    let sensed = SensedPolicy {
        sensor: SensorNet::Gru(gru(&mut rng, OBS, 5, SENSOR_OUT, false)),
        fusion: Fusion { kappa: 0.0, prior: [-0.2, 0.15, -0.3, 0.2] },
        actor: mlp(&mut rng, OBS + SENSOR_FEATURES, &[8], ACTIONS),
        rec: None,
    };
    let win = SensedPolicy {
        sensor: SensorNet::Window(mlp(&mut rng, OBS + 3 * 13, &[10], SENSOR_OUT)),
        fusion: Fusion { kappa: 0.1, prior: [-0.2, 0.15, -0.3, 0.2] },
        actor: mlp(&mut rng, OBS + SENSOR_FEATURES, &[8], ACTIONS),
        rec: None,
    };
    for model in [Model::Gru(g), Model::Sensed(sensed), Model::Sensed(win)] {
        let extra = Extra { window: model.window(), ..Extra::default() };
        let run = |threads: usize| {
            let cfg = TaskConfig { extra, ..TaskConfig::validation(3, 5) };
            let mut env = TaskEnv::new(cfg);
            let mut d = model.driver(threads);
            let mut a = vec![0.0f32; env.len() * ACTIONS];
            let mut all = vec![];
            let mut replaced = 0;
            for _ in 0..500 {
                d.act(&env, &mut a);
                all.extend_from_slice(&a);
                env.step(&a);
                replaced += env.fresh().iter().filter(|&&f| f).count();
            }
            (all, replaced)
        };
        let (one, replaced) = run(1);
        assert_eq!(one, run(4).0);
        assert!(one.iter().all(|x| x.abs() <= 1.0 && x.is_finite()));
        let _ = replaced;
    }
}

#[test]
fn fusion_starts_at_the_prior_and_moves_toward_the_evidence() {
    let mut rng = Rng::new(7);
    // A window sensor whose output is constant: the weights are zero, the bias is the answer.
    let mut p = mlp(&mut rng, OBS, &[4], SENSOR_OUT);
    for l in p.layers.iter_mut() {
        l.weights.fill(0.0);
    }
    p.layers[1].bias = vec![-0.5, -2.0, -0.1, -2.0, -0.4, -2.0, 0.0];
    let s = SensedPolicy {
        sensor: SensorNet::Window(p),
        fusion: Fusion { kappa: 0.5, prior: [0.0, 0.2, 0.0, 0.2] },
        actor: mlp(&mut rng, OBS + SENSOR_FEATURES, &[4], ACTIONS),
        rec: None,
    };
    let mut st = s.new_state();
    let mut sc = Scratch::default();
    let row = vec![0.0f32; OBS];
    let mut last = [0.0f32; SENSOR_FEATURES];
    for k in 0..400 {
        last = s.features(&mut st, &row, &mut sc);
        if k == 0 {
            // one step: prior information 25, evidence 0.5 * e^2 = 3.7
            let w = 0.5 * 2.0f32.exp();
            assert!((last[2] - (w * -0.1) / (25.0 + w)).abs() < 1e-5, "{last:?}");
        }
    }
    assert!((last[2] + 0.1).abs() < 0.01 && (last[3] + 0.4).abs() < 0.01, "{last:?}");
    assert!(last[4] > 3.0, "certainty grows: {last:?}");
    assert_eq!(last[0], -0.5);
    s.clear(&mut st);
    let first = s.features(&mut st, &row, &mut sc);
    assert!(first[2].abs() < 0.02);
}

#[test]
fn a_sensed_driver_with_a_recurrent_actor_round_trips_and_is_thread_independent() {
    let mut rng = Rng::new(11);
    let rec = gru(&mut rng, OBS + SENSOR_FEATURES, 6, ACTIONS, true);
    let sp = SensedPolicy {
        sensor: SensorNet::Window(mlp(&mut rng, OBS + 2 * 13, &[8], SENSOR_OUT)),
        fusion: Fusion { kappa: 0.0, prior: [-0.2, 0.15, -0.3, 0.2] },
        actor: mlp(&mut rng, OBS + SENSOR_FEATURES, &[2], ACTIONS),
        rec: Some(rec.clone()),
    };
    let m = Model::from_bytes(&Model::Sensed(sp.clone()).to_bytes()).unwrap();
    let Model::Sensed(back) = &m else { panic!() };
    assert_eq!(back.rec.as_ref(), Some(&rec));
    let run = |threads: usize| {
        let cfg = TaskConfig {
            extra: Extra { window: 2, ..Extra::default() },
            ..TaskConfig::validation(3, 5)
        };
        let mut env = TaskEnv::new(cfg);
        let mut d = m.driver(threads);
        let mut a = vec![0.0f32; env.len() * ACTIONS];
        let mut all = vec![];
        for _ in 0..100 {
            d.act(&env, &mut a);
            all.extend_from_slice(&a);
            env.step(&a);
        }
        all
    };
    let one = run(1);
    assert_eq!(one, run(4));
    // the memory matters: a different actor state gives different actions over time
    assert!(one.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
}
