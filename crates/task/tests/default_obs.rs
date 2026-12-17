#![allow(clippy::needless_range_loop)]
//! The default observation and the "Ahead" observation (true grip ahead) must stay bit for bit
//! what they were before the observation options were added (phase 4). The checksums were
//! taken from the code before the change.

use gripmap_task::*;

struct Fnv(u64);
impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for x in b {
            self.0 = (self.0 ^ *x as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn f32s(&mut self, v: &[f32]) {
        for x in v {
            self.bytes(&x.to_bits().to_le_bytes());
        }
    }
}

fn checksum(known: bool) -> u64 {
    let cfg = TaskConfig {
        worlds: 2,
        robots_per_world: 5,
        split: gripmap_sim::variety::Split::Test,
        base_seed: 3,
        grip_known: known,
        ..TaskConfig::default()
    };
    let mut env = TaskEnv::new(cfg);
    let mut h = Fnv::new();
    let mut lcg = 0x1234_5678_9abc_def0u64;
    let mut act = vec![0.0f32; env.len() * ACTIONS];
    h.f32s(env.obs());
    for step in 0..400 {
        for a in act.iter_mut() {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((lcg >> 40) as f32) / (1u64 << 24) as f32;
            // Mostly fast, so that trips end and incidents happen.
            *a = if step % 2 == 0 { 2.0 * u - 1.0 } else { 0.6 + 0.4 * u };
        }
        env.step(&act);
        h.f32s(env.obs());
        h.f32s(env.privileged());
        h.f32s(env.rewards());
        for i in 0..env.len() {
            if env.done()[i] {
                h.f32s(env.final_obs(i));
                h.f32s(env.final_privileged(i));
            }
        }
        for t in env.trips() {
            h.f32s(&[t.time, t.progress, t.ret, t.max_error, t.end_speed]);
            h.bytes(&[t.incident as u8, t.crossed_slick as u8]);
        }
    }
    h.0
}

#[test]
fn default_and_ahead_observations_are_unchanged() {
    assert_eq!(checksum(false), 0xe7f1eef1611de7e3, "default");
    assert_eq!(checksum(true), 0x8be8112e710b61d1, "ahead");
}

/// The options only append values: the base row, the rewards and the trips are the same as
/// without them; the extra values are what they say.
#[test]
fn extra_options_append_without_changing_the_rest() {
    let base = TaskConfig {
        worlds: 2,
        robots_per_world: 5,
        split: gripmap_sim::variety::Split::Test,
        base_seed: 3,
        ..TaskConfig::default()
    };
    let extra = Extra { here: true, robot: true, window: 4, ..Extra::default() };
    let mut a = TaskEnv::new(base.clone());
    let mut b = TaskEnv::new(TaskConfig { extra, ..base });
    assert_eq!((a.obs_size(), b.obs_size()), (OBS, OBS + 1 + 4 + 4 * 13));
    assert!(a.fresh().iter().all(|&f| f) && b.fresh().iter().all(|&f| f));
    let w = b.obs_size();
    let mut lcg = 99u64;
    let mut act = vec![0.0f32; a.len() * ACTIONS];
    let mut rows: Vec<Vec<Vec<f32>>> = vec![vec![]; a.len()];
    let (mut checked_window, mut saw_fresh_after_incident, mut saw_done_without_fresh) =
        (0, false, false);
    for _ in 0..600 {
        for (k, x) in act.iter_mut().enumerate() {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((lcg >> 40) as f32) / (1u64 << 24) as f32;
            // Half of the robots fast (incidents), half slow (clean trips).
            *x = if k % 2 == 1 {
                0.0
            } else if (k / 2) % 2 == 0 {
                0.5 + 0.5 * u
            } else {
                -0.4 + 0.2 * u
            };
        }
        for i in 0..a.len() {
            rows[i].push(b.obs()[i * w..(i + 1) * w].to_vec());
        }
        a.step(&act);
        b.step(&act);
        assert_eq!(a.rewards(), b.rewards());
        assert_eq!(a.done(), b.done());
        for i in 0..a.len() {
            assert_eq!(a.obs()[i * OBS..(i + 1) * OBS], b.obs()[i * w..i * w + OBS]);
            let row = &b.obs()[i * w..(i + 1) * w];
            let t = b.truth(i);
            assert!((row[OBS] - (2.0 * t.grip_soft - 1.0).clamp(-1.0, 1.0)).abs() < 1e-6);
            assert_eq!(row[OBS + 1], t.tyre_dry);
            assert_eq!(row[OBS + 2], t.tyre_wet);
            assert!((row[OBS + 3] - t.payload / 40.0).abs() < 1e-6);
            assert!((row[OBS + 4] - t.delay_steps as f32 / 100.0).abs() < 1e-6);
            // The window holds the base readings of the last 4 observations, oldest first,
            // and zeros after the robot was replaced.
            if b.fresh()[i] {
                saw_fresh_after_incident = true;
                assert!(row[OBS + 5..].iter().all(|&x| x == 0.0));
                rows[i].clear();
            } else {
                let past = &rows[i];
                let n = past.len();
                for j in 0..4 {
                    let want = if n >= 4 - j { Some(&past[n - (4 - j)]) } else { None };
                    let got = &row[OBS + 5 + j * 13..OBS + 5 + (j + 1) * 13];
                    match want {
                        Some(r) => {
                            assert_eq!(got, &r[o::MOTION..o::MOTION + 13]);
                            checked_window += 1;
                        }
                        None => assert!(got.iter().all(|&x| x == 0.0)),
                    }
                }
                if b.done()[i] {
                    saw_done_without_fresh = true;
                }
            }
        }
    }
    assert!(checked_window > 1000, "{checked_window}");
    assert!(saw_fresh_after_incident, "no incident");
    assert!(saw_done_without_fresh, "no clean finish");
}

/// Measurement noise only changes the readings of currents and wheel speeds (and not the
/// physics), with the size that was asked for.
#[test]
fn measurement_noise_has_the_requested_size() {
    let base = TaskConfig {
        worlds: 2,
        robots_per_world: 5,
        split: gripmap_sim::variety::Split::Test,
        base_seed: 3,
        ..TaskConfig::default()
    };
    let extra = Extra { current_noise: 0.2, wheel_noise: 0.01, ..Extra::default() };
    let mut a = TaskEnv::new(base.clone());
    let mut b = TaskEnv::new(TaskConfig { extra, ..base });
    let act = vec![0.2f32; a.len() * ACTIONS];
    let (mut dc, mut dw, mut n) = (0.0f64, 0.0f64, 0.0f64);
    for _ in 0..60 {
        a.step(&act);
        b.step(&act);
        assert_eq!(a.rewards(), b.rewards());
        for i in 0..a.len() {
            for k in 0..4 {
                let (x, y) = (a.obs()[i * OBS + o::CURRENT + k], b.obs()[i * OBS + o::CURRENT + k]);
                dc += ((x - y) as f64).powi(2);
                let (x, y) = (a.obs()[i * OBS + o::WHEELS + k], b.obs()[i * OBS + o::WHEELS + k]);
                dw += (((x - y) / x.abs().max(0.05)) as f64).powi(2);
                n += 1.0;
            }
        }
    }
    assert!(((dc / n).sqrt() * 10.0 - 0.2).abs() < 0.03, "{}", (dc / n).sqrt() * 10.0);
    assert!((dw / n).sqrt() < 0.03 && (dw / n).sqrt() > 0.005, "{}", (dw / n).sqrt());
}
