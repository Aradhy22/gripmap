#![allow(clippy::needless_range_loop)]
//! Record drives for the grip sensor (phase 4, step 2): C policies and rules A on worlds of one
//! split, every robot with its own fixed driver, the observation row and the truth at 10 Hz.
//!
//!     record_drives OUT.bin --split train|validation --robots N --steps T --seed S
//!
//! File: one JSON line, then `robots * steps` rows of `width` little-endian f32, robot by robot.
//! A row is the 68 base observation values, then the labels (see `LABELS`).
use fleet_task::model::Model;
use fleet_task::policy::{Policy, PolicyDriver};
use fleet_task::rules::{A_PARAMS, BlindRules, Params};
use fleet_task::*;
use std::io::Write;

const LABELS: &str =
    "grip_soft,wetness,tyre_dry,tyre_wet,grip_own,vx,vy,wz,fresh,driver,trip_start,incident";

struct Part {
    driver: Box<dyn Driver>,
    robots: Vec<bool>,
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let out = a[0].clone();
    let get = |k: &str, d: &str| -> String {
        a.iter().position(|x| x == k).map_or(d.to_string(), |p| a[p + 1].clone())
    };
    let split = get("--split", "train");
    let robots: usize = get("--robots", "1200").parse().unwrap();
    let steps: usize = get("--steps", "3000").parse().unwrap();
    let seed: u64 = get("--seed", "4242").parse().unwrap();
    let threads: usize = get("--threads", "16").parse().unwrap();
    let per = 10;
    let mut cfg = match split.as_str() {
        "train" => TaskConfig::default(),
        "validation" => TaskConfig::validation(0, per),
        other => panic!("split {other}"),
    };
    cfg.worlds = robots.div_ceil(per);
    cfg.robots_per_world = per;
    cfg.threads = threads;
    if split == "train" {
        cfg.base_seed = seed;
    }
    cfg.extra.current_noise = get("--cur-noise", "0").parse().unwrap();
    cfg.extra.wheel_noise = get("--wheel-noise", "0").parse().unwrap();
    // `--drivers d`: only the phase 4 drivers D1 to D3 (by robot index), at the caution
    // given by `--caution` (a number), or drawn for every trip (`--caution drawn`).
    let drivers = get("--drivers", "ca");
    let fixed: Option<f32> = match get("--caution", "drawn").as_str() {
        "drawn" => None,
        x => Some(x.parse().unwrap()),
    };
    let models = ["models/D1.policy", "models/D2.policy", "models/D3.policy"];
    if drivers == "d" {
        cfg.extra.window = Model::load(models[0]).unwrap().window();
    }
    let mut env = TaskEnv::new(cfg);
    env.set_caution(fixed);
    let n = env.len();
    let width_obs = env.obs_size();
    // Drivers by robot index: three C seeds (the caution is drawn for every trip) and rules
    // A at three corner allowances, twice each in turn so that every world has all of them.
    let names: Vec<&str> = if drivers == "d" {
        vec!["D1", "D2", "D3"]
    } else {
        vec!["C1", "C2", "C3", "A0.7", "A1.2", "A2.5", "C1", "C2"]
    };
    let mk = |k: usize| -> Box<dyn Driver> {
        if drivers == "d" {
            return Model::load(models[k]).unwrap().driver(threads);
        }
        match k {
            0 | 6 => pol("runs/phase3/c1.policy", threads),
            1 | 7 => pol("runs/phase3/c2.policy", threads),
            2 => pol("runs/phase3/c3.policy", threads),
            3 => Box::new(BlindRules::new(Params { a_corner: 0.7, ..A_PARAMS })),
            4 => Box::new(BlindRules::new(Params { a_corner: 1.2, ..A_PARAMS })),
            _ => Box::new(BlindRules::new(Params { a_corner: 2.5, ..A_PARAMS })),
        }
    };
    let mut parts: Vec<Part> = (0..names.len())
        .map(|k| Part { driver: mk(k), robots: (0..n).map(|i| i % names.len() == k).collect() })
        .collect();
    let width = OBS + LABELS.split(',').count();
    let mut data = vec![0.0f32; n * steps * width];
    let mut acts = vec![0.0f32; n * ACTIONS];
    let mut tmp = vec![0.0f32; n * ACTIONS];
    let mut start = vec![0.0f32; n];
    let mut incident = vec![0.0f32; n];
    let t0 = std::time::Instant::now();
    for t in 0..steps {
        for (i, (s, inc)) in start.iter_mut().zip(incident.iter_mut()).enumerate() {
            let tr = env.truth(i);
            let row = &mut data[(i * steps + t) * width..(i * steps + t + 1) * width];
            row[..OBS].copy_from_slice(&env.obs()[i * width_obs..i * width_obs + OBS]);
            let pv = &env.privileged()[i * PRIVILEGED..(i + 1) * PRIVILEGED];
            row[OBS..].copy_from_slice(&[
                tr.grip_soft,
                tr.wetness,
                tr.tyre_dry,
                tr.tyre_wet,
                tr.grip_own,
                pv[p::VELOCITY] * 1.5,
                pv[p::VELOCITY + 1],
                pv[p::VELOCITY + 2] * 2.0,
                env.fresh()[i] as u8 as f32,
                (i % names.len()) as f32,
                *s,
                *inc,
            ]);
        }
        if t + 1 == steps {
            break;
        }
        for p in parts.iter_mut() {
            p.driver.act(&env, &mut tmp);
            for i in 0..n {
                if p.robots[i] {
                    acts[2 * i..2 * i + 2].copy_from_slice(&tmp[2 * i..2 * i + 2]);
                }
            }
        }
        env.step(&acts);
        start.fill(0.0);
        incident.fill(0.0);
        for i in 0..n {
            start[i] = env.done()[i] as u8 as f32;
        }
        for tr in env.trips() {
            incident[tr.robot] = (tr.incident != Incident::None) as u8 as f32;
        }
    }
    eprintln!("recorded {n} robots x {steps} steps in {:.0?}", t0.elapsed());
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    writeln!(
        f,
        "{{\"format\":\"fleet_rl_drives\",\"robots\":{n},\"steps\":{steps},\"width\":{width},\"base\":{OBS},\"labels\":\"{LABELS}\",\"drivers\":\"{}\",\"split\":\"{split}\",\"seed\":{seed},\"cur_noise\":{},\"wheel_noise\":{}}}",
        names.join(","),
        env.config().extra.current_noise,
        env.config().extra.wheel_noise
    )
    .unwrap();
    for x in &data {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
}

fn pol(path: &str, threads: usize) -> Box<dyn Driver> {
    Box::new(PolicyDriver::new(Policy::load(path).unwrap(), threads))
}
