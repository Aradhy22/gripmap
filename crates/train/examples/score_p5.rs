//! Phase 5 scoring: validation curve and chosen setting, test scores per world (for paired
//! differences), speeds at equal incidents, for every driver given as NAME=FILE[:options].
//!
//!     score_p5 [--val-trips N] [--test-trips N] [--threads T] [--out DIR] [--equal 0.01,0.015]
//!              [--settle S] NAME=FILE[:opt,opt,...] ...
//!
//! FILE is a policy file (any kind: C, D, F with the option `known`, E / E* ("mapped")), or
//! `rules` (`NAME=rules:A` or `rules:F0`). Options: `known` (grip ahead, for F); `gN` sharing
//! groups of N robots (E; N = 1 is E-own); `posX` position error of the reports in m; `lossX`
//! share of reports lost; `delayX` the delay of every report in s; `bad+` / `bad-` the first
//! robot of every group always says slippery / dry; `cX` fixed caution c (no validation curve,
//! used for the robustness runs, with the setting of the clean run); `noeq` no equal-incident
//! runs; `val` the numbers on validation worlds only. Driver G (phase 6): `shareX` announced
//! share, `anposX` position error of the announcements (m), `anfalseX` share of false
//! announcements. `--first-world N`: first test world (default 100 000; 200 000 for the fresh worlds).
//!
//! Writes `DIR/NAME.tsv`: header lines with the setting and summary, then one row per world and
//! tag (`chosen`, `eq0.01`, ...): trips, sum of speeds, incidents, and the same for trips that
//! ended after `--settle` seconds of the run.
use gripmap_task::model::{MappedDriver, Model};
use gripmap_task::policy::PolicyFamily;
use gripmap_task::rules::{A_PARAMS, A_PLUS_GRIP, A_PLUS_PARAMS, F0_PARAMS, MapRules, Params};
use gripmap_task::score::*;
use gripmap_task::shared_map::{Dirt, Groups};
use gripmap_task::*;
use std::io::Write;

struct Mapped {
    name: String,
    policy: gripmap_task::model::MappedPolicy,
    groups: Option<usize>,
    dirt: Dirt,
    /// Driver G: announced share, position error and share of false announcements.
    ann: (Option<f32>, Option<f32>, Option<f32>),
    threads: usize,
}

impl Family for Mapped {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn driver(&self, _knob: f32) -> Box<dyn Driver> {
        let mut d = MappedDriver::new(self.policy.clone(), self.threads);
        if let Some(g) = self.groups {
            d.config.groups = Groups::Size(g);
        }
        d.config.dirt = self.dirt;
        if let Some(a) = d.announce.as_mut() {
            if let Some(x) = self.ann.0 {
                a.share = gripmap_task::announce::Share::Fixed(x);
            }
            if let Some(x) = self.ann.1 {
                a.pos_sigma = x;
            }
            if let Some(x) = self.ann.2 {
                a.false_share = x;
            }
        }
        Box::new(d)
    }
    fn caution(&self, knob: f32) -> Option<f32> {
        Some(1.0 - knob)
    }
    fn grip_known(&self) -> bool {
        false
    }
    fn extra(&self) -> Extra {
        Extra { window: self.policy.sensed.sensor.window(), ..Extra::default() }
    }
    fn knob_range(&self) -> (f32, f32) {
        (0.0, 1.0)
    }
    fn log_knob(&self) -> bool {
        false
    }
}

/// A+: rules with the shared map (the map and the hindsight sensor from `--hind`, `--map`).
struct APlus {
    hind: gripmap_task::shared_map::Hindsight,
    map: gripmap_task::shared_map::MapParams,
    groups: usize,
    dirt: Dirt,
}

impl Family for APlus {
    fn name(&self) -> String {
        "A+".into()
    }
    fn driver(&self, knob: f32) -> Box<dyn Driver> {
        let cfg = gripmap_task::shared_map::MapConfig {
            params: self.map,
            dirt: self.dirt,
            groups: Groups::Size(self.groups),
            ..Default::default()
        };
        Box::new(MapRules::new(
            Params { a_corner: knob, ..A_PLUS_PARAMS },
            A_PLUS_GRIP,
            gripmap_task::shared_map::SharedMaps::new(cfg, self.hind.clone(), 1),
        ))
    }
    fn grip_known(&self) -> bool {
        false
    }
    fn knob_range(&self) -> (f32, f32) {
        (0.08, 40.0)
    }
}

/// `score::run` that also gives the time (s) at which each trip ended.
fn run_timed(
    cfg: &TaskConfig,
    driver: &mut dyn Driver,
    caution: Option<f32>,
    min_trips: usize,
) -> Vec<(Trip, f32)> {
    let mut env = TaskEnv::new(cfg.clone());
    env.set_caution(caution);
    let mut actions = vec![0.0f32; env.len() * ACTIONS];
    let mut trips = Vec::with_capacity(min_trips + env.len());
    while trips.len() < min_trips {
        driver.act(&env, &mut actions);
        env.step(&actions);
        let t = env.time() as f32;
        trips.extend(env.trips().iter().map(|x| (*x, t)));
    }
    trips
}

fn main() {
    let (mut val_trips, mut test_trips, mut threads) = (10_000usize, 20_000usize, 12usize);
    let mut out = "runs/phase5/scores".to_string();
    let mut equal: Vec<f32> = vec![0.01];
    let mut settle = 200.0f32;
    let mut first_world = gripmap_task::TEST_FIRST;
    let mut specs = vec![];
    let mut hind_path = "models/hindsight_sensor.bin".to_string();
    let mut map_text = std::fs::read_to_string("models/map_params.txt").unwrap_or_default();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < a.len() {
        match a[i].as_str() {
            "--val-trips" => (val_trips, i) = (a[i + 1].parse().unwrap(), i + 1),
            "--test-trips" => (test_trips, i) = (a[i + 1].parse().unwrap(), i + 1),
            "--threads" => (threads, i) = (a[i + 1].parse().unwrap(), i + 1),
            "--out" => (out, i) = (a[i + 1].clone(), i + 1),
            "--hind" => (hind_path, i) = (a[i + 1].clone(), i + 1),
            "--map" => (map_text, i) = (a[i + 1].clone(), i + 1),
            "--first-world" => (first_world, i) = (a[i + 1].parse().unwrap(), i + 1),
            "--settle" => (settle, i) = (a[i + 1].parse().unwrap(), i + 1),
            "--equal" => {
                equal = a[i + 1].split(',').map(|x| x.parse().unwrap()).collect();
                i += 1;
            }
            s => specs.push(s.to_string()),
        }
        i += 1;
    }
    std::fs::create_dir_all(&out).unwrap();
    let mut validation = TaskConfig::validation(64, 10);
    validation.threads = threads;
    let mut test_cfg = TaskConfig::test(64, 10);
    test_cfg.threads = threads;
    test_cfg.first_world = first_world;
    for spec in specs {
        let (name, rest) = spec.split_once('=').expect("NAME=FILE[:options]");
        let (file, opts) = rest.split_once(':').unwrap_or((rest, ""));
        let (file, opts) =
            if file == "rules" { (format!("rules:{opts}"), "") } else { (file.to_string(), opts) };
        let opts: Vec<&str> = opts.split(',').filter(|s| !s.is_empty()).collect();
        let has = |k: &str| opts.contains(&k);
        let val = |k: &str| -> Option<f32> {
            opts.iter().find_map(|o| o.strip_prefix(k).and_then(|v| v.parse::<f32>().ok()))
        };
        let mut dirt = Dirt::default();
        if let Some(x) = val("pos") {
            dirt.pos_sigma = x;
        }
        if let Some(x) = val("loss") {
            dirt.loss = x;
        }
        if let Some(x) = val("delay") {
            dirt.delay = (x, x);
        }
        if has("bad+") {
            dirt.bad = Some(6.0);
        }
        if has("bad-") {
            dirt.bad = Some(-6.0);
        }
        let fam: Box<dyn Family> = if file == "rules:A+" {
            let (hind, base) = gripmap_task::shared_map::Hindsight::load(&hind_path).unwrap();
            let mut map = gripmap_task::shared_map::MapParams::parse(&map_text).unwrap();
            map.base = base;
            Box::new(APlus { hind, map, groups: val("g").map_or(10, |g| g as usize), dirt })
        } else if let Some(r) = file.strip_prefix("rules:") {
            Box::new(RuleFamily {
                params: if r == "F0" { F0_PARAMS } else { A_PARAMS },
                seeing: r == "F0",
            })
        } else {
            match Model::load(&file).unwrap_or_else(|e| panic!("{file}: {e}")) {
                Model::Mapped(m) => Box::new(Mapped {
                    name: name.into(),
                    policy: m,
                    groups: val("g").map(|g| g as usize),
                    dirt,
                    ann: (val("share"), val("anpos"), val("anfalse")),
                    threads,
                }),
                other => Box::new(PolicyFamily {
                    name: name.into(),
                    policy: other,
                    grip_known: has("known"),
                    extra: Extra::default(),
                    threads,
                }),
            }
        };
        let fam = fam.as_ref();
        let t0 = std::time::Instant::now();
        let mut report = String::new();
        let (knob, bracketed) = if let Some(c) = val("c") {
            (1.0 - c, true)
        } else {
            let (points, knob, ok) = find_setting(fam, &validation, val_trips);
            report += &format!("# validation curve of {name} (c, speed, incidents):\n");
            for p in &points {
                report += &format!(
                    "#   c={:.3} {:.3} {:.2}%\n",
                    1.0 - p.knob,
                    p.summary.speed,
                    100.0 * p.summary.incidents
                );
            }
            let (_, s1, _) = interpolate(fam, &points);
            report += &format!("# validation speed at 1%: {s1:.4}\n");
            (knob, ok)
        };
        report += &format!("# {name}: setting c={:.3} bracketed={bracketed}\n", 1.0 - knob);
        let mut rows = String::new();
        let mut tags: Vec<(String, f32)> = vec![("chosen".into(), knob)];
        if !has("noeq") && !has("val") {
            for &t in &equal {
                let (speed, k, inc) = speed_at_equal(fam, &test_cfg, t, test_trips / 2);
                report += &format!(
                    "# equal {:.1}%: speed {speed:.4} c={:.3} (incidents there {:.2}%)\n",
                    100.0 * t,
                    1.0 - k,
                    100.0 * inc
                );
                tags.push((format!("eq{t}"), k));
            }
        }
        if has("val") {
            tags.clear();
        }
        for (tag, k) in &tags {
            let mut cfg = test_cfg.clone();
            let mut driver = {
                cfg.grip_known = fam.grip_known();
                cfg.extra = fam.extra();
                fam.driver(*k)
            };
            let trips = run_timed(&cfg, driver.as_mut(), fam.caution(*k), test_trips);
            let all: Vec<Trip> = trips.iter().map(|x| x.0).collect();
            let s = summarize(&all);
            let (sci, ici) = bootstrap(&all, 1000, 7);
            report += &format!(
                "# {tag} (c={:.3}): trips {} speed {:.4} [{:.4},{:.4}] incidents {:.3}% [{:.2},{:.2}]\n",
                1.0 - k,
                all.len(),
                s.speed,
                sci.0,
                sci.1,
                100.0 * s.incidents,
                100.0 * ici.0,
                100.0 * ici.1
            );
            let late: Vec<Trip> = trips.iter().filter(|x| x.1 >= settle).map(|x| x.0).collect();
            let s2 = summarize(&late);
            report += &format!(
                "#   settled (trips ending after {settle} s): trips {} speed {:.4} incidents {:.3}%\n",
                late.len(),
                s2.speed,
                100.0 * s2.incidents
            );
            let worlds = test_cfg.worlds;
            let mut acc = vec![[0.0f64; 6]; worlds];
            for (t, time) in &trips {
                let w = t.world;
                let inc = (t.incident != Incident::None) as u8 as f64;
                acc[w][0] += 1.0;
                acc[w][1] += t.speed() as f64;
                acc[w][2] += inc;
                if *time >= settle {
                    acc[w][3] += 1.0;
                    acc[w][4] += t.speed() as f64;
                    acc[w][5] += inc;
                }
            }
            for (w, r) in acc.iter().enumerate() {
                rows += &format!(
                    "{tag}\t{w}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                    r[0], r[1], r[2], r[3], r[4], r[5]
                );
            }
        }
        report += &format!("# [{:.0?}]\n", t0.elapsed());
        let mut f = std::fs::File::create(format!("{out}/{name}.tsv")).unwrap();
        f.write_all(report.as_bytes()).unwrap();
        f.write_all(rows.as_bytes()).unwrap();
        print!("{report}");
    }
}
