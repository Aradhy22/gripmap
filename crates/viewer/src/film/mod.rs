//! Film mode: offline rendering of the footage for the project video (docs/FILM.md).

pub mod blob;
pub mod camera;
pub mod person;
pub mod render;
pub mod shots;
pub mod stage;
pub mod track;

use std::path::PathBuf;

use gripmap_sim::TyreType;

use crate::layout::Layout;
use stage::{DriverKind, Plan, Run};

fn drivers() -> Vec<(&'static str, DriverKind)> {
    vec![
        ("const1.5", DriverKind::Constant(1.5)),
        ("A", DriverKind::A),
        ("C1", DriverKind::Policy { file: "C1.policy".into(), caution: 0.77, known: false }),
        ("D1", DriverKind::Policy { file: "D1.policy".into(), caution: 0.577, known: false }),
        ("F1", DriverKind::Policy { file: "F1.policy".into(), caution: 0.0, known: true }),
    ]
}

const FILM_USAGE: &str = "usage: gripmap-viewer --film NAME [--panels] [--out DIR] [--size W H] [--frames N] [--stills F1,F2,..]\n       gripmap-viewer --film-list | --film-probe";

/// The film command line. Returns the exit code if the arguments were a film command;
/// `film::render::run` itself never returns normally (the app ends the process).
pub fn cli(args: Vec<String>) -> Option<i32> {
    if args.iter().any(|a| a == "--film-probe") {
        probe();
        return Some(0);
    }
    if args.iter().any(|a| a == "--film-probe12") {
        probe12();
        return Some(0);
    }
    if args.iter().any(|a| a == "--film-list") {
        for c in shots::CLIPS {
            println!("{}\t{}", c.name, if c.panels { "panels" } else { "-" });
        }
        return Some(0);
    }
    if args.iter().any(|a| a == "--film-info") {
        for c in shots::CLIPS {
            println!("{}\t{}\t{}\t{}\t{}", c.name, c.shot, c.driver.label(), c.what, c.rate);
        }
        return Some(0);
    }
    let at = args.iter().position(|a| a == "--film")?;
    let fail = |m: &str| {
        eprintln!("{m}\n{FILM_USAGE}");
        Some(2)
    };
    let Some(name) = args.get(at + 1) else { return fail("--film needs the name of a clip") };
    let Some(clip) = shots::find(name) else { return fail(&format!("no clip called {name}")) };
    let mut cfg = render::FilmConfig {
        out: PathBuf::from("media/clips"),
        name: clip.name.to_string(),
        panels: false,
        size: (2560, 1440),
        limit_line: clip.limit,
        max_frames: None,
        stills: None,
        ss: render::SUPERSAMPLE,
        map_layer: clip.map,
        key: clip.key.then_some((clip.start_x, stage::START.1)),
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--film" => i += 1,
            "--panels" => {
                cfg.panels = true;
                cfg.name = format!("{}_panels", clip.name);
            }
            "--out" => {
                i += 1;
                let Some(d) = args.get(i) else { return fail("--out needs a directory") };
                cfg.out = PathBuf::from(d);
            }
            "--frames" => {
                i += 1;
                let Some(n) = args.get(i).and_then(|s| s.parse().ok()) else {
                    return fail("--frames needs a number");
                };
                cfg.max_frames = Some(n);
            }
            "--size" => {
                let (Some(w), Some(h)) = (
                    args.get(i + 1).and_then(|s| s.parse().ok()),
                    args.get(i + 2).and_then(|s| s.parse().ok()),
                ) else {
                    return fail("--size needs WIDTH HEIGHT");
                };
                cfg.size = (w, h);
                i += 2;
            }
            "--stills" => {
                i += 1;
                let Some(list) = args.get(i) else { return fail("--stills needs frame numbers") };
                cfg.stills = Some(list.split(',').filter_map(|s| s.parse().ok()).collect());
            }
            "--ss" => {
                i += 1;
                let Some(n) = args.get(i).and_then(|s| s.parse().ok()) else {
                    return fail("--ss needs a number");
                };
                cfg.ss = n;
            }
            other => return fail(&format!("unknown option {other}")),
        }
        i += 1;
    }
    match render::run(clip, cfg, shots::models_dir()) {
        Ok(()) => Some(0),
        Err(e) => {
            eprintln!("{e}");
            Some(1)
        }
    }
}

/// `--stage d|e|e-own`: the pair of shot 12 live in the normal viewer, world seed index `idx` of the
/// validation worlds. Key L switches the map layer.
pub fn live_sim(kind: &str, idx: u64, layout: &Layout) -> Result<crate::sim::Sim, String> {
    let driver = match kind {
        "d" => shots::DriverDef::D1,
        "e" => shots::DriverDef::EShared,
        _ => shots::DriverDef::EOwn,
    };
    let seed = gripmap_sim::variety::world_seed(0, gripmap_sim::Split::Test, idx);
    let plan = Plan::stop_at(true, stage::START.0, 0.8)
        .with_age(160.0)
        .with_pair(Some(stage::Pair { hold: 6.0, seed }));
    let run = Run::new(layout, plan, &driver.kind(), &shots::models_dir())?;
    Ok(crate::sim::Sim::film(layout, run))
}

/// `--film-probe12`: the newcomer and the scout of shot 12 on validation world seeds, for D, E
/// (shared, groups of two) and E-own: what the newcomer does as it enters the stretch.
/// `PROBE12_HOLD` (s the newcomer waits), `PROBE12_N` (number of seeds).
fn probe12() {
    let layout = Layout::hall();
    let models = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models"));
    let hold: f32 = std::env::var("PROBE12_HOLD").ok().and_then(|s| s.parse().ok()).unwrap_or(3.0);
    let scout_stop: f32 =
        std::env::var("PROBE12_STOP").ok().and_then(|s| s.parse().ok()).unwrap_or(2.3);
    let n: u64 = std::env::var("PROBE12_N").ok().and_then(|s| s.parse().ok()).unwrap_or(30);
    let e =
        |g: usize, c: f32| DriverKind::Mapped { file: "E1.policy".into(), caution: c, group: g };
    let drivers: Vec<(&str, DriverKind)> = vec![
        ("D1", DriverKind::Policy { file: "D1.policy".into(), caution: 0.577, known: false }),
        ("E2", e(2, 0.396)),
        ("Eown", e(1, 0.880)),
        ("Eown396", e(1, 0.396)),
    ];
    let mut diffs: Vec<(u64, f32)> = Vec::new();
    println!(
        "hold {hold} s; validation world seeds (Split::Test, index 0..{n}); newcomer speed at x = 0 (entry), slowest speed in x -2..0, speed in the stretch, incident"
    );
    for idx in 0..n {
        let seed = gripmap_sim::variety::world_seed(0, gripmap_sim::Split::Test, idx);
        let mut line = format!("{idx:3}");
        let mut entries: Vec<(&str, f32, bool)> = Vec::new();
        for (name, kind) in &drivers {
            let mut plan = Plan::stop_at(true, stage::START.0, scout_stop)
                .with_pair(Some(stage::Pair { hold, seed }));
            plan.age =
                std::env::var("PROBE12_AGE").ok().and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let tr = track::Track::record(&layout, plan, kind, &models, 45.0).expect("track");
            let nc = &tr.others[0];
            let entry = nc.iter().find(|q| q.x >= 0.0);
            let slow = nc
                .iter()
                .filter(|q| (-2.0..0.0).contains(&q.x))
                .map(|q| q.v)
                .fold(f32::MAX, f32::min);
            let inside: Vec<f32> =
                nc.iter().filter(|q| (0.0..3.2).contains(&q.x)).map(|q| q.v).collect();
            let mean_in = inside.iter().sum::<f32>() / inside.len().max(1) as f32;
            let scout_ok = tr.stop_distance;
            let clean = tr.trip.is_some_and(|t| t.incident == gripmap_task::Incident::None)
                && tr.other_trips.iter().all(|t| t.incident == gripmap_task::Incident::None)
                && !tr.stop_failed;
            entries.push((name, entry.map_or(f32::NAN, |q| q.v), clean));
            line.push_str(&format!(
                " | {name}: entry {:.2} slow {:.2} in {:.2} {:?} scout stop {:.2}",
                entry.map_or(f32::NAN, |q| q.v),
                slow,
                mean_in,
                tr.trip.map(|t| t.incident),
                scout_ok
            ));
        }
        println!("{line}");
        let get = |n: &str| entries.iter().find(|e| e.0 == n).copied();
        if let (Some(a), Some(b)) = (get("E2"), get("Eown396"))
            && a.2
            && b.2
        {
            diffs.push((idx, b.1 - a.1));
        }
        if std::env::var("PROBE12_TRACE").is_ok() {
            for (name, kind) in &drivers {
                let mut plan = Plan::stop_at(true, stage::START.0, scout_stop)
                    .with_pair(Some(stage::Pair { hold, seed }));
                plan.age =
                    std::env::var("PROBE12_AGE").ok().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let tr = track::Track::record(&layout, plan, kind, &models, 45.0).expect("track");
                println!("trace {name}");
                for (q, w) in tr.samples.iter().zip(&tr.others[0]).step_by(25) {
                    println!(
                        "  {:5.1} scout {:6.2} {:4.2} | newcomer {:6.2} {:4.2} map ahead p {:4.2} known {:4.2} own p_slick -",
                        q.t, q.x, q.v, w.x, w.v, w.map_p, w.map_known
                    );
                }
            }
        }
    }
    diffs.sort_by(|a, b| a.1.total_cmp(&b.1));
    if !diffs.is_empty() {
        println!(
            "entry speed of E-own (c 0.396) minus E (groups of 2), seeds where nobody has an incident: n {} min {:.2} median {:.2} max {:.2}; largest at seed index {}",
            diffs.len(),
            diffs[0].1,
            diffs[diffs.len() / 2].1,
            diffs[diffs.len() - 1].1,
            diffs[diffs.len() - 1].0
        );
    }
}

/// `--film-probe`: run the stage with every driver and print what happens, without drawing.
/// `PROBE_TYRE` (soft|pu75|pu92|pneumatic) and `PROBE_AGE` (seconds since mopping) change the stage.
pub fn probe() {
    let layout = Layout::hall();
    let models = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models"));
    let tyre = match std::env::var("PROBE_TYRE").as_deref() {
        Ok("soft") => TyreType::SoftRubber,
        Ok("pu92") => TyreType::Polyurethane92A,
        Ok("pneumatic") => TyreType::Pneumatic,
        Ok("pu75") => TyreType::Polyurethane75A,
        _ => TyreType::SoftRubber,
    };
    let age: f32 = std::env::var("PROBE_AGE").ok().and_then(|s| s.parse().ok()).unwrap_or(0.0);
    // Clearance of the route.
    {
        let st = stage::stage(&layout, Plan::into_stretch(true, 1.0));
        let mut route = gripmap_task::Route::default();
        route.build(&st.route, st.passes);
        let min = route.p.iter().map(|p| st.hall.clearance(p.0, p.1)).fold(f32::MAX, f32::min);
        println!("route {:.1} m, least clearance {:.2} m", route.len(), min);
    }
    if std::env::var("PROBE_FINE").is_ok() {
        // Stopping distance of every driver for a stop at every 5 cm from before the stretch to its end.
        for (name, kind) in &drivers() {
            let mut line = format!("{name:9}");
            for k in 0..100 {
                let metres = -1.0 + 0.05 * k as f32;
                let mut plan = Plan::into_stretch(true, metres);
                plan.tyre = tyre;
                plan.age = age;
                let mut run = Run::new(&layout, plan, kind, &models).expect("run");
                let mut dist = 0.0f32;
                for _ in 0..500 {
                    run.step(|_, info| dist = dist.max(info[0].stop_distance));
                    if run.trip.is_some() {
                        break;
                    }
                }
                let mark = if dist > 0.70 { '*' } else { ' ' };
                line.push_str(&format!(" {:.0}{mark}", dist * 100.0));
            }
            println!("{line}");
        }
        return;
    }
    for (name, kind) in &drivers() {
        for wet in [false, true] {
            let mut line = format!("{name:9} wet={wet:5} tyre={tyre:?} age={age}:");
            let mut fails = 0;
            let mut n = 0;
            let mut worst = 0.0f32;
            let mut ends = String::new();
            for k in 0..16 {
                let metres = 0.1 + 0.2 * k as f32;
                let mut plan = Plan::into_stretch(wet, metres);
                plan.tyre = tyre;
                plan.age = age;
                let mut run = Run::new(&layout, plan, kind, &models).expect("run");
                let mut dist = 0.0f32;
                let mut touched = false;
                for _ in 0..500 {
                    run.step(|_, info| {
                        dist = dist.max(info[0].stop_distance);
                        touched |= info[0].touched;
                    });
                    if run.trip.is_some() {
                        break;
                    }
                }
                let trip = run.trip.expect("trip ended");
                n += 1;
                fails += (trip.incident == gripmap_task::Incident::Stop) as usize;
                worst = worst.max(dist);
                if k % 5 == 0 {
                    ends.push_str(&format!(
                        " [{:?} {:.1}s d{:.2}{}]",
                        trip.incident,
                        trip.time,
                        dist,
                        if touched { " TOUCH" } else { "" }
                    ));
                }
                line.push_str(&format!(" {dist:.2}"));
            }
            println!("{line}  | stop fails {fails}/{n}, worst {worst:.2}{ends}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::Sim;
    use stage::{DriverKind, Plan, Run};

    fn models() -> PathBuf {
        shots::models_dir()
    }

    /// The viewer's mirror of the stage shows exactly the task's robot at every control step, for
    /// a driver with a sensor (the most state), with the person's stop in the middle.
    #[test]
    fn the_viewer_drives_like_the_task() {
        let layout = Layout::hall();
        let plan = Plan::into_stretch(true, shots::STOP_STORY);
        let kind = DriverKind::Policy { file: "D1.policy".into(), caution: 0.577, known: false };
        let mut reference = Run::new(&layout, plan, &kind, &models()).unwrap();
        let mut sim = Sim::film(&layout, Run::new(&layout, plan, &kind, &models()).unwrap());
        let mut checked = 0;
        for _ in 0..120 {
            let mut states = Vec::new();
            reference.step(|w, _| states.push(w.robot(0).clone()));
            for r in states {
                sim.step();
                let m = sim.robot();
                assert!(
                    m.x == r.x && m.y == r.y && m.yaw == r.yaw && m.velocity() == r.velocity(),
                    "step {checked}: ({}, {}) against ({}, {})",
                    m.x,
                    m.y,
                    r.x,
                    r.y
                );
                checked += 1;
            }
        }
        assert!(checked >= 600);
        assert!(reference.trip.is_some() || checked > 0);
    }

    /// No camera of any clip is inside a solid, and every clip has frames.
    #[test]
    fn every_camera_path_is_clear() {
        let layout = Layout::hall();
        for clip in shots::CLIPS {
            let built = clip.build(&layout, &models()).unwrap();
            assert!(built.frames > 60, "{}", clip.name);
            built.check_cameras(&layout, &built.track).unwrap();
        }
    }
}
