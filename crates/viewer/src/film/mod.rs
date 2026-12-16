//! Film mode: offline rendering of the footage for the project video (docs/FILM.md).

pub mod blob;
pub mod camera;
pub mod person;
pub mod render;
pub mod shots;
pub mod stage;
pub mod track;

use std::path::PathBuf;

use fleet_sim::TyreType;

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

const FILM_USAGE: &str = "usage: fleet-viewer --film NAME [--panels] [--out DIR] [--size W H] [--frames N] [--stills F1,F2,..]\n       fleet-viewer --film-list | --film-probe";

/// The film command line. Returns the exit code if the arguments were a film command;
/// `film::render::run` itself never returns normally (the app ends the process).
pub fn cli(args: Vec<String>) -> Option<i32> {
    if args.iter().any(|a| a == "--film-probe") {
        probe();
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
        let mut route = fleet_task::Route::default();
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
                    run.step(|_, info| dist = dist.max(info.stop_distance));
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
                        dist = dist.max(info.stop_distance);
                        touched |= info.touched;
                    });
                    if run.trip.is_some() {
                        break;
                    }
                }
                let trip = run.trip.expect("trip ended");
                n += 1;
                fails += (trip.incident == fleet_task::Incident::Stop) as usize;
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
