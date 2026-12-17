//! The table of the main score: speed at 5% incidents, found on validation worlds and
//! measured on test worlds (and, separately, on Harder worlds), for A, F0 and any policies.
//!
//!     cargo run --release -p gripmap-task --example score -- [--trips N] [--threads T] \
//!         [NAME=FILE[:known] ...]
//!
//! A policy file is in the format of `policy.rs`; `:known` gives it the true grip ahead (F).

use gripmap_task::policy::PolicyFamily;
use gripmap_task::rules::{A_PARAMS, F0_PARAMS};
use gripmap_task::score::*;
use gripmap_task::*;

fn main() {
    let mut trips = 10_000usize;
    let mut n_test = 20_000usize;
    let mut threads = 16usize;
    let mut families: Vec<Box<dyn Family>> = vec![
        Box::new(RuleFamily { params: A_PARAMS, seeing: false }),
        Box::new(RuleFamily { params: F0_PARAMS, seeing: true }),
    ];
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--trips" => {
                trips = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--test-trips" => {
                n_test = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--threads" => {
                threads = args[i + 1].parse().unwrap();
                i += 1;
            }
            spec => {
                let (name, file) = spec.split_once('=').expect("NAME=FILE[:known]");
                let (file, known) =
                    file.strip_suffix(":known").map_or((file, false), |f| (f, true));
                let policy = gripmap_task::model::Model::load(file)
                    .unwrap_or_else(|e| panic!("{file}: {e}"));
                families.push(Box::new(PolicyFamily {
                    name: name.into(),
                    policy,
                    grip_known: known,
                    extra: Default::default(),
                    threads,
                }));
            }
        }
        i += 1;
    }
    let (worlds, per) = (64, 10);
    let mut validation = TaskConfig::validation(worlds, per);
    validation.threads = threads;
    let mut test = TaskConfig::test(worlds, per);
    test.threads = threads;
    let mut harder = TaskConfig::harder(worlds, per);
    harder.threads = threads;
    println!(
        "worlds: {worlds} of {per} robots; at least {trips} trips per measurement; target {:.0}% incidents\n",
        100.0 * TARGET
    );
    let t0 = std::time::Instant::now();
    let mut rows = Vec::new();
    for fam in &families {
        let t = std::time::Instant::now();
        let (points, knob, bracketed) = find_setting(fam.as_ref(), &validation, trips);
        println!("{}: curve on validation worlds (knob, speed m/s, incidents):", fam.name());
        for p in &points {
            println!(
                "    {:>7.3}  {:.3}  {:>5.1}%",
                p.knob,
                p.summary.speed,
                100.0 * p.summary.incidents
            );
        }
        let (mut on_test, test_trips) = test_run(fam.as_ref(), &test, knob, n_test);
        on_test.bracketed = bracketed;
        let (on_harder, harder_trips) = test_run(fam.as_ref(), &harder, knob, n_test);
        println!(
            "  chosen knob {knob:.3}{}; incident classes on test (start/corner/goal/touch/time/stop/other): {:.3?}  [{:.0?}]\n",
            if bracketed { "" } else { " (5% not bracketed)" },
            class_shares(&test_trips),
            t.elapsed()
        );
        let _ = harder_trips;
        // Speed at the same share of incidents on the test worlds themselves (the target).
        let equal = speed_at_equal(fam.as_ref(), &test, TARGET, n_test / 2);
        println!(
            "  speed at {:.1}% incidents found on the test worlds: {:.3} m/s (knob {:.3}, incidents there {:.2}%)\n",
            100.0 * TARGET,
            equal.0,
            equal.1,
            100.0 * equal.2
        );
        rows.push((fam.name(), on_test, on_harder, equal.0));
    }
    println!(
        "{:<8} {:>7} | {:^34} | {:^34}",
        "", "knob", "test worlds", "Harder worlds (same knob)"
    );
    println!(
        "{:<8} {:>7} | {:>16} {:>17} | {:>16} {:>17}",
        "driver", "", "speed m/s", "incidents", "speed m/s", "incidents"
    );
    for (name, t, h, _) in &rows {
        println!(
            "{name:<8} {:>7.3} | {:.3} [{:.3},{:.3}] {:>4.1}% [{:>4.1},{:>4.1}] | {:.3} [{:.3},{:.3}] {:>4.1}% [{:>4.1},{:>4.1}]",
            t.knob,
            t.summary.speed,
            t.speed_ci.0,
            t.speed_ci.1,
            100.0 * t.summary.incidents,
            100.0 * t.incidents_ci.0,
            100.0 * t.incidents_ci.1,
            h.summary.speed,
            h.speed_ci.0,
            h.speed_ci.1,
            100.0 * h.summary.incidents,
            100.0 * h.incidents_ci.0,
            100.0 * h.incidents_ci.1,
        );
    }
    println!(
        "\nspeed at equal test incidents ({:.1}%): {}",
        100.0 * TARGET,
        rows.iter().map(|r| format!("{} {:.3} m/s", r.0, r.3)).collect::<Vec<_>>().join(", ")
    );
    if rows.len() >= 2 {
        println!(
            "gain of {} over {}: at the validation settings {:+.1}%, at equal test incidents {:+.1}%",
            rows[1].0,
            rows[0].0,
            100.0 * (rows[1].1.summary.speed / rows[0].1.summary.speed - 1.0),
            100.0 * (rows[1].3 / rows[0].3 - 1.0)
        );
    }
    println!(
        "\n({} and {} trips per row on test and Harder; intervals: 95% bootstrap over worlds; total {:.0?})",
        rows[0].1.summary.trips,
        rows[0].2.summary.trips,
        t0.elapsed()
    );
}

fn test_run(fam: &dyn Family, cfg: &TaskConfig, knob: f32, trips: usize) -> (Score, Vec<Trip>) {
    gripmap_task::score::test(fam, cfg, knob, trips)
}
