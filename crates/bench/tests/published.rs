//! The published settings in the code equal those in the result files, and the bootstrap of the
//! table reproduces the published intervals from the stored per-world rows.

use gripmap_bench::published::{self, ROWS};
use gripmap_bench::stats;

#[test]
fn every_published_run_has_stored_rows_and_a_setting() {
    for row in ROWS {
        for run in row.runs {
            if run.name == "F0" {
                assert_eq!(format!("{:.3}", published::knob("F0").unwrap()), "7.349");
                continue;
            }
            let s =
                published::stored(run.name).unwrap_or_else(|| panic!("no rows for {}", run.name));
            assert_eq!(s.rows.len(), 64, "{}", run.name);
            let knob = published::knob(run.name)
                .unwrap_or_else(|| panic!("no exact setting for {}", run.name));
            // the result files print the caution c with 3 decimals
            let c = 1.0 - knob;
            assert!(
                (c - s.c).abs() < 0.0005,
                "{}: code has caution {c}, result file {}",
                run.name,
                s.c
            );
            assert_eq!(format!("{c:.3}").parse::<f32>().unwrap(), s.c, "{}", run.name);
        }
    }
}

#[test]
fn settings_equal_the_phase5_result_files_when_present() {
    let dir = format!("{}/../../runs/phase5/scores", env!("CARGO_MANIFEST_DIR"));
    let mut checked = 0;
    for row in ROWS {
        for run in row.runs.iter().filter(|r| r.name != "F0") {
            let Ok(text) = std::fs::read_to_string(format!("{dir}/{}.tsv", run.name)) else {
                continue;
            };
            let line = text.lines().find(|l| l.contains("setting c=")).unwrap();
            let c: f32 = line
                .split("setting c=")
                .nth(1)
                .unwrap()
                .split(' ')
                .next()
                .unwrap()
                .parse()
                .unwrap();
            let k = published::knob(run.name).unwrap();
            assert_eq!(format!("{:.3}", 1.0 - k), format!("{c:.3}"), "{}", run.name);
            checked += 1;
        }
    }
    eprintln!("compared {checked} runs with runs/phase5/scores (0 if that folder is not here)");
}

#[test]
fn the_bootstrap_reproduces_the_published_intervals() {
    let drivers: Vec<Vec<stats::Rows>> = ROWS
        .iter()
        .filter(|r| r.key.is_some())
        .map(|r| r.runs.iter().map(|x| published::stored(x.name).unwrap().rows).collect())
        .collect();
    let pooled = stats::pool_all(&drivers, 3, 64, 2000);
    for (row, p) in ROWS.iter().filter(|r| r.key.is_some()).zip(&pooled) {
        let want = published::printed(row.key.unwrap()).unwrap();
        let near = |a: f64, b: f64, tol: f64| (a - b).abs() < tol;
        assert!(
            near(p.speed, want.speed, 5.1e-5),
            "{}: speed {} vs {}",
            row.label,
            p.speed,
            want.speed
        );
        assert!(
            near(p.speed_ci.0, want.speed_ci.0, 5.1e-5)
                && near(p.speed_ci.1, want.speed_ci.1, 5.1e-5),
            "{}: ci {:?} vs {:?}",
            row.label,
            p.speed_ci,
            want.speed_ci
        );
        assert!(near(p.incidents, want.incidents, 5.1e-5), "{}", row.label);
        assert!(
            near(p.incidents_ci.0, want.incidents_ci.0, 5.1e-5)
                && near(p.incidents_ci.1, want.incidents_ci.1, 5.1e-5),
            "{}: {:?} vs {:?}",
            row.label,
            p.incidents_ci,
            want.incidents_ci
        );
    }
}
