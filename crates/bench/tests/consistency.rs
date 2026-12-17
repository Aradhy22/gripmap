//! Same numbers for any number of threads; an external copy of a built-in driver scores
//! identically to the built-in one.

use gripmap_bench::driver::{self, Spec};
use gripmap_bench::protocol::Timeouts;
use gripmap_bench::published::{Kind, ROWS, Run};
use gripmap_bench::stats::world_rows;
use gripmap_bench::table::{self, TableOptions};
use gripmap_task::score::{self};
use gripmap_task::*;

fn models() -> String {
    driver::default_models_dir()
}

fn small(threads: usize) -> TableOptions {
    let mut o = TableOptions::new(true, threads, models());
    o.worlds = 4;
    o.trips = 150;
    o
}

fn find(name: &str) -> Run {
    *ROWS.iter().flat_map(|r| r.runs.iter()).find(|r| r.name == name).unwrap()
}

#[test]
fn same_numbers_for_1_3_and_8_threads() {
    // a rule driver, a sensed policy, a mapped policy (map updated in parallel), A+
    for name in ["A", "D1", "E1_g10", "Aplus"] {
        let run = find(name);
        let mut results = vec![];
        for threads in [1, 3, 8] {
            let o = small(threads);
            let fam = table::run_family(&run, &o).unwrap();
            let knob = if matches!(run.kind, Kind::A | Kind::APlus) { 1.2 } else { 0.4 };
            let (rows, trips) = table::test_rows(fam.as_ref(), knob, &o);
            results.push((rows, trips));
        }
        assert!(results[0].1 >= 150);
        assert_eq!(results[0], results[1], "{name}: 1 against 3 threads");
        assert_eq!(results[0], results[2], "{name}: 1 against 8 threads");
    }
}

fn score_both(path: &str, known: bool, knob: f32) {
    let mut cfg = TaskConfig::test(4, 10);
    cfg.threads = 2;
    let builtin = driver::family(
        &Spec::Policy { path: path.into(), known, group: None },
        2,
        &models(),
        Timeouts::default(),
    )
    .unwrap();
    let bin = env!("CARGO_BIN_EXE_gripmap-bench");
    let external = driver::family(
        &Spec::Exec { command: format!("{bin} serve {path}{}", if known { ":known" } else { "" }) },
        2,
        &models(),
        Timeouts::default(),
    )
    .unwrap();
    // The external copy asks for the same observation as the built-in.
    assert_eq!(builtin.grip_known(), external.grip_known());
    assert_eq!(builtin.extra().window, external.extra().window);
    let (a, ta) = score::test(builtin.as_ref(), &cfg, knob, 200);
    let (b, tb) = score::test(external.as_ref(), &cfg, knob, 200);
    assert_eq!(ta.len(), tb.len());
    assert_eq!(world_rows(&ta, 4), world_rows(&tb, 4), "{path}");
    assert_eq!(a.summary, b.summary, "{path}");
}

#[test]
fn an_external_copy_scores_identically() {
    let m = models();
    score_both(&format!("{m}/C1.policy"), false, 0.4); // plain policy
    score_both(&format!("{m}/F1.policy"), true, 1.0); // true grip ahead in the observation
    score_both(&format!("{m}/D1.policy"), false, 0.5); // sensor with a window of readings and memory
}
