//! `gripmap-bench table`: the published results table, measured again.

use crate::driver::{self, Spec};
use crate::protocol::Timeouts;
use crate::published::{self, Kind, Printed, Row, Run};
use crate::stats::{self, Pooled, Rows};
use gripmap_task::score::{self, Family};
use gripmap_task::*;

pub struct TableOptions {
    pub quick: bool,
    pub threads: usize,
    pub models: String,
    /// Trips per run (20 000 in the full table).
    pub trips: usize,
    /// Repeat the validation search to find the settings (slow) instead of using the stored ones.
    pub revalidate: bool,
    /// With `revalidate`: only search the settings, print `KNOB name value`, do not run the test worlds.
    pub settings_only: bool,
    /// Find the settings again from the printed curve (two measurements per run instead of the whole search).
    pub settings_fast: bool,
    pub worlds: usize,
    pub robots: usize,
}

pub const FULL_TRIPS: usize = 20_000;
pub const QUICK_TRIPS: usize = 2_500;
/// Worlds of the quick table: the first 8 of the 64 test worlds, so that every robot still drives
/// its full 30 or so trips (a run cut after a few trips per robot keeps only the short, fast ones).
pub const QUICK_WORLDS: usize = 8;

impl TableOptions {
    pub fn new(quick: bool, threads: usize, models: String) -> Self {
        Self {
            quick,
            threads,
            models,
            trips: if quick { QUICK_TRIPS } else { FULL_TRIPS },
            revalidate: false,
            settings_only: false,
            settings_fast: false,
            worlds: if quick { QUICK_WORLDS } else { 64 },
            robots: 10,
        }
    }
}

pub fn spec_of(run: &Run) -> Spec {
    match run.kind {
        Kind::A => Spec::Rules("A".into()),
        Kind::APlus => Spec::Rules("A+".into()),
        Kind::F0 => Spec::Rules("F0".into()),
        Kind::Policy { file, known, group } => {
            Spec::Policy { path: file.to_string(), known, group }
        }
    }
}

pub fn run_family(run: &Run, o: &TableOptions) -> Result<Box<dyn Family>, String> {
    let mut spec = spec_of(run);
    if let Spec::Policy { path, .. } = &mut spec {
        *path = format!("{}/{}", o.models, path);
    }
    driver::family(&spec, o.threads, &o.models, Timeouts::default())
}

/// One measured run.
/// The validation-chosen knob of a published run found again with far fewer trips than the whole
/// search: the printed curve of the result file says which two settings bracketed 1% at the end of
/// `find_setting`; only those two are measured again (10 000 trips each, same worlds, so the
/// same numbers as then) and interpolated as `score::interpolate_at` does. `None` if the printed
/// curve does not lead to a consistent bracket (then run the whole search).
pub fn fast_setting(
    name: &str,
    fam: &dyn Family,
    o: &TableOptions,
    log: &mut dyn FnMut(&str),
) -> Option<f32> {
    let (lo, hi) = fam.knob_range();
    if fam.log_knob() {
        return None;
    }
    let grid = |a: f32, b: f32, n: usize| -> Vec<f32> {
        (0..n).map(|i| a + (b - a) * (i as f32 / (n - 1) as f32)).collect()
    };
    let printed = published::curve(name);
    let mut find = |k: f32| -> Option<f32> {
        let r = printed.iter().find(|p| ((1.0 - p.0) - k).abs() < 0.0006).map(|p| p.2);
        if r.is_none() {
            log(&format!("  {name}: no printed point for knob {k:?}"));
        }
        r
    };
    let mut pts: Vec<(f32, f32)> = vec![];
    for k in grid(lo, hi, 11) {
        pts.push((k, find(k)?));
    }
    for _ in 0..2 {
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let k = pts.iter().rposition(|p| p.1 <= score::TARGET)?;
        if k + 1 >= pts.len() {
            break;
        }
        for x in &grid(pts[k].0, pts[k + 1].0, 5)[1..4] {
            pts.push((*x, find(*x)?));
        }
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let k = pts.iter().rposition(|p| p.1 <= score::TARGET)?;
    if k + 1 >= pts.len() {
        return None;
    }
    let mut v = TaskConfig::validation(o.worlds, o.robots);
    v.threads = o.threads;
    // The points of the coarse grid were measured with a quarter of the trips, the others with all.
    let coarse = grid(lo, hi, 11);
    let trips = |k: f32| if coarse.contains(&k) { 2_500 } else { 10_000 };
    let mut two = score::curve(fam, &v, &[pts[k].0], trips(pts[k].0));
    two.extend(score::curve(fam, &v, &[pts[k + 1].0], trips(pts[k + 1].0)));
    if two[0].summary.incidents > score::TARGET || two[1].summary.incidents <= score::TARGET {
        log(&format!("  {name}: the printed curve does not give a consistent bracket"));
        return None;
    }
    Some(score::interpolate_at(fam, &two, score::TARGET).0)
}

pub struct Measured {
    pub name: &'static str,
    pub knob: f32,
    pub knob_exact: bool,
    pub rows: Rows,
    pub trips: usize,
    pub seconds: f64,
    /// Same as the stored rows of the published run, bit for bit.
    pub identical: Option<bool>,
    /// Intervals of this run alone (the way phase 3 printed them), speed and incidents.
    pub own_ci: Option<Ci>,
}

/// The test run of the published protocol at `knob`.
pub fn test_rows(fam: &dyn Family, knob: f32, o: &TableOptions) -> (Rows, usize) {
    let (rows, n, _) = test_run(fam, knob, o);
    (rows, n)
}

/// As `test_rows`, with the intervals of one run as phase 3 printed them (bootstrap over worlds
/// of this run alone, 1000 rounds): speed and incident share.
pub fn test_run(fam: &dyn Family, knob: f32, o: &TableOptions) -> (Rows, usize, Ci) {
    let mut cfg = TaskConfig::test(o.worlds, o.robots);
    cfg.threads = o.threads;
    let (s, trips) = score::test(fam, &cfg, knob, o.trips);
    (stats::world_rows(&trips, o.worlds), trips.len(), (s.speed_ci, s.incidents_ci))
}

pub type Ci = ((f32, f32), (f32, f32));

pub fn measure(run: &Run, o: &TableOptions, log: &mut dyn FnMut(&str)) -> Result<Measured, String> {
    let fam = run_family(run, o)?;
    let t0 = std::time::Instant::now();
    let stored = published::stored(run.name);
    let (mut knob, mut exact) = match published::knob(run.name) {
        Some(k) => (k, true),
        None => (
            published::knob_from_printed(run.name)
                .ok_or_else(|| format!("{}: no stored setting", run.name))?,
            false,
        ),
    };
    if o.settings_fast && !matches!(run.kind, Kind::A | Kind::APlus | Kind::F0) {
        let published_c = stored.as_ref().map(|s| s.c).ok_or("no stored setting")?;
        let k = if let Some(s) = stored.as_ref().filter(|s| !s.bracketed) {
            1.0 - s.c // never crossed 1%: the boldest end of the knob range
        } else {
            fast_setting(run.name, fam.as_ref(), o, log)
                .ok_or(format!("{}: fast search failed", run.name))?
        };
        let same = ((1.0 - k) - published_c).abs() < 0.0005;
        log(&format!(
            "  {}: setting {k:?} (caution {:.3}); published caution {published_c}: {}",
            run.name,
            1.0 - k,
            if same { "same to 3 decimals" } else { "DIFFERENT" }
        ));
        log(&format!("KNOB {} {k:?}", run.name));
        return Ok(Measured {
            name: run.name,
            knob: k,
            knob_exact: true,
            rows: vec![[0.0; 3]; o.worlds],
            trips: 0,
            seconds: t0.elapsed().as_secs_f64(),
            identical: None,
            own_ci: None,
        });
    }
    if o.revalidate {
        let mut v = TaskConfig::validation(o.worlds, o.robots);
        v.threads = o.threads;
        let (_, k, _) = score::find_setting(fam.as_ref(), &v, 10_000);
        let c = 1.0 - k;
        let published_c = stored.as_ref().map(|s| s.c);
        let same = match (run.kind, published_c) {
            (Kind::A | Kind::APlus, Some(pc)) => ((1.0 - k) - pc).abs() < 0.0005,
            (_, Some(pc)) => (c - pc).abs() < 0.0005,
            _ => true,
        };
        log(&format!(
            "  {}: validation search gives knob {k:?} (caution {c:.3}); published caution {:?}: {}",
            run.name,
            published_c,
            if same { "same to 3 decimals" } else { "DIFFERENT" }
        ));
        log(&format!("KNOB {} {k:?}", run.name));
        knob = k;
        exact = true;
        if o.settings_only {
            return Ok(Measured {
                name: run.name,
                knob,
                knob_exact: true,
                rows: vec![[0.0; 3]; o.worlds],
                trips: 0,
                seconds: t0.elapsed().as_secs_f64(),
                identical: None,
                own_ci: None,
            });
        }
    }
    let (rows, trips, own_ci) = test_run(fam.as_ref(), knob, o);
    let identical = stored.filter(|_| !o.quick).map(|s| s.rows == rows);
    Ok(Measured {
        name: run.name,
        knob,
        knob_exact: exact,
        rows,
        trips,
        seconds: t0.elapsed().as_secs_f64(),
        identical,
        own_ci: Some(own_ci),
    })
}

fn pct(x: f64) -> String {
    format!("{:.2}%", 100.0 * x)
}

/// Verdict for one line of the table.
pub fn verdict(row: &Row, runs: &[Measured], pooled: &Pooled, quick: bool) -> String {
    let printed: Option<Printed> = match row.key {
        Some(k) => published::printed(k),
        None => Some(published::f0_printed()),
    };
    let Some(p) = printed else { return "no published number".into() };
    if row.key.is_none() {
        // F0: only 3 decimals (incidents: 0.1%) were published, with the interval of the run alone.
        let (s, i) = (pooled.speed, pooled.incidents);
        let r3 = |x: f64| (x * 1000.0).round();
        let mut ok = r3(s) == r3(p.speed) && r3(i) == r3(p.incidents);
        if let Some(((a, b), _)) = runs[0].own_ci {
            ok &= r3(a as f64) == r3(p.speed_ci.0) && r3(b as f64) == r3(p.speed_ci.1);
        }
        return if quick {
            quick_verdict(&p, pooled)
        } else if ok {
            "AGREES to the printed precision (speed and interval 3 decimals, incidents 0.1%)".into()
        } else {
            "DIFFERS from the printed numbers".into()
        };
    }
    if quick {
        return quick_verdict(&p, pooled);
    }
    let all_known = runs.iter().all(|r| r.identical.is_some());
    let all_same = runs.iter().all(|r| r.identical == Some(true));
    let ci_same = (pooled.speed_ci.0 - p.speed_ci.0).abs() < 5.1e-5
        && (pooled.speed_ci.1 - p.speed_ci.1).abs() < 5.1e-5;
    if all_known && all_same && ci_same {
        "AGREES: identical to the stored run(s), interval equal".into()
    } else if all_known && all_same {
        "AGREES in every trip; interval printed differently".into()
    } else {
        let bad: Vec<&str> =
            runs.iter().filter(|r| r.identical != Some(true)).map(|r| r.name).collect();
        format!("DIFFERS: not identical to the stored run(s) {bad:?}")
    }
}

fn quick_verdict(p: &Printed, m: &Pooled) -> String {
    let s_in = p.speed >= m.speed_ci.0 && p.speed <= m.speed_ci.1;
    let i_in = p.incidents >= m.incidents_ci.0 && p.incidents <= m.incidents_ci.1;
    match (s_in, i_in) {
        (true, true) => "consistent (published numbers inside the quick intervals)".into(),
        (false, true) => "DIFFERS in speed (published speed outside the quick interval)".into(),
        (true, false) => "DIFFERS in incidents (published value outside the quick interval)".into(),
        _ => "DIFFERS in speed and incidents".into(),
    }
}

pub struct Report {
    pub text: String,
    /// Number of lines of the table that do not agree.
    pub differing: usize,
}

pub fn run(
    o: &TableOptions,
    only: Option<&[String]>,
    log: &mut dyn FnMut(&str),
) -> Result<Report, String> {
    let t0 = std::time::Instant::now();
    let rows: Vec<&Row> = published::ROWS
        .iter()
        .filter(|r| {
            only.is_none_or(|l| {
                l.iter().any(|n| r.runs.iter().any(|x| x.name == *n) || r.key == Some(n.as_str()))
            })
        })
        .collect();
    let mut measured: Vec<Vec<Measured>> = vec![];
    for row in &rows {
        let mut ms = vec![];
        for run in row.runs.iter().filter(|r| {
            only.is_none_or(|l| l.iter().any(|n| n == r.name || row.key == Some(n.as_str())))
        }) {
            log(&format!("running {} ...", run.name));
            let m = measure(run, o, log)?;
            log(&format!(
                "  {}: {} trips, knob {:?}{}, {:.0} s, {}",
                m.name,
                m.trips,
                m.knob,
                if m.knob_exact { "" } else { " (from the 3 decimals printed)" },
                m.seconds,
                match m.identical {
                    Some(true) => "identical to the published run",
                    Some(false) => "NOT identical to the published run",
                    None => "no stored run to compare",
                }
            ));
            ms.push(m);
        }
        measured.push(ms);
    }
    let drivers: Vec<Vec<Rows>> =
        measured.iter().map(|ms| ms.iter().map(|m| m.rows.clone()).collect()).collect();
    let seeds = published::ROWS.iter().map(|r| r.runs.len()).max().unwrap_or(1);
    let pooled = stats::pool_all(&drivers, seeds, o.worlds, 2000);
    let mut text = String::new();
    if o.quick {
        text += &format!(
            "QUICK RUN: {} test worlds (the first {} of 64) and {} trips per run instead of 64 worlds and {} trips (published). The intervals are wide (bootstrap over only {} worlds); \"consistent\" only means the published number is inside them. It is not a reproduction.\n",
            o.worlds, o.worlds, o.trips, FULL_TRIPS, o.worlds
        );
    } else if o.trips != FULL_TRIPS {
        text += &format!("NOTE: {} trips per run (published: {}).\n", o.trips, FULL_TRIPS);
    }
    text += &format!(
        "Test worlds: Split::Test from index {}, {} worlds of {} robots; setting = validation-chosen caution; speed in m/s (95% intervals), incidents per trip.\n",
        TEST_FIRST, o.worlds, o.robots
    );
    text += "Measured pools the seeds of a driver; published = docs/results/phase5/RESULTS.md (F0: phase 3).\n\n";
    text += &format!("{:<54} {:<34} {:<34} {}\n", "driver", "published", "measured", "verdict");
    let mut differing = 0;
    for ((row, ms), p) in rows.iter().zip(&measured).zip(&pooled) {
        let pubd = match row.key {
            Some(k) => published::printed(k),
            None => Some(published::f0_printed()),
        };
        let pub_s = pubd
            .as_ref()
            .map(|p| {
                format!(
                    "{:.4} [{:.4},{:.4}] {}",
                    p.speed,
                    p.speed_ci.0,
                    p.speed_ci.1,
                    if row.key.is_none() {
                        format!("{:.1}%", 100.0 * p.incidents)
                    } else {
                        pct(p.incidents)
                    }
                )
            })
            .unwrap_or_default();
        let mea_s = match (row.key, ms[0].own_ci) {
            (None, Some((sp, inc))) => format!(
                "{:.4} [{:.4},{:.4}] {:.1}% [{:.1},{:.1}]",
                p.speed,
                sp.0,
                sp.1,
                100.0 * p.incidents,
                100.0 * inc.0,
                100.0 * inc.1
            ),
            _ => format!(
                "{:.4} [{:.4},{:.4}] {}",
                p.speed,
                p.speed_ci.0,
                p.speed_ci.1,
                pct(p.incidents)
            ),
        };
        let v = verdict(row, ms, p, o.quick);
        if v.starts_with("DIFFERS") {
            differing += 1;
        }
        text += &format!("{:<54} {:<34} {:<34} {}\n", row.label, pub_s, mea_s, v);
    }
    text +=
        &format!("\nTotal time {:.0} s with {} threads.\n", t0.elapsed().as_secs_f64(), o.threads);
    if !o.quick {
        let approx: Vec<&str> =
            measured.iter().flatten().filter(|m| !m.knob_exact).map(|m| m.name).collect();
        if !approx.is_empty() {
            text += &format!(
                "Settings taken from the 3 decimals of the result files (not exact): {approx:?}\n"
            );
        }
    }
    Ok(Report { text, differing })
}
