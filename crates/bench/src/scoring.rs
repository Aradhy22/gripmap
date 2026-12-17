//! `gripmap-bench score`: the whole protocol for one driver, and its result file.

use gripmap_task::score::{self, Family, Point};
use gripmap_task::*;

pub struct ScoreOptions {
    pub threads: usize,
    pub worlds: usize,
    pub robots: usize,
    pub val_trips: usize,
    pub test_trips: usize,
}

impl Default for ScoreOptions {
    fn default() -> Self {
        Self { threads: 4, worlds: 64, robots: 10, val_trips: 10_000, test_trips: 20_000 }
    }
}

pub struct ScoreResult {
    pub name: String,
    pub points: Vec<Point>,
    pub knob: f32,
    pub bracketed: bool,
    pub validation_speed_at_target: f32,
    pub test: score::Score,
    pub validation_seconds: f64,
    pub test_seconds: f64,
}

/// Curve and setting on validation worlds, then one run on test worlds. The test worlds are
/// not touched before the setting is fixed.
pub fn run(family: &dyn Family, o: &ScoreOptions, log: &mut dyn FnMut(&str)) -> ScoreResult {
    let mut validation = TaskConfig::validation(o.worlds, o.robots);
    validation.threads = o.threads;
    let mut test = TaskConfig::test(o.worlds, o.robots);
    test.threads = o.threads;
    log(&format!(
        "validation worlds: Split::Test indices {}..{} ({} robots each), {} trips per point",
        validation.first_world,
        validation.first_world + o.worlds,
        o.robots,
        o.val_trips
    ));
    let t0 = std::time::Instant::now();
    let (points, knob, bracketed) = score::find_setting(family, &validation, o.val_trips);
    let (_, v1, _) = score::interpolate(family, &points);
    let validation_seconds = t0.elapsed().as_secs_f64();
    for p in &points {
        log(&format!(
            "  caution {:.3}: speed {:.3} m/s, incidents {:.2}% ({} trips)",
            1.0 - p.knob,
            p.summary.speed,
            100.0 * p.summary.incidents,
            p.summary.trips
        ));
    }
    log(&format!(
        "setting for {:.0}% incidents: caution {:.3}{}",
        100.0 * score::TARGET,
        1.0 - knob,
        if bracketed {
            " (bracketed by the curve)".to_string()
        } else {
            " NOT BRACKETED: the curve does not cross 1%, the fastest point at or below 1% (or the lowest) is used".to_string()
        }
    ));
    log(&format!(
        "test worlds: Split::Test indices {}..{}, {} trips",
        test.first_world,
        test.first_world + o.worlds,
        o.test_trips
    ));
    let t1 = std::time::Instant::now();
    let (s, _) = score::test(family, &test, knob, o.test_trips);
    let mut s = s;
    s.bracketed = bracketed;
    ScoreResult {
        name: family.name(),
        points,
        knob,
        bracketed,
        validation_speed_at_target: v1,
        test: s,
        validation_seconds,
        test_seconds: t1.elapsed().as_secs_f64(),
    }
}

fn esc(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o += "\\\"",
            '\\' => o += "\\\\",
            '\n' => o += "\\n",
            c if (c as u32) < 32 => o += &format!("\\u{:04x}", c as u32),
            c => o.push(c),
        }
    }
    o + "\""
}

/// The result file, JSON.
pub fn to_json(r: &ScoreResult, driver_spec: &str, o: &ScoreOptions) -> String {
    let t = &r.test;
    let curve: Vec<String> = r
        .points
        .iter()
        .map(|p| {
            format!(
                "{{\"caution\":{:.4},\"knob\":{:?},\"speed\":{:.4},\"incidents\":{:.5},\"trips\":{}}}",
                1.0 - p.knob,
                p.knob,
                p.summary.speed,
                p.summary.incidents,
                p.summary.trips
            )
        })
        .collect();
    format!(
        "{{\n  \"gripmap_bench_version\": {},\n  \"task\": \"docs/TASK.md (frozen in phase 3)\",\n  \"driver\": {},\n  \"driver_name\": {},\n  \"target_incidents\": {},\n  \"worlds\": {{\n    \"validation\": {{\"split\": \"Test\", \"first_index\": {}, \"worlds\": {}, \"robots_per_world\": {}}},\n    \"test\": {{\"split\": \"Test\", \"first_index\": {}, \"worlds\": {}, \"robots_per_world\": {}}},\n    \"test_worlds_used_for_choosing\": false\n  }},\n  \"trips\": {{\"validation_per_point\": {}, \"test\": {}}},\n  \"setting\": {{\"caution\": {:.5}, \"knob\": {:?}, \"bracketed\": {}, \"validation_speed_at_target\": {:.4}}},\n  \"result\": {{\n    \"trips\": {},\n    \"speed\": {:.4}, \"speed_ci95\": [{:.4}, {:.4}],\n    \"incidents\": {:.5}, \"incidents_ci95\": [{:.5}, {:.5}],\n    \"ci_method\": \"bootstrap over worlds, 1000 rounds\"\n  }},\n  \"curve\": [\n    {}\n  ],\n  \"seconds\": {{\"validation\": {:.0}, \"test\": {:.0}}}\n}}\n",
        esc(crate::VERSION),
        esc(driver_spec),
        esc(&r.name),
        score::TARGET,
        0,
        o.worlds,
        o.robots,
        TEST_FIRST,
        o.worlds,
        o.robots,
        o.val_trips,
        o.test_trips,
        1.0 - r.knob,
        r.knob,
        r.bracketed,
        r.validation_speed_at_target,
        t.summary.trips,
        t.summary.speed,
        t.speed_ci.0,
        t.speed_ci.1,
        t.summary.incidents,
        t.incidents_ci.0,
        t.incidents_ci.1,
        curve.join(",\n    "),
        r.validation_seconds,
        r.test_seconds
    )
}
