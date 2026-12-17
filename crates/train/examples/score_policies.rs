//! Score trained policies like `gripmap-task`'s `score` example, but for policy families:
//! the knob is the fixed caution c (knob = 1 - c), the curve over c is measured on validation
//! worlds, the setting for 1% is chosen there, and a curve that never crosses 1% is reported
//! as such (then the fastest point at or below 1% is used).
//!
//!     score_policies [--probe] [--trips N] [--test-trips N] [--threads T] NAME=FILE[:known] ...
//!
//! `--probe` uses validation worlds only (what the policy does at c = 0, 0.5, 1).
use gripmap_task::model::Model;
use gripmap_task::policy::PolicyFamily;
use gripmap_task::score::*;
use gripmap_task::*;

fn main() {
    let (mut trips, mut n_test, mut threads, mut probe) =
        (10_000usize, 20_000usize, 16usize, false);
    let mut validation_only = false;
    let (mut cur_noise, mut wheel_noise) = (0.0f32, 0.0f32);
    // Only the speeds at equal test incidents of 1.5% and 2% (nothing else).
    let mut equal_only = false;
    let mut fams: Vec<PolicyFamily> = vec![];
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--probe" => probe = true,
            // Only the validation curve and its speed at 1% (nothing on test worlds).
            "--validation-only" => validation_only = true,
            "--equal-only" => equal_only = true,
            "--cur-noise" => {
                cur_noise = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--wheel-noise" => {
                wheel_noise = args[i + 1].parse().unwrap();
                i += 1;
            }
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
                // Suffix: `:known` (grip ahead), `:here`, `:robot`, `:hr` (phase 4, step 1),
                // `:win` (window of the last 2 s).
                let (file, option) = match file.rsplit_once(':') {
                    Some((f, o)) => (f, o),
                    None => (file, ""),
                };
                let mut extra = Extra::default();
                let known = option == "known";
                match option {
                    "here" => extra.here = true,
                    "robot" => extra.robot = true,
                    "hr" => (extra.here, extra.robot) = (true, true),
                    "win" => extra.window = 20,
                    "" | "known" => {}
                    other => panic!("unknown option :{other}"),
                }
                let policy = Model::load(file).unwrap_or_else(|e| panic!("{file}: {e}"));
                fams.push(PolicyFamily {
                    name: name.into(),
                    policy,
                    grip_known: known,
                    extra,
                    threads,
                });
            }
        }
        i += 1;
    }
    for f in fams.iter_mut() {
        f.extra.current_noise = cur_noise;
        f.extra.wheel_noise = wheel_noise;
    }
    let mut validation = TaskConfig::validation(64, 10);
    validation.threads = threads;
    let mut test_cfg = TaskConfig::test(64, 10);
    test_cfg.threads = threads;
    let mut harder = TaskConfig::harder(64, 10);
    harder.threads = threads;
    for fam in &fams {
        let t0 = std::time::Instant::now();
        if equal_only {
            let mut line = format!("EQUAL {}", fam.name());
            for target in [0.015f32, 0.02] {
                let (speed, knob, inc) = speed_at_equal(fam, &test_cfg, target, n_test / 2);
                line += &format!(
                    " at{:.1}%: speed={speed:.4} c={:.3} inc={:.2}%",
                    100.0 * target,
                    1.0 - knob,
                    100.0 * inc
                );
            }
            println!("{line}");
            continue;
        }
        let (points, knob, bracketed) = find_setting(fam, &validation, trips);
        println!("{}: validation curve (c, speed m/s, incidents):", fam.name());
        for p in &points {
            println!(
                "    c={:.3}  {:.3}  {:>5.2}%",
                1.0 - p.knob,
                p.summary.speed,
                100.0 * p.summary.incidents
            );
        }
        let all_above = points.iter().all(|p| p.summary.incidents > TARGET);
        println!(
            "  chosen c = {:.3}; 1% {}",
            1.0 - knob,
            if bracketed {
                "crossed on validation"
            } else if all_above {
                "NOT reached: every point is above 1%"
            } else {
                "NEVER CROSSED: fastest point at or below 1% is used"
            }
        );
        if validation_only {
            let (_, speed_at_1, _) = interpolate(fam, &points);
            println!(
                "VALIDATION {} c={:.3} speed_at_1pct={:.4}",
                fam.name(),
                1.0 - knob,
                speed_at_1
            );
        } else if probe {
            for &c in &[0.0f32, 0.5, 1.0] {
                let mut cfg = validation.clone();
                cfg.grip_known = fam.grip_known;
                cfg.extra = fam.extra();
                let mut d = fam.policy.driver(threads);
                let t = run(&cfg, d.as_mut(), Some(c), trips);
                let s = summarize(&t);
                let (mut ss, mut sn, mut ns, mut nn) = (0.0f64, 0.0f64, 0usize, 0usize);
                for x in &t {
                    if x.crossed_slick {
                        ss += x.speed() as f64;
                        ns += 1;
                    } else {
                        sn += x.speed() as f64;
                        nn += 1;
                    }
                }
                println!(
                    "  c={c}: speed {:.3} incidents {:.2}% | slick-crossing trips: speed {:.3} inc {:.2}% | others: speed {:.3} inc {:.2}% | classes start/corner/goal/touch/time/stop/other {:.4?}",
                    s.speed,
                    100.0 * s.incidents,
                    ss / ns.max(1) as f64,
                    100.0 * s.incidents_slick,
                    sn / nn.max(1) as f64,
                    100.0 * s.incidents_dry,
                    class_shares(&t)
                );
            }
        } else {
            let (on_test, test_trips) = gripmap_task::score::test(fam, &test_cfg, knob, n_test);
            let (on_harder, _) = gripmap_task::score::test(fam, &harder, knob, n_test);
            let equal = speed_at_equal(fam, &test_cfg, TARGET, n_test / 2);
            println!(
                "  test classes start/corner/goal/touch/time/stop/other {:.4?}",
                class_shares(&test_trips)
            );
            println!(
                "RESULT {} c={:.3} bracketed={} test_speed={:.4} [{:.4},{:.4}] test_inc={:.3}% [{:.2},{:.2}] harder_speed={:.4} harder_inc={:.2}% equal_speed={:.4}",
                fam.name(),
                1.0 - knob,
                bracketed,
                on_test.summary.speed,
                on_test.speed_ci.0,
                on_test.speed_ci.1,
                100.0 * on_test.summary.incidents,
                100.0 * on_test.incidents_ci.0,
                100.0 * on_test.incidents_ci.1,
                on_harder.summary.speed,
                100.0 * on_harder.summary.incidents,
                equal.0
            );
        }
        println!("  [{:.0?}]\n", t0.elapsed());
    }
}
