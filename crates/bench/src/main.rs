use gripmap_bench::driver::{self, ExecFailure, Spec};
use gripmap_bench::protocol::{Misbehave, Timeouts, serve};
use gripmap_bench::{scoring, table};
use std::io::Write;

const USAGE: &str = "\
gripmap-bench: the benchmark of the mopped-floor task (docs/BENCHMARK.md)

  gripmap-bench table [--quick] [--threads N] [--out FILE] [--models DIR] [--only NAME,...] [--trips N] [--revalidate]
      Measure the published results table again and say whether each line agrees.
  gripmap-bench score DRIVER [--threads N] [--out FILE] [--val-trips N] [--test-trips N] [--worlds N] [--exec-timeout S]
  gripmap-bench score --exec \"python3 my_driver.py\" [...]
      The whole protocol: caution curve on validation worlds, setting for 1% incidents, one run on test worlds.
      DRIVER: A, F0, A+ (built in), or a policy file FILE[:known][:gN].
  gripmap-bench serve FILE[:known]      host a policy file as an external driver (protocol check, reference)
  gripmap-bench selftest-driver MODE    drivers that misbehave on purpose (for the tests)
";

fn main() {
    std::panic::set_hook(Box::new(|info| {
        if info.payload().downcast_ref::<ExecFailure>().is_none() {
            eprintln!("{info}");
        }
    }));
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = std::panic::catch_unwind(|| real_main(args));
    match result {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
        Err(p) => {
            if let Some(f) = p.downcast_ref::<ExecFailure>() {
                eprintln!("error: {}", f.0);
            } else {
                eprintln!("error: internal failure");
            }
            std::process::exit(2);
        }
    }
}

fn value(a: &[String], i: &mut usize) -> Result<String, String> {
    *i += 1;
    a.get(*i).cloned().ok_or_else(|| format!("{} needs a value", a[*i - 1]))
}

fn num<T: std::str::FromStr>(s: String, what: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("{what}: not a number: {s}"))
}

fn real_main(a: Vec<String>) -> Result<(), String> {
    match a.first().map(String::as_str) {
        Some("table") => cmd_table(&a[1..]),
        Some("score") => cmd_score(&a[1..]),
        Some("serve") => cmd_serve(&a[1..]),
        Some("selftest-driver") => {
            let mode = a.get(1).cloned().unwrap_or_default();
            selftest(&mode)
        }
        _ => {
            print!("{USAGE}");
            Ok(())
        }
    }
}

fn cmd_table(a: &[String]) -> Result<(), String> {
    let (mut quick, mut threads, mut out, mut models) =
        (false, 4usize, None, driver::default_models_dir());
    let (mut only, mut trips, mut revalidate) = (None::<Vec<String>>, None, false);
    let (mut settings_only, mut settings_fast) = (false, false);
    let mut i = 0;
    while i < a.len() {
        match a[i].as_str() {
            "--quick" => quick = true,
            "--revalidate" => revalidate = true,
            "--settings-fast" => settings_fast = true,
            "--settings-only" => (revalidate, settings_only) = (true, true),
            "--threads" => threads = num(value(a, &mut i)?, "--threads")?,
            "--out" => out = Some(value(a, &mut i)?),
            "--models" => models = value(a, &mut i)?,
            "--trips" => trips = Some(num(value(a, &mut i)?, "--trips")?),
            "--only" => only = Some(value(a, &mut i)?.split(',').map(String::from).collect()),
            x => return Err(format!("unknown option {x}")),
        }
        i += 1;
    }
    let mut o = table::TableOptions::new(quick, threads, models);
    o.revalidate = revalidate;
    o.settings_only = settings_only;
    o.settings_fast = settings_fast;
    if let Some(t) = trips {
        o.trips = t;
    }
    if quick {
        eprintln!(
            "quick run: {} worlds and {} trips per run instead of 64 worlds and {} (published)",
            o.worlds,
            o.trips,
            table::FULL_TRIPS
        );
    }
    let rep = table::run(&o, only.as_deref(), &mut |s| eprintln!("{s}"))?;
    print!("{}", rep.text);
    if let Some(f) = out {
        std::fs::write(&f, &rep.text).map_err(|e| format!("{f}: {e}"))?;
        eprintln!("written to {f}");
    }
    if rep.differing > 0 {
        eprintln!("{} line(s) of the table do not agree", rep.differing);
    }
    Ok(())
}

fn cmd_score(a: &[String]) -> Result<(), String> {
    let mut o = scoring::ScoreOptions::default();
    let (mut spec, mut out, mut models) =
        (None::<Spec>, None::<String>, driver::default_models_dir());
    let mut timeouts = Timeouts::default();
    let mut i = 0;
    while i < a.len() {
        match a[i].as_str() {
            "--exec" => spec = Some(Spec::Exec { command: value(a, &mut i)? }),
            "--threads" => o.threads = num(value(a, &mut i)?, "--threads")?,
            "--out" => out = Some(value(a, &mut i)?),
            "--models" => models = value(a, &mut i)?,
            "--val-trips" => o.val_trips = num(value(a, &mut i)?, "--val-trips")?,
            "--test-trips" => o.test_trips = num(value(a, &mut i)?, "--test-trips")?,
            "--worlds" => o.worlds = num(value(a, &mut i)?, "--worlds")?,
            "--exec-timeout" => timeouts.step = num(value(a, &mut i)?, "--exec-timeout")?,
            x if x.starts_with("--") => return Err(format!("unknown option {x}")),
            x => {
                if spec.is_some() {
                    return Err(format!("more than one driver: {x}"));
                }
                spec = Some(Spec::parse(x));
            }
        }
        i += 1;
    }
    let spec =
        spec.ok_or("score needs a driver: a policy file, A, F0, A+, or --exec \"command\"")?;
    let spec_text = match &spec {
        Spec::Exec { command } => format!("exec: {command}"),
        Spec::Rules(r) => format!("built-in: {r}"),
        Spec::Policy { path, known, group } => {
            format!(
                "policy file: {path}{}{}",
                if *known { " known" } else { "" },
                group.map_or(String::new(), |g| format!(" group={g}"))
            )
        }
    };
    let fam = driver::family(&spec, o.threads, &models, timeouts)?;
    let res = scoring::run(fam.as_ref(), &o, &mut |s| eprintln!("{s}"));
    let t = &res.test;
    println!(
        "{}: speed {:.3} m/s [{:.3}, {:.3}] at {:.2}% incidents [{:.2}, {:.2}] on {} test trips; caution setting {:.3}{}",
        res.name,
        t.summary.speed,
        t.speed_ci.0,
        t.speed_ci.1,
        100.0 * t.summary.incidents,
        100.0 * t.incidents_ci.0,
        100.0 * t.incidents_ci.1,
        t.summary.trips,
        1.0 - res.knob,
        if res.bracketed { "" } else { " (1% NOT bracketed on validation worlds)" }
    );
    let file = out.unwrap_or_else(|| format!("score_{}.json", res.name));
    std::fs::write(&file, scoring::to_json(&res, &spec_text, &o))
        .map_err(|e| format!("{file}: {e}"))?;
    println!("result written to {file}");
    Ok(())
}

fn cmd_serve(a: &[String]) -> Result<(), String> {
    let spec = a.first().ok_or("serve needs a policy file")?;
    let (path, known) = match spec.strip_suffix(":known") {
        Some(p) => (p, true),
        None => (spec.as_str(), false),
    };
    let (hello, mut d) = driver::host_for(path, known)?;
    let (stdin, stdout) = (std::io::stdin(), std::io::stdout());
    serve(&hello, d.as_mut(), &mut stdin.lock(), &mut std::io::BufWriter::new(stdout.lock()))
}

/// Drivers that fail in one defined way (hello and then): used by the tests.
fn selftest(mode: &str) -> Result<(), String> {
    use gripmap_bench::protocol::Hello;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let hello = Hello { name: format!("selftest_{mode}"), window: 0, grip_known: false };
    match mode {
        "silent" => {
            // Says nothing, never exits.
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        }
        "exit_at_start" => {
            eprintln!("selftest driver: exiting before hello");
            std::process::exit(3);
        }
        "garbage" => {
            let _ = out.write_all(b"hello there\n");
            let _ = out.flush();
            std::thread::sleep(std::time::Duration::from_secs(5));
            Ok(())
        }
        "hang" | "exit" | "short" | "long" | "wrongstep" | "nan" | "good" | "loud" | "noread" => {
            out.write_all(hello.line().as_bytes()).map_err(|e| e.to_string())?;
            out.flush().map_err(|e| e.to_string())?;
            if mode == "noread" {
                // Never reads its input: the bench must not block writing.
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                }
            }
            let mut input = std::io::stdin().lock();
            let mut line = Vec::new();
            let mut b = [0u8; 1];
            use std::io::Read;
            while input.read(&mut b).map_err(|e| e.to_string())? == 1 && b[0] != b'\n' {
                line.push(b[0]);
            }
            let text = String::from_utf8_lossy(&line).to_string();
            let get = |k: &str| {
                text.split_whitespace()
                    .find_map(|t| t.strip_prefix(&format!("{k}="))?.parse::<usize>().ok())
                    .unwrap_or(0)
            };
            let (width, robots) = (get("obs"), get("robots"));
            let mut bytes = vec![0u8; 4 * (robots * width + robots)];
            let mut n = 0u32;
            loop {
                let mut h = [0u8; 8];
                if input.read_exact(&mut h).is_err() {
                    return Ok(());
                }
                if u32::from_le_bytes(h[..4].try_into().unwrap()) == 2 {
                    return Ok(());
                }
                input.read_exact(&mut bytes).map_err(|e| e.to_string())?;
                let step = u32::from_le_bytes(h[4..].try_into().unwrap());
                let mut reply = Vec::new();
                let push = |r: &mut Vec<u8>, s: u32, count: usize, v: f32| {
                    r.extend_from_slice(&s.to_le_bytes());
                    for _ in 0..count {
                        r.extend_from_slice(&v.to_le_bytes());
                    }
                };
                match (mode, n) {
                    ("hang", 2) => loop {
                        std::thread::sleep(std::time::Duration::from_secs(1));
                    },
                    ("exit", 2) => {
                        eprintln!("selftest driver: crashing at step 2");
                        std::process::exit(7);
                    }
                    ("short", 2) => push(&mut reply, step, robots * 2 - 1, 0.1),
                    ("long", 2) => push(&mut reply, step, robots * 2 + 3, 0.1),
                    ("wrongstep", 2) => push(&mut reply, step + 5, robots * 2, 0.1),
                    ("nan", 2) => push(&mut reply, step, robots * 2, f32::NAN),
                    _ => push(&mut reply, step, robots * 2, 0.1),
                }
                out.write_all(&reply).map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
                n += 1;
            }
        }
        _ => {
            let _ = Misbehave { mode: mode.into() };
            Err(format!("unknown selftest mode {mode}"))
        }
    }
}
