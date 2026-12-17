//! How fast are 64 worlds of 40 robots that drive at random and collide?
//!
//! `cargo run --release -p gripmap-sim --example fleet_speed`
//!
//! Commands change every 0.5 to 2 s, so robots meet often. Prints, for 1, 4, 8
//! and 16 threads, robot control steps per second (each is 20 physics steps of
//! 1 ms), in total and per thread, and the contacts per second. Then one more
//! single-thread run with timers on says where the time goes.

use gripmap_sim::world::{RandomDriver, WorldConfig, Worlds};
use gripmap_sim::{CONTROL_STEP, Split, variety};
use std::time::Instant;

/// Resident memory of this process, MB.
fn rss_mb() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok())
        .map_or(0.0, |kb| kb / 1024.0)
}

struct Case {
    worlds: usize,
    robots: usize,
    robot_contacts: bool,
}

fn run(
    case: &Case,
    threads: usize,
    seconds: f64,
    profile: bool,
) -> (f64, f64, f64, Option<(f64, f64)>) {
    let before = rss_mb();
    let configs = (0..case.worlds as u64)
        .map(|i| WorldConfig {
            robots: case.robots,
            seed: variety::world_seed(1, Split::Train, i),
            split: Split::Train,
            hall: None,
            robot_contacts: case.robot_contacts,
            puddles: true,
        })
        .collect();
    let mut worlds = Worlds::new(configs, threads);
    if threads == 1 && !profile {
        println!("  memory of {} worlds: {:.0} MB", case.worlds, rss_mb() - before);
    }
    if profile {
        for w in worlds.worlds_mut() {
            w.set_profile(true);
        }
    }
    let mut driver = RandomDriver::new(5, worlds.robot_count());
    for _ in 0..10 {
        worlds.step(driver.commands());
    }
    let (mut steps, mut contacts) = (0u64, 0u64);
    let start = Instant::now();
    while start.elapsed().as_secs_f64() < seconds || steps < 5 {
        worlds.step(driver.commands());
        contacts += worlds.worlds().iter().map(|w| w.contacts().len() as u64).sum::<u64>();
        steps += 1;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let robot_steps = steps as f64 * worlds.robot_count() as f64;
    let shares = profile.then(|| {
        let (c, f) = worlds
            .worlds()
            .iter()
            .fold((0, 0), |(c, f), w| (c + w.timing().contact_ns, f + w.timing().floor_ns));
        let total = elapsed * 1e9;
        (c as f64 / total, f as f64 / total)
    });
    (
        robot_steps / elapsed,
        contacts as f64 / elapsed,
        steps as f64 * CONTROL_STEP as f64 * case.worlds as f64 / elapsed,
        shares,
    )
}

fn main() {
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    // `fleet_speed 1 16` runs just those thread counts, and no timed run.
    let wanted: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let counts = if wanted.is_empty() { vec![1, 4, 8, 16] } else { wanted.clone() };
    println!("random commands every 0.5-2 s; {available} hardware threads");
    let cases = [
        Case { worlds: 64, robots: 40, robot_contacts: true },
        Case { worlds: 256, robots: 10, robot_contacts: false },
    ];
    for case in &cases {
        println!(
            "{} worlds x {} robots, robots {} each other",
            case.worlds,
            case.robots,
            if case.robot_contacts { "hit" } else { "pass through" }
        );
        println!(
            "{:>7} {:>16} {:>16} {:>16} {:>14}",
            "threads", "robot steps/s", "per thread", "contacts/s", "sim s per s"
        );
        for &threads in &counts {
            let (rate, contacts, simulated, _) = run(case, threads, 4.0, false);
            println!(
                "{threads:>7} {rate:>16.0} {:>16.0} {contacts:>16.0} {simulated:>14.0}",
                rate / threads as f64
            );
        }
    }
    if !wanted.is_empty() {
        return;
    }
    let (rate, _, _, shares) = run(&cases[0], 1, 4.0, true);
    let (contact, floor) = shares.unwrap();
    println!(
        "one thread with timers on, 64 x 40 ({rate:.0} robot steps/s): contact handling {:.1} %, floor lookups {:.1} %, rest (physics, controller) {:.1} %",
        100.0 * contact,
        100.0 * floor,
        100.0 * (1.0 - contact - floor)
    );
}
