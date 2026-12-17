//! Scripted traffic: statistics of 10 simulated minutes of a fleet in random halls.
//!
//! `cargo run --release -p gripmap-sim --example traffic [robots=40] [seeds=10] [minutes=10]`
//! Set `TRAFFIC_SVG=1` to write pictures of the final state to target/traffic_debug/.

use gripmap_sim::variety::{Split, world_seed};
use gripmap_sim::world::{World, WorldConfig};
use gripmap_sim::{CONTROL_STEP, FleetStats, Traffic};
use std::fmt::Write;
use std::time::Instant;

fn svg(world: &World, traffic: &Traffic, stats: &FleetStats, path: &str) {
    let hall = world.hall();
    let (w, h) = hall.size;
    let k = 40.0;
    let mut s = String::new();
    let _ = write!(
        s,
        "<svg xmlns='http://www.w3.org/2000/svg' width='{}' height='{}' viewBox='{} {} {} {}'>",
        w * k,
        h * k,
        -w / 2.0,
        -h / 2.0,
        w,
        h
    );
    let _ = write!(
        s,
        "<rect x='{}' y='{}' width='{w}' height='{h}' fill='white'/>",
        -w / 2.0,
        -h / 2.0
    );
    for r in &hall.solids {
        let _ = write!(
            s,
            "<rect x='{}' y='{}' width='{}' height='{}' fill='#999'/>",
            r.x0,
            -r.y1,
            r.x1 - r.x0,
            r.y1 - r.y0
        );
    }
    for (i, r) in world.robots().iter().enumerate() {
        let late = stats.stopped_time(i) > 5.0;
        let col = if r.battery.cut_off {
            "black"
        } else if late {
            "red"
        } else {
            "#38c"
        };
        let route: Vec<String> =
            traffic.route(i).iter().map(|p| format!("{:.2},{:.2}", p.0, -p.1)).collect();
        let _ = write!(
            s,
            "<polyline points='{}' fill='none' stroke='{col}' stroke-width='0.03' opacity='0.5'/>",
            route.join(" ")
        );
        let g = traffic.goal(i);
        let _ = write!(s, "<circle cx='{}' cy='{}' r='0.1' fill='{col}'/>", g.0, -g.1);
        let _ = write!(
            s,
            "<g transform='translate({} {}) rotate({})'><rect x='-0.38' y='-0.3' width='0.76' height='0.6' fill='{col}' opacity='0.7'/><line x1='0' y1='0' x2='0.38' y2='0' stroke='white' stroke-width='0.05'/></g><text x='{}' y='{}' font-size='0.3'>{i}</text>",
            r.x,
            -r.y,
            -r.yaw.to_degrees(),
            r.x,
            -r.y - 0.4
        );
    }
    s.push_str("</svg>");
    std::fs::write(path, s).unwrap();
}

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let robots = args.first().copied().unwrap_or(40);
    let seeds = args.get(1).copied().unwrap_or(10);
    let minutes = args.get(2).copied().unwrap_or(10) as f32;
    let draw = std::env::var("TRAFFIC_SVG").is_ok();
    if draw {
        std::fs::create_dir_all("target/traffic_debug").unwrap();
    }
    println!("{robots} robots, {minutes} min, split Train");
    println!(
        "{:>4} {:>9} {:>7} {:>8} {:>9} {:>9} {:>8} {:>7} {:>6} {:>6} {:>6} {:>8}",
        "seed",
        "goals/r/m",
        "speed",
        "blk%max",
        "ever_blk",
        "cont/r/m",
        "peak N",
        "no-goal",
        "aband",
        "wait%",
        "dwell%",
        "us/rstep"
    );
    let (mut total_cost, mut total_steps) = (0.0f64, 0u64);
    for s in 0..seeds as u64 {
        let seed = world_seed(7, Split::Train, s);
        let mut world = World::new(WorldConfig {
            robots,
            seed,
            split: Split::Train,
            hall: None,
            robot_contacts: true,
            puddles: true,
        });
        let mut traffic = Traffic::new(&world, seed ^ 0x55);
        let mut stats = FleetStats::new(robots);
        let steps = (minutes * 60.0 / CONTROL_STEP) as u64;
        let mut cost = 0.0f64;
        for _ in 0..steps {
            let t = Instant::now();
            let cmds = traffic.commands(&world).to_vec();
            cost += t.elapsed().as_secs_f64();
            world.step(&cmds);
            stats.observe(&world, &traffic);
        }
        println!(
            "       contacts per robot-minute: robot {:.2}, solid/wall {:.2}",
            stats.robot_contacts as f32 / (robots as f32 * minutes),
            stats.solid_contacts as f32 / (robots as f32 * minutes)
        );
        total_cost += cost;
        total_steps += steps * robots as u64;
        let never: Vec<usize> = (0..robots).filter(|&i| traffic.robot_goals(i) == 0).collect();
        println!(
            "{s:>4} {:>9.2} {:>7.2} {:>8.1} {:>9} {:>9.2} {:>8.0} {:>7} {:>6} {:>6.1} {:>6.1} {:>8.2}",
            traffic.goals_reached() as f32 / (robots as f32 * minutes),
            stats.mean_moving_speed(),
            100.0 * stats.max_blocked_share,
            stats.ever_blocked.iter().filter(|&&b| b).count(),
            stats.contacts_per_robot_minute(),
            stats.peak_force,
            never.len(),
            traffic.goals_abandoned(),
            100.0 * stats.waiting_steps as f64 / (steps * robots as u64) as f64,
            100.0 * stats.dwell_steps as f64 / (steps * robots as u64) as f64,
            cost / (steps * robots as u64) as f64 * 1e6
        );
        for &i in &never {
            let r = world.robot(i);
            println!(
                "       robot {i} never reached a goal: at ({:.1},{:.1}) battery cut off {} soc {:.2}, stopped {:.0} s, waiting for {:?}",
                r.x,
                r.y,
                r.battery.cut_off,
                r.battery.soc,
                stats.stopped_time(i),
                traffic.waiting_for(i)
            );
        }
        if draw {
            svg(&world, &traffic, &stats, &format!("target/traffic_debug/n{robots}_seed{s}.svg"));
        }
    }
    println!("driver cost: {:.2} us per robot control step", total_cost / total_steps as f64 * 1e6);
}
