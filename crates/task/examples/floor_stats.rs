//! What the mopping makes of the floor: how long stretches stay wet, how slippery they are,
//! and how much of the aisle is wet.
//!
//!     cargo run --release -p gripmap-task --example floor_stats
use gripmap_task::*;

fn main() {
    let cfg = TaskConfig::validation(48, 10);
    let env = TaskEnv::new(cfg);
    let (mut n, mut slick, mut lengths) = (0usize, 0usize, Vec::new());
    let mut hist = [0usize; 10];
    let mut drying = Vec::new();
    let (mut wet_area, mut free_area) = (0.0f64, 0.0f64);
    for w in 0..env.worlds() {
        let (world, _) = env.world_of(w * env.robots_per_world());
        drying.push(world.floor().drying_time);
        let hall = world.hall();
        free_area += (hall.size.0 * hall.size.1) as f64
            - hall.solids.iter().map(|r| ((r.x1 - r.x0) * (r.y1 - r.y0)) as f64).sum::<f64>();
        for m in env.mops(w) {
            let (cx, cy) = ((m.x0 + m.x1) / 2.0, (m.y0 + m.y1) / 2.0);
            let wetness = world.floor().wetness(cx, cy, 0.0);
            n += 1;
            lengths.push((m.x1 - m.x0).max(m.y1 - m.y0));
            if wetness > 0.3 {
                slick += 1;
                wet_area += ((m.x1 - m.x0) * (m.y1 - m.y0)) as f64;
                for r in 0..env.robots_per_world() {
                    let g = env.oracle(w * env.robots_per_world() + r).grip(cx, cy);
                    hist[((g * 10.0) as usize).min(9)] += 1;
                }
            }
        }
    }
    // Share of the free floor that is wet and slick, by sampling.
    let mut rng = gripmap_sim::rng::Rng::new(3);
    let (mut free, mut wet, mut slick_floor) = (0usize, 0usize, 0usize);
    for w in 0..env.worlds() {
        let (world, _) = env.world_of(w * env.robots_per_world());
        for _ in 0..4000 {
            let (x, y) = (rng.range(-12.0, 12.0), rng.range(-8.0, 8.0));
            if world.hall().clearance(x, y) < 0.5 {
                continue;
            }
            free += 1;
            wet += (world.floor().wetness(x, y, 0.0) > 0.3) as usize;
            slick_floor += (world.floor().wetness(x, y, 0.0) > 0.3
                && env.oracle(w * env.robots_per_world()).grip(x, y) < 0.3)
                as usize;
        }
    }
    println!(
        "of the free floor (0.5 m from solids): {:.0}% wet (> 0.3), {:.0}% wet and slick (grip < 0.3) for robot 0 of each world",
        100.0 * wet as f32 / free as f32,
        100.0 * slick_floor as f32 / free as f32
    );
    let total: usize = hist.iter().sum();
    let mean_tau = drying.iter().sum::<f32>() / drying.len() as f32;
    println!(
        "{} worlds, {n} stretches in memory, {slick} of them wet (> 0.3) at the start: {:.1} per world",
        env.worlds(),
        slick as f32 / env.worlds() as f32
    );
    println!(
        "mean length of a stretch {:.1} m; stretch rectangles add up to {:.0}% of the free floor area (they overlap: busy junctions are mopped again and again)",
        lengths.iter().sum::<f32>() / lengths.len() as f32,
        100.0 * wet_area / free_area
    );
    println!(
        "drying time {:.0} s on average (60 to 600): a stretch stays above 0.3 wetness for 1.2 x that = {:.0} s, a trip lasts about 15 s",
        mean_tau,
        1.2 * mean_tau
    );
    println!(
        "grip (friction coefficient) of the robots' tyres at the middle of wet stretches, bins of 0.1:"
    );
    for (i, h) in hist.iter().enumerate() {
        println!(
            "  {:.1}-{:.1}: {:>5.1}%",
            i as f32 / 10.0,
            (i + 1) as f32 / 10.0,
            100.0 * *h as f32 / total as f32
        );
    }
}
