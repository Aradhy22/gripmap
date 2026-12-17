//! Speed of the environment: robot steps (10 Hz) per second, all threads.
use gripmap_task::rules::*;
use gripmap_task::*;
fn main() {
    let threads: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(16);
    let t = std::time::Instant::now();
    let mut env = TaskEnv::new(TaskConfig {
        worlds: 256,
        robots_per_world: 10,
        threads,
        ..TaskConfig::default()
    });
    println!("built 256 worlds in {:.1?}", t.elapsed());
    let mut acts = vec![0.0f32; env.len() * ACTIONS];
    for (k, a) in acts.iter_mut().enumerate() {
        *a = if k % 2 == 0 { 0.3 } else { 0.0 };
    }
    let steps = 100;
    let t = std::time::Instant::now();
    for _ in 0..steps {
        env.step(&acts);
    }
    let s = t.elapsed().as_secs_f64();
    let n = (env.len() * steps) as f64;
    println!(
        "env alone: {:.0} robot steps/s at 10 Hz = {:.0} control steps/s ({threads} threads)",
        n / s,
        5.0 * n / s
    );
    let mut d = BlindRules::new(A_PARAMS);
    let t = std::time::Instant::now();
    for _ in 0..steps {
        d.act(&env, &mut acts);
        env.step(&acts);
    }
    let s = t.elapsed().as_secs_f64();
    println!("with the rules A (driver on one thread): {:.0} robot steps/s", n / s);
}
