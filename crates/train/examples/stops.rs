//! Speed at the moment a protective stop is triggered, for stops that failed and for all stops.
//!     stops FILE[:known] CAUTION
use gripmap_task::policy::{Policy, PolicyDriver};
use gripmap_task::*;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (file, known) = a[0].strip_suffix(":known").map_or((a[0].as_str(), false), |f| (f, true));
    let c: f32 = a[1].parse().unwrap();
    let mut cfg = TaskConfig::validation(64, 10);
    cfg.threads = 16;
    cfg.grip_known = known;
    let mut env = TaskEnv::new(cfg);
    env.set_caution(Some(c));
    let mut d = PolicyDriver::new(Policy::load(file).unwrap(), 16);
    let n = env.len();
    let mut acts = vec![0.0f32; n * ACTIONS];
    let mut prev = vec![0.0f32; n];
    let mut at_trigger = vec![f32::NAN; n];
    let (mut all, mut failed) = (vec![], vec![]);
    let mut speeds = vec![];
    for _ in 0..6000 {
        d.act(&env, &mut acts);
        env.step(&acts);
        for i in 0..n {
            let s = env.obs()[i * OBS + o::STOP];
            let v = env.obs()[i * OBS + o::MOTION] * 1.5;
            if s > 0.5 && prev[i] <= 0.5 {
                at_trigger[i] = v;
                all.push(v);
            }
            if s < 0.5 {
                speeds.push(v);
            }
            prev[i] = s;
        }
        for t in env.trips() {
            if t.incident == Incident::Stop && at_trigger[t.robot].is_finite() {
                failed.push(at_trigger[t.robot]);
            }
            at_trigger[t.robot] = f32::NAN;
        }
    }
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    speeds.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f32| speeds[(speeds.len() as f32 * p) as usize];
    println!(
        "c={c}: stops {} (failed {}); speed at trigger: all {:.3}, failed {:.3}; driving speed quantiles 10/50/90/99%: {:.2} {:.2} {:.2} {:.2}",
        all.len(),
        failed.len(),
        mean(&all),
        mean(&failed),
        q(0.1),
        q(0.5),
        q(0.9),
        q(0.99)
    );
}
