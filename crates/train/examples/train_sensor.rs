#![allow(clippy::needless_range_loop)]
//! Train a grip sensor on recorded drives and export it (see `sensor.rs`).
//!
//!     train_sensor --kind window|gru --data DRIVES.bin --out SENSOR.bin [--epochs N] [--seed S]
//!                  [--gru H] [--hidden H] [--seq L] [--lr x]
use gripmap_train::sensor::*;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str, d: &str| -> String {
        a.iter().position(|x| x == k).map_or(d.to_string(), |p| a[p + 1].clone())
    };
    let mut cfg = SensorConfig::default();
    cfg.epochs = get("--epochs", &cfg.epochs.to_string()).parse().unwrap();
    cfg.seed = get("--seed", "1").parse().unwrap();
    cfg.gru = get("--gru", &cfg.gru.to_string()).parse().unwrap();
    cfg.hidden = get("--hidden", &cfg.hidden.to_string()).parse().unwrap();
    cfg.seq = get("--seq", &cfg.seq.to_string()).parse().unwrap();
    cfg.gru_window = get("--gru-window", "0").parse().unwrap();
    cfg.lr = get("--lr", &cfg.lr.to_string()).parse().unwrap();
    let kind = get("--kind", "window");
    let t0 = std::time::Instant::now();
    let d = Drives::load(&get("--data", "")).unwrap();
    eprintln!("loaded {} robots x {} steps in {:.0?}", d.robots, d.steps, t0.elapsed());
    let log = |s: String| eprintln!("[{:5.0}s] {s}", t0.elapsed().as_secs_f64());
    let model = match kind.as_str() {
        "window" => train_window(&d, &cfg, log),
        "gru" => train_gru(&d, &cfg, log),
        k => panic!("kind {k}"),
    };
    let out = get("--out", "sensor.bin");
    std::fs::write(&out, model.to_bytes()).unwrap();
    // The prior of the tyre factors (mean and deviation of the logarithms over the training
    // robots), for the fusion over time.
    let (ym, ys) = target_stats(&d);
    std::fs::write(format!("{out}.prior"), format!("{} {} {} {}\n", ym[1], ys[1], ym[2], ys[2]))
        .unwrap();
}
