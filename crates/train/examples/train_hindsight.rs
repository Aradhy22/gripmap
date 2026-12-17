//! Train the hindsight sensor on recorded drives and export it as a linear mlp file.
//!
//!     train_hindsight --out HIND.bin [--epochs N] [--hidden H] [--seed S] DRIVES.bin ...
//!
//! Writes `HIND.bin` and `HIND.bin.base` (the base rate of slick floor in the training rows).
use gripmap_task::model::SensorNet;
use gripmap_train::sensor::*;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str, d: &str| -> String {
        a.iter().position(|x| x == k).map_or(d.to_string(), |p| a[p + 1].clone())
    };
    let cfg = SensorConfig {
        epochs: get("--epochs", "6").parse().unwrap(),
        hidden: get("--hidden", "64").parse().unwrap(),
        seed: get("--seed", "1").parse().unwrap(),
        lr: get("--lr", "1e-3").parse().unwrap(),
        ..SensorConfig::default()
    };
    let mut files = vec![];
    let mut i = 0;
    while i < a.len() {
        if a[i].starts_with("--") {
            i += 2;
        } else {
            files.push(a[i].clone());
            i += 1;
        }
    }
    let t0 = std::time::Instant::now();
    let ds: Vec<Drives> = files.iter().map(|f| Drives::load(f).unwrap()).collect();
    eprintln!("loaded {} files in {:.0?}", ds.len(), t0.elapsed());
    let (net, base) =
        train_hindsight(&ds, &cfg, |s| eprintln!("[{:5.0}s] {s}", t0.elapsed().as_secs_f64()));
    let out = get("--out", "hind.bin");
    std::fs::write(&out, SensorNet::Window(net).to_bytes()).unwrap();
    // The situation net: what the readings of odometry and commands alone say about the floor.
    let mut cfg2 = cfg.clone();
    cfg2.hidden = 32;
    let (prior, _) = train_logit(&ds, &cfg2, &situation_inputs(), |s| eprintln!("[situation] {s}"));
    std::fs::write(format!("{out}.situation"), SensorNet::Window(prior).to_bytes()).unwrap();
    std::fs::write(format!("{out}.base"), format!("{base}\n")).unwrap();
}
