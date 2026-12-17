//! Tables and paired differences from the per-world files of `score_p5`.
//!
//!     compare_p5 [--tag chosen|eq0.01|...] [--settled] [--rounds N]
//!                NAME=F1.tsv,F2.tsv,F3.tsv ... [--diff A-B ...]
//!
//! A driver is one file per seed (one file if it has no seeds). Intervals (95%) are by
//! bootstrap over seeds and worlds: seeds are drawn with replacement, then worlds with
//! replacement for each; a difference uses the same draws for both drivers (the same test
//! worlds), so it is paired by world and seed.
use std::collections::HashMap;

type Rows = Vec<Vec<[f64; 3]>>; // seed -> world -> (trips, sum speed, incidents)

fn load(path: &str, tag: &str, settled: bool) -> Vec<[f64; 3]> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut v = vec![];
    for l in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = l.split('\t').collect();
        if f[0] != tag {
            continue;
        }
        let x: Vec<f64> = f[2..].iter().map(|s| s.parse().unwrap()).collect();
        v.push(if settled { [x[3], x[4], x[5]] } else { [x[0], x[1], x[2]] });
    }
    assert!(!v.is_empty(), "{path}: no rows with tag {tag}");
    v
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

fn stat(rows: &Rows, draws: &[(usize, Vec<usize>)]) -> (f64, f64) {
    let (mut n, mut s, mut i) = (0.0, 0.0, 0.0);
    for (seed, worlds) in draws {
        let r = &rows[seed % rows.len()];
        for &w in worlds {
            n += r[w][0];
            s += r[w][1];
            i += r[w][2];
        }
    }
    (s / n.max(1.0), i / n.max(1.0))
}

fn ci(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(|a, b| a.total_cmp(b));
    (v[v.len() * 25 / 1000], v[v.len() * 975 / 1000])
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mut tag, mut settled, mut rounds) = ("chosen".to_string(), false, 2000usize);
    let mut drivers: Vec<(String, Rows)> = vec![];
    let mut diffs = vec![];
    let mut i = 0;
    let mut pending: Vec<(String, String)> = vec![];
    while i < a.len() {
        match a[i].as_str() {
            "--tag" => (tag, i) = (a[i + 1].clone(), i + 1),
            "--settled" => settled = true,
            "--rounds" => (rounds, i) = (a[i + 1].parse().unwrap(), i + 1),
            "--diff" => (diffs.push(a[i + 1].clone()), i += 1).1,
            s => {
                let (n, f) = s.split_once('=').expect("NAME=files");
                pending.push((n.into(), f.into()));
            }
        }
        i += 1;
    }
    for (n, f) in pending {
        let rows: Rows = f.split(',').map(|p| load(p, &tag, settled)).collect();
        drivers.push((n, rows));
    }
    let idx: HashMap<&str, usize> =
        drivers.iter().enumerate().map(|(k, d)| (d.0.as_str(), k)).collect();
    let (seeds, worlds) =
        (drivers.iter().map(|d| d.1.len()).max().unwrap_or(1), drivers[0].1[0].len());
    let mut rng = Lcg(12345);
    // draws shared by all drivers; a driver with fewer seeds uses seed % len
    let draws: Vec<Vec<(usize, Vec<usize>)>> = (0..rounds)
        .map(|_| {
            (0..seeds)
                .map(|_| (rng.next(seeds), (0..worlds).map(|_| rng.next(worlds)).collect()))
                .collect()
        })
        .collect();
    let all: Vec<(usize, Vec<usize>)> = (0..seeds).map(|s| (s, (0..worlds).collect())).collect();
    println!(
        "tag {tag}{} ({} seeds x {} worlds)",
        if settled { ", settled part" } else { "" },
        seeds,
        worlds
    );
    for (n, rows) in &drivers {
        let (sp, inc) = stat(rows, &all);
        let (mut sps, mut incs) = (vec![], vec![]);
        for d in &draws {
            let (s, i) = stat(rows, d);
            sps.push(s);
            incs.push(i);
        }
        let per_seed: Vec<String> = (0..rows.len())
            .map(|s| format!("{:.3}", stat(rows, &[(s, (0..worlds).collect())]).0))
            .collect();
        let (c1, c2) = (ci(sps), ci(incs));
        println!(
            "{n:<12} speed {sp:.4} [{:.4},{:.4}]  incidents {:.2}% [{:.2},{:.2}]  seeds {}",
            c1.0,
            c1.1,
            100.0 * inc,
            100.0 * c2.0,
            100.0 * c2.1,
            per_seed.join(" ")
        );
    }
    for d in diffs {
        let (x, y) = d.split_once('-').expect("A-B");
        let (rx, ry) = (&drivers[idx[x]].1, &drivers[idx[y]].1);
        let point = stat(rx, &all).0 - stat(ry, &all).0;
        let v: Vec<f64> = draws.iter().map(|d| stat(rx, d).0 - stat(ry, d).0).collect();
        let c = ci(v);
        println!(
            "difference {x} - {y}: {:+.4} m/s, 95% interval [{:+.4}, {:+.4}]{}",
            point,
            c.0,
            c.1,
            if c.0 > 0.0 {
                "  -> above zero"
            } else if c.1 < 0.0 {
                "  -> below zero"
            } else {
                "  -> contains zero"
            }
        );
    }
}
