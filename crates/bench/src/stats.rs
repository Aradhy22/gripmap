//! Pooling over seeds and the bootstrap, exactly as `crates/train/examples/compare_p5.rs` does it
//! (so that intervals of the published table can be reproduced): seeds are drawn with replacement,
//! then worlds with replacement for each drawn seed; 2000 rounds, generator seed 12345.

use gripmap_task::{Incident, Trip};

/// Per world: (trips, sum of trip speeds, incidents).
pub type Rows = Vec<[f64; 3]>;

/// Per-world sums of a run, in the order and with the arithmetic of `score_p5`.
pub fn world_rows(trips: &[Trip], worlds: usize) -> Rows {
    let mut acc = vec![[0.0f64; 3]; worlds];
    for t in trips {
        let w = t.world;
        acc[w][0] += 1.0;
        acc[w][1] += t.speed() as f64;
        acc[w][2] += (t.incident != Incident::None) as u8 as f64;
    }
    acc
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

fn stat(rows: &[Rows], draws: &[(usize, Vec<usize>)]) -> (f64, f64) {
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

/// Pooled speed and incident share of a driver (one `Rows` per seed) with 95% intervals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pooled {
    pub speed: f64,
    pub speed_ci: (f64, f64),
    pub incidents: f64,
    pub incidents_ci: (f64, f64),
    pub trips: f64,
}

/// `seeds`: the largest number of seeds of any driver of the table (draws are shared, as in the
/// published table where it was 3); `worlds`: worlds per run.
pub fn pool_all(drivers: &[Vec<Rows>], seeds: usize, worlds: usize, rounds: usize) -> Vec<Pooled> {
    let mut rng = Lcg(12345);
    let draws: Vec<Vec<(usize, Vec<usize>)>> = (0..rounds)
        .map(|_| {
            (0..seeds)
                .map(|_| (rng.next(seeds), (0..worlds).map(|_| rng.next(worlds)).collect()))
                .collect()
        })
        .collect();
    let all: Vec<(usize, Vec<usize>)> = (0..seeds).map(|s| (s, (0..worlds).collect())).collect();
    drivers
        .iter()
        .map(|rows| {
            let (speed, incidents) = stat(rows, &all);
            let (mut sps, mut incs) = (vec![], vec![]);
            for d in &draws {
                let (s, i) = stat(rows, d);
                sps.push(s);
                incs.push(i);
            }
            let trips = rows.iter().flat_map(|r| r.iter().map(|w| w[0])).sum();
            Pooled { speed, speed_ci: ci(sps), incidents, incidents_ci: ci(incs), trips }
        })
        .collect()
}
