//! A contextual bandit with a known optimum: see context `c` (two numbers in [-1, 1]),
//! choose two actions, reward `-(a0 - c0)^2 - (a1 + c1)^2`. One step per trip. The best
//! possible return is 0 (reached by `a = (c0, -c1)`).

use super::*;
use crate::rng::Rng;

#[derive(Clone)]
pub struct Bandit {
    rng: Rng,
    c: [f32; 2],
}

impl Bandit {
    pub fn make(n: usize, seed: u64) -> Vectorised<Bandit> {
        Vectorised::new(
            (0..n).map(|i| Bandit { rng: Rng::stream(seed, 77, i as u64), c: [0.0; 2] }).collect(),
        )
    }
}

impl Robot for Bandit {
    const OBS: usize = 2;
    const PRIV: usize = 1;
    const ACT: usize = 2;
    fn reset(&mut self) {
        self.c = [self.rng.range(-0.9, 0.9), self.rng.range(-0.9, 0.9)];
    }
    fn write_obs(&self, o: &mut [f32]) {
        o.copy_from_slice(&self.c);
    }
    fn write_priv(&self, p: &mut [f32]) {
        p[0] = 0.0;
    }
    fn step(&mut self, a: &[f32]) -> Outcome {
        let r = -((a[0] - self.c[0]).powi(2) + (a[1] + self.c[1]).powi(2));
        Outcome { reward: r, done: true, truncated: false, incident: false }
    }
    fn save(&self, out: &mut Vec<f64>) {
        save_rng(&self.rng, out);
        out.extend(self.c.iter().map(|&x| x as f64));
    }
    fn load(&mut self, it: &mut dyn Iterator<Item = f64>) {
        load_rng(&mut self.rng, it);
        self.c = [it.next().unwrap() as f32, it.next().unwrap() as f32];
    }
}
