//! An environment of the real size (2560 robots, 80 observations, 10 privileged values,
//! 2 actions, trips of 100 to 200 steps, of which some end by time) with almost no
//! simulation cost, to measure what learning alone costs.

use super::*;
use crate::rng::Rng;

#[derive(Clone)]
pub struct Dummy {
    rng: Rng,
    s: [f32; 8],
    t: u32,
    len: u32,
    by_time: bool,
}

impl Dummy {
    pub fn make(n: usize, seed: u64) -> Vectorised<Dummy> {
        Vectorised::new(
            (0..n)
                .map(|i| Dummy {
                    rng: Rng::stream(seed, 81, i as u64),
                    s: [0.0; 8],
                    t: 0,
                    len: 100,
                    by_time: false,
                })
                .collect(),
        )
    }
}

impl Robot for Dummy {
    const OBS: usize = 80;
    const PRIV: usize = 10;
    const ACT: usize = 2;
    fn reset(&mut self) {
        for v in self.s.iter_mut() {
            *v = self.rng.range(-1.0, 1.0);
        }
        self.t = 0;
        self.len = 100 + self.rng.below(101) as u32;
        self.by_time = self.rng.uniform() < 0.3;
    }
    fn write_obs(&self, o: &mut [f32]) {
        for (j, v) in o.iter_mut().enumerate() {
            *v = self.s[j % 8] * (1.0 + 0.01 * j as f32) + 0.001 * j as f32;
        }
    }
    fn write_priv(&self, p: &mut [f32]) {
        for (j, v) in p.iter_mut().enumerate() {
            *v = self.s[(j * 3) % 8];
        }
    }
    fn step(&mut self, a: &[f32]) -> Outcome {
        for (j, v) in self.s.iter_mut().enumerate() {
            *v = (0.97 * *v + 0.05 * a[j % 2] + 0.03 * self.rng.normal()).clamp(-1.0, 1.0);
        }
        self.t += 1;
        let end = self.t >= self.len;
        Outcome {
            reward: -0.01 * (a[0] * a[0] + a[1] * a[1]) + 0.1 * self.s[0],
            done: end && !self.by_time,
            truncated: end && self.by_time,
            incident: false,
        }
    }
    fn save(&self, out: &mut Vec<f64>) {
        save_rng(&self.rng, out);
        out.extend(self.s.iter().map(|&x| x as f64));
        out.extend([self.t as f64, self.len as f64, self.by_time as u8 as f64]);
    }
    fn load(&mut self, it: &mut dyn Iterator<Item = f64>) {
        load_rng(&mut self.rng, it);
        for v in self.s.iter_mut() {
            *v = it.next().unwrap() as f32;
        }
        self.t = it.next().unwrap() as u32;
        self.len = it.next().unwrap() as u32;
        self.by_time = it.next().unwrap() != 0.0;
    }
}
