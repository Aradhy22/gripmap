//! Two classic control problems with published solved levels.
//!
//! `CartPole`: the Gym CartPole-v1 physics with a continuous force `10 * a` instead of a
//! two-valued push; +1 per step, ends when the pole is more than 12 degrees off or the cart
//! 2.4 m from the middle (terminated), truncated after 500 steps. Solved: mean return 475
//! (best possible 500).
//!
//! `Pendulum`: Gym Pendulum-v1 (torque `2 * a`), truncated after 200 steps, never terminated.
//! Reward `-(angle^2 + 0.1 w^2 + 0.001 torque^2)`. Good controllers reach about -150 on
//! average from random starts (the zoo's trained agents report -150 to -200).

use super::*;
use crate::rng::Rng;

#[derive(Clone)]
pub struct CartPole {
    rng: Rng,
    s: [f32; 4],
    t: u32,
}

impl CartPole {
    pub fn make(n: usize, seed: u64) -> Vectorised<CartPole> {
        Vectorised::new(
            (0..n)
                .map(|i| CartPole { rng: Rng::stream(seed, 78, i as u64), s: [0.0; 4], t: 0 })
                .collect(),
        )
    }
}

impl Robot for CartPole {
    const OBS: usize = 4;
    const PRIV: usize = 1;
    const ACT: usize = 1;
    fn reset(&mut self) {
        for v in self.s.iter_mut() {
            *v = self.rng.range(-0.05, 0.05);
        }
        self.t = 0;
    }
    fn write_obs(&self, o: &mut [f32]) {
        o.copy_from_slice(&self.s);
    }
    fn write_priv(&self, p: &mut [f32]) {
        p[0] = 0.0;
    }
    fn step(&mut self, a: &[f32]) -> Outcome {
        let [x, xd, th, thd] = self.s;
        let force = 10.0 * a[0];
        let (g, mc, mp, l, tau) = (9.8f32, 1.0f32, 0.1f32, 0.5f32, 0.02f32);
        let total = mc + mp;
        let (sin, cos) = th.sin_cos();
        let temp = (force + mp * l * thd * thd * sin) / total;
        let tha = (g * sin - cos * temp) / (l * (4.0 / 3.0 - mp * cos * cos / total));
        let xa = temp - mp * l * tha * cos / total;
        self.s = [x + tau * xd, xd + tau * xa, th + tau * thd, thd + tau * tha];
        self.t += 1;
        let fell = self.s[0].abs() > 2.4 || self.s[2].abs() > 12.0f32.to_radians();
        Outcome { reward: 1.0, done: fell, truncated: !fell && self.t >= 500, incident: fell }
    }
    fn save(&self, out: &mut Vec<f64>) {
        save_rng(&self.rng, out);
        out.extend(self.s.iter().map(|&x| x as f64));
        out.push(self.t as f64);
    }
    fn load(&mut self, it: &mut dyn Iterator<Item = f64>) {
        load_rng(&mut self.rng, it);
        for v in self.s.iter_mut() {
            *v = it.next().unwrap() as f32;
        }
        self.t = it.next().unwrap() as u32;
    }
}

#[derive(Clone)]
pub struct Pendulum {
    rng: Rng,
    th: f32,
    w: f32,
    t: u32,
}

impl Pendulum {
    pub fn make(n: usize, seed: u64) -> Vectorised<Pendulum> {
        Vectorised::new(
            (0..n)
                .map(|i| Pendulum { rng: Rng::stream(seed, 79, i as u64), th: 0.0, w: 0.0, t: 0 })
                .collect(),
        )
    }
}

impl Robot for Pendulum {
    const OBS: usize = 3;
    const PRIV: usize = 1;
    const ACT: usize = 1;
    fn reset(&mut self) {
        self.th = self.rng.range(-std::f32::consts::PI, std::f32::consts::PI);
        self.w = self.rng.range(-1.0, 1.0);
        self.t = 0;
    }
    fn write_obs(&self, o: &mut [f32]) {
        o.copy_from_slice(&[self.th.cos(), self.th.sin(), self.w]);
    }
    fn write_priv(&self, p: &mut [f32]) {
        p[0] = 0.0;
    }
    fn step(&mut self, a: &[f32]) -> Outcome {
        let u = 2.0 * a[0];
        let pi = std::f32::consts::PI;
        let ang = (self.th + pi).rem_euclid(2.0 * pi) - pi;
        let cost = ang * ang + 0.1 * self.w * self.w + 0.001 * u * u;
        let dt = 0.05;
        self.w = (self.w + (15.0 * self.th.sin() + 3.0 * u) * dt).clamp(-8.0, 8.0);
        self.th += self.w * dt;
        self.t += 1;
        Outcome { reward: -cost, done: false, truncated: self.t >= 200, incident: false }
    }
    fn save(&self, out: &mut Vec<f64>) {
        save_rng(&self.rng, out);
        out.extend([self.th as f64, self.w as f64, self.t as f64]);
    }
    fn load(&mut self, it: &mut dyn Iterator<Item = f64>) {
        load_rng(&mut self.rng, it);
        self.th = it.next().unwrap() as f32;
        self.w = it.next().unwrap() as f32;
        self.t = it.next().unwrap() as u32;
    }
}
