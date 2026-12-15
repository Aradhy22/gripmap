//! Small environments with known answers, and a dummy of the real size.
//!
//! A `Robot` is one independent copy; `Vectorised<R>` turns many of them into a `VecEnv`
//! (stepping them in parallel, each with its own random stream, so the result does not
//! depend on the number of threads).

pub mod bandit;
pub mod classic;
pub mod dummy;
pub mod pointmass;

use crate::env::VecEnv;
use rayon::prelude::*;

pub struct Outcome {
    pub reward: f32,
    pub done: bool,
    pub truncated: bool,
    pub incident: bool,
}

pub trait Robot: Clone + Send + Sync {
    const OBS: usize;
    const PRIV: usize;
    const ACT: usize;
    /// Start a new trip (draws from the robot's own random stream).
    fn reset(&mut self);
    fn write_obs(&self, o: &mut [f32]);
    fn write_priv(&self, p: &mut [f32]);
    fn step(&mut self, a: &[f32]) -> Outcome;
    fn speed(&self) -> f32 {
        0.0
    }
    fn save(&self, out: &mut Vec<f64>);
    fn load(&mut self, it: &mut dyn Iterator<Item = f64>);
}

pub struct Vectorised<R: Robot> {
    pub robots: Vec<R>,
    obs: Vec<f32>,
    privv: Vec<f32>,
    rew: Vec<f32>,
    done: Vec<bool>,
    trunc: Vec<bool>,
    inc: Vec<bool>,
    speed: Vec<f32>,
    fobs: Vec<f32>,
    fpriv: Vec<f32>,
}

impl<R: Robot> Vectorised<R> {
    pub fn new(mut robots: Vec<R>) -> Self {
        let n = robots.len();
        for r in robots.iter_mut() {
            r.reset();
        }
        let mut v = Vectorised {
            robots,
            obs: vec![0.0; n * R::OBS],
            privv: vec![0.0; n * R::PRIV],
            rew: vec![0.0; n],
            done: vec![false; n],
            trunc: vec![false; n],
            inc: vec![false; n],
            speed: vec![0.0; n],
            fobs: vec![0.0; n * R::OBS],
            fpriv: vec![0.0; n * R::PRIV],
        };
        for i in 0..n {
            v.robots[i].write_obs(&mut v.obs[i * R::OBS..(i + 1) * R::OBS]);
            v.robots[i].write_priv(&mut v.privv[i * R::PRIV..(i + 1) * R::PRIV]);
        }
        v
    }
}

impl<R: Robot> VecEnv for Vectorised<R> {
    fn len(&self) -> usize {
        self.robots.len()
    }
    fn obs_size(&self) -> usize {
        R::OBS
    }
    fn privileged_size(&self) -> usize {
        R::PRIV
    }
    fn action_size(&self) -> usize {
        R::ACT
    }
    fn obs(&self) -> &[f32] {
        &self.obs
    }
    fn privileged(&self) -> &[f32] {
        &self.privv
    }
    fn step(&mut self, actions: &[f32]) {
        let (o, p, a) = (R::OBS, R::PRIV, R::ACT);
        self.robots
            .par_iter_mut()
            .zip(self.obs.par_chunks_mut(o))
            .zip(self.privv.par_chunks_mut(p))
            .zip(self.rew.par_iter_mut())
            .zip(self.done.par_iter_mut())
            .zip(self.trunc.par_iter_mut())
            .zip(self.inc.par_iter_mut())
            .zip(self.speed.par_iter_mut())
            .zip(self.fobs.par_chunks_mut(o))
            .zip(self.fpriv.par_chunks_mut(p))
            .zip(actions.par_chunks(a))
            .for_each(|((((((((((r, ob), pr), rw), dn), tr), ic), sp), fo), fp), act)| {
                let out = r.step(act);
                *rw = out.reward;
                *dn = out.done || out.truncated;
                *tr = out.truncated;
                *ic = out.incident;
                *sp = r.speed();
                if *dn {
                    r.write_obs(fo);
                    r.write_priv(fp);
                    r.reset();
                }
                r.write_obs(ob);
                r.write_priv(pr);
            });
    }
    fn rewards(&self) -> &[f32] {
        &self.rew
    }
    fn done(&self) -> &[bool] {
        &self.done
    }
    fn truncated(&self) -> &[bool] {
        &self.trunc
    }
    fn final_obs(&self, i: usize) -> &[f32] {
        &self.fobs[i * R::OBS..(i + 1) * R::OBS]
    }
    fn final_privileged(&self, i: usize) -> &[f32] {
        &self.fpriv[i * R::PRIV..(i + 1) * R::PRIV]
    }
    fn incidents(&self) -> Option<&[bool]> {
        Some(&self.inc)
    }
    fn speeds(&self) -> Option<&[f32]> {
        Some(&self.speed)
    }
    fn snapshot(&self) -> Option<Vec<u8>> {
        let mut v = vec![];
        for r in &self.robots {
            r.save(&mut v);
        }
        Some(v.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
    fn restore(&mut self, bytes: &[u8]) -> Result<(), String> {
        let vals: Vec<f64> =
            bytes.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect();
        let mut it = vals.into_iter();
        for r in self.robots.iter_mut() {
            r.load(&mut it);
        }
        let n = self.robots.len();
        for i in 0..n {
            self.robots[i].write_obs(&mut self.obs[i * R::OBS..(i + 1) * R::OBS]);
            self.robots[i].write_priv(&mut self.privv[i * R::PRIV..(i + 1) * R::PRIV]);
        }
        Ok(())
    }
}

/// The random stream of a robot is part of its state: stored as f64 bits.
pub fn save_rng(rng: &crate::rng::Rng, out: &mut Vec<f64>) {
    out.push(f64::from_bits(rng.state));
}
pub fn load_rng(rng: &mut crate::rng::Rng, it: &mut dyn Iterator<Item = f64>) {
    rng.state = it.next().unwrap().to_bits();
}
