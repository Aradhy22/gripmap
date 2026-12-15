//! Checkpoints: everything the learner needs to continue bit for bit — networks, Adam
//! moments, normalisation statistics, learning rate, counters, per-robot accumulators and,
//! if the environment can do it, the environment state.

use crate::env::VecEnv;
use crate::ppo::Trainer;
use crate::stats::RunningStat;

const MAGIC: &[u8; 8] = b"FLEETCK1";

#[derive(Default)]
struct Writer(Vec<u8>);
impl Writer {
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32s(&mut self, v: &[f32]) {
        self.u64(v.len() as u64);
        for x in v {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
    }
    fn f64s(&mut self, v: &[f64]) {
        self.u64(v.len() as u64);
        for x in v {
            self.f64(*x);
        }
    }
    fn bytes(&mut self, v: &[u8]) {
        self.u64(v.len() as u64);
        self.0.extend_from_slice(v);
    }
    fn stat(&mut self, s: &RunningStat) {
        self.f64(s.n);
        self.f64s(&s.mean);
        self.f64s(&s.m2);
    }
}

struct Reader<'a>(&'a [u8], usize);
impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        if self.1 + n > self.0.len() {
            return Err("checkpoint truncated".into());
        }
        let s = &self.0[self.1..self.1 + n];
        self.1 += n;
        Ok(s)
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u64()? as usize;
        Ok(self.take(n * 4)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }
    fn f64s(&mut self) -> Result<Vec<f64>, String> {
        let n = self.u64()? as usize;
        (0..n).map(|_| self.f64()).collect()
    }
    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u64()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn stat(&mut self) -> Result<RunningStat, String> {
        Ok(RunningStat { n: self.f64()?, mean: self.f64s()?, m2: self.f64s()? })
    }
}

impl Trainer {
    pub fn checkpoint_bytes<E: VecEnv>(&self, env: &E) -> Vec<u8> {
        let mut w = Writer::default();
        w.0.extend_from_slice(MAGIC);
        w.u64(self.iteration);
        w.u64(self.steps);
        w.u64(self.rng_step);
        w.f64(self.elapsed());
        w.f64(self.last_return);
        w.f64(self.lr as f64);
        w.f32s(&self.actor.params);
        w.f32s(&self.log_std);
        w.f32s(&self.critic.params);
        for a in [&self.adam_a, &self.adam_c] {
            w.u64(a.t);
            w.f32s(&a.m);
            w.f32s(&a.v);
        }
        w.stat(&self.obs_stat);
        w.stat(&self.priv_stat);
        w.stat(&self.ret_stat);
        w.f64s(&self.ret_acc);
        w.f32s(&self.ep_ret);
        w.bytes(&env.snapshot().unwrap_or_default());
        // A recurrent actor: the GRU and the states of the robots.
        if let Some(g) = &self.gru {
            w.f32s(&g.params);
            w.f32s(&self.h);
        }
        w.0
    }

    /// Write atomically (temporary file, then rename).
    pub fn save_checkpoint<E: VecEnv>(&self, env: &E, path: &str) -> std::io::Result<()> {
        let tmp = format!("{path}.tmp");
        std::fs::write(&tmp, self.checkpoint_bytes(env))?;
        std::fs::rename(tmp, path)
    }

    pub fn restore_bytes<E: VecEnv>(&mut self, env: &mut E, bytes: &[u8]) -> Result<(), String> {
        let mut r = Reader(bytes, 0);
        if r.take(8)? != MAGIC {
            return Err("not a checkpoint".into());
        }
        self.iteration = r.u64()?;
        self.steps = r.u64()?;
        self.rng_step = r.u64()?;
        self.elapsed_before = r.f64()?;
        self.start = std::time::Instant::now();
        self.last_return = r.f64()?;
        self.lr = r.f64()? as f32;
        let (pa, ls, pc) = (r.f32s()?, r.f32s()?, r.f32s()?);
        if pa.len() != self.actor.params.len()
            || pc.len() != self.critic.params.len()
            || ls.len() != self.log_std.len()
        {
            return Err("checkpoint does not match the network sizes".into());
        }
        self.actor.params = pa;
        self.log_std = ls;
        self.critic.params = pc;
        self.actor.sync();
        self.critic.sync();
        for a in [&mut self.adam_a, &mut self.adam_c] {
            a.t = r.u64()?;
            a.m = r.f32s()?;
            a.v = r.f32s()?;
        }
        self.obs_stat = r.stat()?;
        self.priv_stat = r.stat()?;
        self.ret_stat = r.stat()?;
        self.ret_acc = r.f64s()?;
        self.ep_ret = r.f32s()?;
        let snap = r.bytes()?;
        if !snap.is_empty() {
            env.restore(&snap)?;
        }
        if let Some(g) = self.gru.as_mut() {
            let (p, h) = (r.f32s()?, r.f32s()?);
            if p.len() != g.params.len() || h.len() != self.h.len() {
                return Err("checkpoint does not match the recurrent network".into());
            }
            g.params = p;
            g.sync();
            self.h = h;
        }
        Ok(())
    }

    pub fn load_checkpoint<E: VecEnv>(&mut self, env: &mut E, path: &str) -> Result<(), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        self.restore_bytes(env, &bytes)
    }
}
