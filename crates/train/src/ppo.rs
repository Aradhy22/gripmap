//! Proximal policy optimisation on a `VecEnv`.
//!
//! Policy: separate actor and critic networks (tanh, orthogonal initialisation). The
//! action is `tanh(u)` with `u ~ N(mean(obs), exp(log_std)^2)`: the environment receives a
//! value strictly inside (-1, 1), the probability ratio is computed on `u` (the tanh
//! Jacobian is the same for old and new policy and cancels), and the exported policy is
//! `tanh(mean)`. Training and deployment therefore use the same squashing.
//!
//! Everything that is summed over samples is summed in chunks of fixed size and in fixed
//! order, so the result does not depend on the number of threads.

use crate::config::Config;
use crate::env::VecEnv;
use crate::gru::{Gru, RecRef, with_rec_ws};
use crate::mlp::{Mlp, with_buf, with_workspace};
use crate::optim::Adam;
use crate::policy::{OBS_CLIP, Policy};
use crate::rng::Rng;
use crate::stats::{Norm, RunningStat};
use rayon::prelude::*;
use std::time::Instant;

pub(crate) const ENV_CHUNK: usize = 48;
pub(crate) const REC_ROBOTS: usize = 10;
pub(crate) const UPD_CHUNK: usize = 128;
pub(crate) const HALF_LN_2PI: f32 = 0.918_938_5;

#[derive(Clone, Debug, Default)]
pub struct LogRow {
    pub iteration: u64,
    pub steps: u64,
    pub time: f64,
    pub mean_return: f64,
    pub incident_share: f64,
    pub speed: f64,
    pub entropy: f64,
    pub kl: f64,
    pub value_loss: f64,
    pub explained_variance: f64,
    pub lr: f64,
    pub policy_loss: f64,
    pub clip_fraction: f64,
    pub action_std: f64,
    pub episodes: usize,
    pub minibatches: usize,
    /// Seconds spent collecting (policy inference + environment) and updating.
    pub t_rollout: f64,
    pub t_update: f64,
}

impl LogRow {
    pub const HEADER: &'static str = "iteration,steps,time,mean_return,incident_share,speed,entropy,kl,value_loss,explained_variance,lr,policy_loss,clip_fraction,action_std,episodes,minibatches";
    pub fn csv(&self) -> String {
        format!(
            "{},{},{:.2},{:.5},{:.5},{:.5},{:.5},{:.6},{:.6},{:.5},{:.3e},{:.6},{:.4},{:.4},{},{}",
            self.iteration,
            self.steps,
            self.time,
            self.mean_return,
            self.incident_share,
            self.speed,
            self.entropy,
            self.kl,
            self.value_loss,
            self.explained_variance,
            self.lr,
            self.policy_loss,
            self.clip_fraction,
            self.action_std,
            self.episodes,
            self.minibatches
        )
    }
}

pub(crate) struct Buffers {
    pub(crate) xa: Vec<f32>,
    pub(crate) xc: Vec<f32>,
    pub(crate) u: Vec<f32>,
    pub(crate) logp: Vec<f32>,
    pub(crate) val: Vec<f32>,
    pub(crate) rew: Vec<f32>,
    /// 0 running, 1 terminated, 2 truncated
    pub(crate) flag: Vec<u8>,
    pub(crate) boot: Vec<f32>,
    pub(crate) adv: Vec<f32>,
    pub(crate) tgt: Vec<f32>,
    /// Recurrent actor: replaced robot at each step (time-major) and states before the batch.
    pub(crate) fresh: Vec<bool>,
    pub(crate) h0: Vec<f32>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ChunkOut {
    pub(crate) pol: f64,
    pub(crate) val: f64,
    pub(crate) kl: f64,
    pub(crate) clip: f64,
}

pub struct Trainer {
    pub cfg: Config,
    /// The dense part of the actor; with `gru` it takes the input and the state together.
    pub actor: Mlp,
    /// Recurrent actor (`Config::recurrent` > 0): a GRU in front of `actor`.
    pub gru: Option<Gru>,
    /// State of the GRU of every robot (before the current observation).
    pub h: Vec<f32>,
    pub log_std: Vec<f32>,
    pub critic: Mlp,
    pub(crate) adam_a: Adam,
    pub(crate) adam_c: Adam,
    pub obs_stat: RunningStat,
    pub priv_stat: RunningStat,
    pub ret_stat: RunningStat,
    pub(crate) ret_acc: Vec<f64>,
    pub(crate) ep_ret: Vec<f32>,
    pub lr: f32,
    pub iteration: u64,
    pub steps: u64,
    pub(crate) rng_step: u64,
    pub(crate) elapsed_before: f64,
    pub(crate) start: Instant,
    pub(crate) last_return: f64,
    pub(crate) n: usize,
    pub(crate) od: usize,
    pub(crate) pd: usize,
    pub(crate) ad: usize,
    pub(crate) buf: Buffers,
    pub(crate) actions: Vec<f32>,
    pub(crate) part_a: Vec<f32>,
    pub(crate) part_c: Vec<f32>,
}

impl Trainer {
    pub fn new<E: VecEnv>(cfg: Config, env: &E) -> Trainer {
        let (n, od, pd, ad) = (env.len(), env.obs_size(), env.privileged_size(), env.action_size());
        let h = cfg.hidden;
        let mut rng = Rng::new(cfg.seed ^ 0x5EED);
        let hg = cfg.recurrent;
        let gru = (hg > 0).then(|| Gru::new(od, hg, &mut rng));
        let actor = Mlp::new(&[od + hg, h, h, ad], 2f32.sqrt(), 0.01, &mut rng);
        let critic = Mlp::new(&[od + pd, h, h, 1], 2f32.sqrt(), 1.0, &mut rng);
        let s = n * cfg.horizon;
        let buf = Buffers {
            xa: vec![0.0; s * od],
            xc: vec![0.0; s * (od + pd)],
            u: vec![0.0; s * ad],
            logp: vec![0.0; s],
            val: vec![0.0; s],
            rew: vec![0.0; s],
            flag: vec![0; s],
            boot: vec![0.0; s],
            adv: vec![0.0; s],
            tgt: vec![0.0; s],
            fresh: vec![false; if hg > 0 { s } else { 0 }],
            h0: vec![0.0; n * hg],
        };
        let mb = (s / cfg.minibatches).max(1);
        let nch = if hg > 0 {
            (n / cfg.minibatches).max(1).div_ceil(REC_ROBOTS)
        } else {
            mb.div_ceil(UPD_CHUNK)
        };
        let gn = gru.as_ref().map_or(0, |g| g.n());
        Trainer {
            adam_a: Adam::new(gn + actor.n_params() + ad),
            adam_c: Adam::new(critic.n_params()),
            part_a: vec![0.0; nch * (gn + actor.n_params() + ad)],
            h: vec![0.0; n * hg.max(1)],
            gru,
            part_c: vec![0.0; nch * critic.n_params()],
            log_std: vec![cfg.init_log_std; ad],
            obs_stat: RunningStat::new(od),
            priv_stat: RunningStat::new(pd),
            ret_stat: RunningStat::new(1),
            ret_acc: vec![0.0; n],
            ep_ret: vec![0.0; n],
            lr: cfg.lr,
            iteration: 0,
            steps: 0,
            rng_step: 0,
            elapsed_before: 0.0,
            start: Instant::now(),
            last_return: f64::NAN,
            actions: vec![0.0; n * ad],
            n,
            od,
            pd,
            ad,
            buf,
            actor,
            critic,
            cfg,
        }
    }

    pub fn elapsed(&self) -> f64 {
        self.elapsed_before + self.start.elapsed().as_secs_f64()
    }

    fn norms(&self) -> (Norm, Norm) {
        if self.cfg.normalise_obs && self.obs_stat.n > 0.0 {
            (
                Norm {
                    mean: self.obs_stat.mean_f32(),
                    std: self.obs_stat.std_f32(),
                    clip: self.cfg.obs_clip,
                },
                Norm {
                    mean: self.priv_stat.mean_f32(),
                    std: self.priv_stat.std_f32(),
                    clip: self.cfg.obs_clip,
                },
            )
        } else {
            (Norm::identity(self.od, self.cfg.obs_clip), Norm::identity(self.pd, self.cfg.obs_clip))
        }
    }

    /// The deterministic policy as it would be exported.
    pub fn policy(&self) -> Policy {
        let (no, _) = self.norms();
        Policy { net: self.actor.clone(), mean: no.mean, std: no.std, clip: OBS_CLIP }
    }

    /// The recurrent policy as it would be exported (None without a GRU).
    pub fn rec_policy(&self) -> Option<gripmap_task::model::GruPolicy> {
        let g = self.gru.as_ref()?;
        let (no, _) = self.norms();
        Some(crate::sensor::export_parts(self.od, g, &self.actor, &no.mean, &no.std, None))
    }

    /// A few steps with the initial policy, only to measure observation statistics.
    fn warmup<E: VecEnv>(&mut self, env: &mut E) {
        let (n, ad) = (self.n, self.ad);
        let s0 = self.log_std[0].exp();
        for _ in 0..self.cfg.warmup_steps {
            self.obs_stat.update(env.obs(), n);
            self.priv_stat.update(env.privileged(), n);
            let step = self.rng_step;
            self.rng_step += 1;
            let seed = self.cfg.seed;
            self.actions.par_chunks_mut(ad).enumerate().for_each(|(i, a)| {
                let mut rng = Rng::stream(seed, step, i as u64);
                for v in a.iter_mut() {
                    *v = (s0 * rng.normal()).tanh();
                }
            });
            env.step(&self.actions);
        }
    }

    fn rollout<E: VecEnv>(&mut self, env: &mut E) -> (f64, usize, f64, f64) {
        let (n, od, pd, ad) = (self.n, self.od, self.pd, self.ad);
        let cd = od + pd;
        let t_len = self.cfg.horizon;
        let (nobs, npriv) = self.norms();
        let seed = self.cfg.seed;
        let (gamma, rclip) = (self.cfg.gamma as f64, self.cfg.reward_clip);
        let hg = self.cfg.recurrent;
        if hg > 0 {
            self.buf.h0.copy_from_slice(&self.h[..n * hg]);
        }
        let mut pend_o = RunningStat::new(od);
        let mut pend_p = RunningStat::new(pd);
        let mut ret_vals: Vec<f64> = Vec::with_capacity(n * t_len);
        let mut fin_rows: Vec<usize> = vec![];
        let mut fin_x: Vec<f32> = vec![];
        let (mut ep_sum, mut ep_cnt, mut inc_cnt, mut have_inc) = (0.0f64, 0usize, 0usize, false);
        let (mut spd_sum, mut spd_n) = (0.0f64, 0usize);
        for t in 0..t_len {
            pend_o.update(env.obs(), n);
            pend_p.update(env.privileged(), n);
            let step = self.rng_step;
            self.rng_step += 1;
            let fresh_now: Vec<bool> = match env.fresh() {
                Some(f) if hg > 0 => f.to_vec(),
                _ => vec![false; n],
            };
            if hg > 0 {
                self.buf.fresh[t * n..(t + 1) * n].copy_from_slice(&fresh_now);
            }
            {
                let (eo, ep) = (env.obs(), env.privileged());
                let (actor, critic, log_std) = (&self.actor, &self.critic, &self.log_std);
                let rec = self.gru.as_ref().map(|g| RecRef { od, gru: g, mlp: actor });
                let b = &mut self.buf;
                let r0 = t * n;
                let chunks: Vec<_> = b.xa[r0 * od..(r0 + n) * od]
                    .chunks_mut(ENV_CHUNK * od)
                    .zip(b.xc[r0 * cd..(r0 + n) * cd].chunks_mut(ENV_CHUNK * cd))
                    .zip(b.u[r0 * ad..(r0 + n) * ad].chunks_mut(ENV_CHUNK * ad))
                    .zip(b.logp[r0..r0 + n].chunks_mut(ENV_CHUNK))
                    .zip(b.val[r0..r0 + n].chunks_mut(ENV_CHUNK))
                    .zip(self.actions.chunks_mut(ENV_CHUNK * ad))
                    .zip(self.h.chunks_mut(ENV_CHUNK * hg.max(1)))
                    .enumerate()
                    .collect();
                chunks.into_par_iter().for_each(|(ci, ((((((xa, xc), u), lp), vv), act), hs))| {
                    with_workspace(&actor.dims, ENV_CHUNK, |wa| {
                        with_workspace(&critic.dims, ENV_CHUNK, |wc| {
                            let m = lp.len();
                            let e0 = ci * ENV_CHUNK;
                            for r in 0..m {
                                nobs.apply(
                                    &eo[(e0 + r) * od..(e0 + r + 1) * od],
                                    &mut xa[r * od..(r + 1) * od],
                                );
                                xc[r * cd..r * cd + od].copy_from_slice(&xa[r * od..(r + 1) * od]);
                                npriv.apply(
                                    &ep[(e0 + r) * pd..(e0 + r + 1) * pd],
                                    &mut xc[r * cd + od..(r + 1) * cd],
                                );
                            }
                            critic.forward(xc, m, wc);
                            vv.copy_from_slice(&wc.act.last().unwrap()[..m]);
                            let mut sample = |mu: &[f32]| {
                                for r in 0..m {
                                    let mut rng = Rng::stream(seed, step, (e0 + r) as u64);
                                    let mut l = 0.0;
                                    for a in 0..ad {
                                        let uu = mu[r * ad + a] + log_std[a].exp() * rng.normal();
                                        u[r * ad + a] = uu;
                                        act[r * ad + a] = uu.tanh();
                                        l += gauss_logp(uu, mu[r * ad + a], log_std[a]);
                                    }
                                    lp[r] = l;
                                }
                            };
                            match rec {
                                None => {
                                    actor.forward(xa, m, wa);
                                    sample(wa.act.last().unwrap());
                                }
                                Some(rn) => with_rec_ws(rn, ENV_CHUNK, |ws| {
                                    rn.forward(xa, &fresh_now[e0..e0 + m], &hs[..m * hg], 1, m, ws);
                                    hs[..m * hg].copy_from_slice(&ws.g.h[..m * hg]);
                                    sample(ws.m.act.last().unwrap());
                                }),
                            }
                        })
                    })
                });
            }
            env.step(&self.actions);
            let (rw, dn, tr) = (env.rewards(), env.done(), env.truncated());
            let inc = env.incidents();
            if let Some(s) = env.speeds() {
                spd_sum += s.iter().map(|&v| v as f64).sum::<f64>();
                spd_n += n;
            }
            for i in 0..n {
                let row = t * n + i;
                let r = rw[i];
                self.buf.rew[row] = r;
                self.ret_acc[i] = self.ret_acc[i] * gamma + r as f64;
                ret_vals.push(self.ret_acc[i]);
                self.ep_ret[i] += r;
                self.buf.boot[row] = 0.0;
                if dn[i] || tr[i] {
                    self.buf.flag[row] = if tr[i] { 2 } else { 1 };
                    if tr[i] {
                        let mut x = vec![0.0f32; cd];
                        nobs.apply(env.final_obs(i), &mut x[..od]);
                        npriv.apply(env.final_privileged(i), &mut x[od..]);
                        fin_rows.push(row);
                        fin_x.extend_from_slice(&x);
                    }
                    self.ret_acc[i] = 0.0;
                    ep_sum += self.ep_ret[i] as f64;
                    ep_cnt += 1;
                    self.ep_ret[i] = 0.0;
                    if let Some(x) = inc {
                        have_inc = true;
                        inc_cnt += x[i] as usize;
                    }
                } else {
                    self.buf.flag[row] = 0;
                }
            }
        }
        // value of the state after the last step, and of the final states of truncated trips
        let mut last_x = vec![0.0f32; n * cd];
        for i in 0..n {
            nobs.apply(&env.obs()[i * od..(i + 1) * od], &mut last_x[i * cd..i * cd + od]);
            npriv.apply(
                &env.privileged()[i * pd..(i + 1) * pd],
                &mut last_x[i * cd + od..(i + 1) * cd],
            );
        }
        let last_v = self.critic_values(&last_x, n);
        let fin_v = self.critic_values(&fin_x, fin_rows.len());
        for (k, &row) in fin_rows.iter().enumerate() {
            self.buf.boot[row] = fin_v[k];
        }
        // statistics are updated after the rollout so every sample of it used the same ones
        self.obs_stat.merge(pend_o.n, &pend_o.mean, &pend_o.m2);
        self.priv_stat.merge(pend_p.n, &pend_p.mean, &pend_p.m2);
        for &v in &ret_vals {
            self.ret_stat.push(v);
        }
        let scale = if self.cfg.scale_rewards {
            1.0 / (self.ret_stat.m2[0] / self.ret_stat.n + 1e-8).sqrt()
        } else {
            1.0
        };
        for r in self.buf.rew.iter_mut() {
            let v = (*r as f64 * scale) as f32;
            *r = if rclip > 0.0 { v.clamp(-rclip, rclip) } else { v };
        }
        // GAE (needs the scaled rewards)
        self.gae(&last_v);
        (
            if ep_cnt > 0 { ep_sum / ep_cnt as f64 } else { f64::NAN },
            ep_cnt,
            if have_inc && ep_cnt > 0 { inc_cnt as f64 / ep_cnt as f64 } else { f64::NAN },
            if spd_n > 0 { spd_sum / spd_n as f64 } else { f64::NAN },
        )
    }

    fn critic_values(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let cd = self.od + self.pd;
        let mut out = vec![0.0f32; rows];
        out.par_chunks_mut(ENV_CHUNK).zip(x.par_chunks(ENV_CHUNK * cd)).for_each(|(o, xx)| {
            with_workspace(&self.critic.dims, ENV_CHUNK, |ws| {
                self.critic.forward(xx, o.len(), ws);
                o.copy_from_slice(&ws.act.last().unwrap()[..o.len()]);
            })
        });
        out
    }

    #[allow(clippy::needless_range_loop)]
    fn gae(&mut self, last_v: &[f32]) {
        let (n, t_len) = (self.n, self.cfg.horizon);
        let (g, l) = (self.cfg.gamma, self.cfg.lambda);
        let b = &mut self.buf;
        for i in 0..n {
            let mut adv = 0.0f32;
            for t in (0..t_len).rev() {
                let row = t * n + i;
                let (next_v, cont) = match b.flag[row] {
                    0 => (if t + 1 < t_len { b.val[row + n] } else { last_v[i] }, 1.0),
                    1 => (0.0, 0.0),
                    _ => (b.boot[row], 0.0),
                };
                let delta = b.rew[row] + g * next_v - b.val[row];
                adv = delta + g * l * cont * adv;
                b.adv[row] = adv;
                b.tgt[row] = adv + b.val[row];
            }
        }
    }

    /// One PPO update on the collected batch. Returns (kl, value loss, policy loss,
    /// clip fraction, minibatches run, gradient norm, stopped early).
    fn update(&mut self) -> (f64, f64, f64, f64, usize, bool) {
        let s = self.n * self.cfg.horizon;
        let (od, pd, ad) = (self.od, self.pd, self.ad);
        let cd = od + pd;
        let cfg = self.cfg.clone();
        if cfg.normalise_advantage {
            let mean = self.buf.adv.iter().map(|&a| a as f64).sum::<f64>() / s as f64;
            let var =
                self.buf.adv.iter().map(|&a| (a as f64 - mean).powi(2)).sum::<f64>() / s as f64;
            let sd = (var.sqrt() + 1e-8) as f32;
            for a in self.buf.adv.iter_mut() {
                *a = (*a - mean as f32) / sd;
            }
        }
        let mb = s / cfg.minibatches;
        let np_a = self.actor.n_params();
        let pa = np_a + ad;
        let pc = self.critic.n_params();
        let mut perm: Vec<u32> = (0..s as u32).collect();
        let (mut kl_sum, mut vl_sum, mut pl_sum, mut cf_sum, mut count) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
        let mut stopped = false;
        let mut ga = vec![0.0f32; pa];
        let mut gc = vec![0.0f32; pc];
        'outer: for epoch in 0..cfg.epochs {
            let mut rng = Rng::stream(cfg.seed, 0xE_90C, self.iteration * 1000 + epoch as u64);
            rng.shuffle(&mut perm);
            for m in 0..cfg.minibatches {
                let idx = &perm[m * mb..(m + 1) * mb];
                let nch = mb.div_ceil(UPD_CHUNK);
                let (actor, critic, log_std, b) =
                    (&self.actor, &self.critic, &self.log_std, &self.buf);
                let outs: Vec<ChunkOut> = self.part_a[..nch * pa]
                    .par_chunks_mut(pa)
                    .zip(self.part_c[..nch * pc].par_chunks_mut(pc))
                    .enumerate()
                    .map(|(ci, (pga, pgc))| {
                        with_workspace(&actor.dims, UPD_CHUNK, |wa| {
                            with_workspace(&critic.dims, UPD_CHUNK, |wc| {
                                with_buf(UPD_CHUNK * (od + cd + ad + 1), |buf| {
                                    let (xa, rest) = buf.split_at_mut(UPD_CHUNK * od);
                                    let (xc, rest) = rest.split_at_mut(UPD_CHUNK * cd);
                                    let (dmu, dv) = rest.split_at_mut(UPD_CHUNK * ad);
                                    let rows = &idx[ci * UPD_CHUNK..((ci + 1) * UPD_CHUNK).min(mb)];
                                    let m = rows.len();
                                    for (r, &si) in rows.iter().enumerate() {
                                        let si = si as usize;
                                        xa[r * od..(r + 1) * od]
                                            .copy_from_slice(&b.xa[si * od..(si + 1) * od]);
                                        xc[r * cd..(r + 1) * cd]
                                            .copy_from_slice(&b.xc[si * cd..(si + 1) * cd]);
                                    }
                                    let inv_m = 1.0 / mb as f32;
                                    let mut out = ChunkOut::default();
                                    // actor
                                    actor.forward(xa, m, wa);
                                    let mu = wa.act.last().unwrap();
                                    let (g_net, g_ls) = pga.split_at_mut(np_a);
                                    g_ls.fill(0.0);
                                    for (r, &si) in rows.iter().enumerate() {
                                        let si = si as usize;
                                        let mut logp = 0.0;
                                        for a in 0..ad {
                                            logp += gauss_logp(
                                                b.u[si * ad + a],
                                                mu[r * ad + a],
                                                log_std[a],
                                            );
                                        }
                                        let d = logp - b.logp[si];
                                        let ratio = d.exp();
                                        let adv = b.adv[si];
                                        let s1 = ratio * adv;
                                        let s2 = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv;
                                        out.pol += -(s1.min(s2)) as f64;
                                        out.kl += (ratio - 1.0 - d) as f64;
                                        out.clip += ((ratio - 1.0).abs() > cfg.clip) as u8 as f64;
                                        let g = if s1 <= s2 { -adv * ratio } else { 0.0 };
                                        for a in 0..ad {
                                            let sig = log_std[a].exp();
                                            let z = (b.u[si * ad + a] - mu[r * ad + a]) / sig;
                                            dmu[r * ad + a] = g * z / sig * inv_m;
                                            g_ls[a] += g * (z * z - 1.0) * inv_m;
                                        }
                                    }
                                    actor.backward(xa, m, wa, &dmu[..m * ad], g_net);
                                    // critic
                                    critic.forward(xc, m, wc);
                                    let v = wc.act.last().unwrap();
                                    for (r, &si) in rows.iter().enumerate() {
                                        let si = si as usize;
                                        let (vn, vo, tg) = (v[r], b.val[si], b.tgt[si]);
                                        let diff = vn - tg;
                                        let (loss, grad) = if cfg.value_clip > 0.0 {
                                            let vc = vo
                                                + (vn - vo).clamp(-cfg.value_clip, cfg.value_clip);
                                            let (l1, l2) = (diff * diff, (vc - tg) * (vc - tg));
                                            if l1 >= l2 {
                                                (0.5 * l1, diff)
                                            } else {
                                                (
                                                    0.5 * l2,
                                                    if (vn - vo).abs() < cfg.value_clip {
                                                        vc - tg
                                                    } else {
                                                        0.0
                                                    },
                                                )
                                            }
                                        } else {
                                            (0.5 * diff * diff, diff)
                                        };
                                        out.val += loss as f64;
                                        dv[r] = grad * inv_m;
                                    }
                                    critic.backward(xc, m, wc, &dv[..m], pgc);
                                    out
                                })
                            })
                        })
                    })
                    .collect();
                let mut tot = ChunkOut::default();
                for o in &outs {
                    tot.pol += o.pol;
                    tot.val += o.val;
                    tot.kl += o.kl;
                    tot.clip += o.clip;
                }
                let kl = tot.kl / mb as f64;
                if cfg.target_kl > 0.0 && kl > 1.5 * cfg.target_kl as f64 {
                    stopped = true;
                    break 'outer;
                }
                kl_sum += kl;
                vl_sum += tot.val / mb as f64;
                pl_sum += tot.pol / mb as f64;
                cf_sum += tot.clip / mb as f64;
                count += 1;
                // sum the chunk gradients in fixed order
                reduce(&self.part_a[..nch * pa], pa, &mut ga);
                reduce(&self.part_c[..nch * pc], pc, &mut gc);
                if cfg.ent_coef != 0.0 {
                    for a in 0..ad {
                        ga[np_a + a] -= cfg.ent_coef;
                    }
                }
                {
                    let (gn, gl) = ga.split_at(np_a);
                    self.adam_a.step(
                        &mut [&mut self.actor.params, &mut self.log_std],
                        &[gn, gl],
                        self.lr,
                        cfg.max_grad_norm,
                    );
                }
                self.adam_c.step(
                    &mut [&mut self.critic.params],
                    &[&gc],
                    cfg.lr_critic,
                    cfg.max_grad_norm,
                );
                for l in self.log_std.iter_mut() {
                    *l = l.clamp(cfg.min_log_std, cfg.max_log_std);
                }
                self.actor.sync();
                self.critic.sync();
            }
        }
        let c = count.max(1) as f64;
        (kl_sum / c, vl_sum / c, pl_sum / c, cf_sum / c, count, stopped)
    }

    /// Collect one batch and learn from it.
    pub fn iterate<E: VecEnv>(&mut self, env: &mut E) -> LogRow {
        assert_eq!(env.len(), self.n);
        if self.iteration == 0 && self.obs_stat.n == 0.0 {
            self.warmup(env);
        }
        let t0 = Instant::now();
        let (ret, eps, inc, spd) = self.rollout(env);
        let t1 = Instant::now();
        // explained variance of the critic on this batch
        let s = self.buf.val.len();
        let mean_t = self.buf.tgt.iter().map(|&x| x as f64).sum::<f64>() / s as f64;
        let var_t =
            self.buf.tgt.iter().map(|&x| (x as f64 - mean_t).powi(2)).sum::<f64>() / s as f64;
        let var_e = self
            .buf
            .tgt
            .iter()
            .zip(&self.buf.val)
            .map(|(&t, &v)| ((t - v) as f64).powi(2))
            .sum::<f64>()
            / s as f64;
        let ev = if var_t > 1e-12 { 1.0 - var_e / var_t } else { f64::NAN };
        let lr_used = self.lr;
        let (kl, vl, pl, cf, count, stopped) =
            if self.cfg.recurrent > 0 { self.update_rec() } else { self.update() };
        let t2 = Instant::now();
        if self.cfg.adaptive_lr {
            if stopped || kl > 2.0 * self.cfg.target_kl as f64 {
                self.lr = (self.lr / 1.5).max(self.cfg.min_lr);
            } else if kl < 0.5 * self.cfg.target_kl as f64 {
                self.lr = (self.lr * 1.5).min(self.cfg.max_lr);
            }
        }
        self.iteration += 1;
        self.steps += s as u64;
        if !ret.is_nan() {
            self.last_return = ret;
        }
        let ent: f64 = self.log_std.iter().map(|&l| (l + 0.5 + HALF_LN_2PI) as f64).sum();
        LogRow {
            iteration: self.iteration,
            steps: self.steps,
            time: self.elapsed(),
            mean_return: self.last_return,
            incident_share: inc,
            speed: spd,
            entropy: ent,
            kl,
            value_loss: vl,
            explained_variance: ev,
            lr: lr_used as f64,
            policy_loss: pl,
            clip_fraction: cf,
            action_std: self.log_std.iter().map(|&l| l.exp() as f64).sum::<f64>() / self.ad as f64,
            episodes: eps,
            minibatches: count,
            t_rollout: (t1 - t0).as_secs_f64(),
            t_update: (t2 - t1).as_secs_f64(),
        }
    }
}

#[inline]
pub(crate) fn gauss_logp(u: f32, mu: f32, log_std: f32) -> f32 {
    let z = (u - mu) / log_std.exp();
    -0.5 * z * z - log_std - HALF_LN_2PI
}

/// `out[j] = sum over chunks c (in order) of part[c*len + j]`.
pub(crate) fn reduce(part: &[f32], len: usize, out: &mut [f32]) {
    out.par_chunks_mut(1024).enumerate().for_each(|(bi, o)| {
        let j0 = bi * 1024;
        let m = o.len();
        o.fill(0.0);
        for c in part.chunks_exact(len) {
            for (ov, cv) in o.iter_mut().zip(&c[j0..j0 + m]) {
                *ov += cv;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envs::bandit::Bandit;

    /// Textbook GAE written per robot with explicit cases, against the batched one.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn gae_handles_terminated_and_truncated_trips() {
        let env = Bandit::make(3, 1);
        let cfg = Config { horizon: 6, gamma: 0.9, lambda: 0.8, ..Config::default() };
        let mut tr = Trainer::new(cfg, &env);
        let (n, t_len) = (3, 6);
        let mut rng = Rng::new(9);
        for row in 0..n * t_len {
            tr.buf.rew[row] = rng.normal();
            tr.buf.val[row] = rng.normal();
            tr.buf.flag[row] = [0u8, 0, 0, 1, 2][rng.below(5)];
            tr.buf.boot[row] = if tr.buf.flag[row] == 2 { rng.normal() } else { 0.0 };
        }
        let last_v: Vec<f32> = (0..n).map(|_| rng.normal()).collect();
        tr.gae(&last_v);
        let (g, l) = (0.9f64, 0.8f64);
        for i in 0..n {
            // forward definition: A_t = sum_k (g l)^k delta_{t+k}, stopping at the end of a trip
            for t in 0..t_len {
                let mut adv = 0.0f64;
                let mut disc = 1.0f64;
                for k in t..t_len {
                    let row = k * n + i;
                    let v = tr.buf.val[row] as f64;
                    let r = tr.buf.rew[row] as f64;
                    let (next, ends) = match tr.buf.flag[row] {
                        0 => (
                            if k + 1 < t_len {
                                tr.buf.val[row + n] as f64
                            } else {
                                last_v[i] as f64
                            },
                            false,
                        ),
                        1 => (0.0, true),
                        _ => (tr.buf.boot[row] as f64, true),
                    };
                    adv += disc * (r + g * next - v);
                    if ends {
                        break;
                    }
                    disc *= g * l;
                }
                let row = t * n + i;
                assert!(
                    (adv - tr.buf.adv[row] as f64).abs() < 1e-4,
                    "robot {i} step {t}: {adv} vs {}",
                    tr.buf.adv[row]
                );
                assert!((tr.buf.tgt[row] - (tr.buf.adv[row] + tr.buf.val[row])).abs() < 1e-6);
            }
        }
    }
}
