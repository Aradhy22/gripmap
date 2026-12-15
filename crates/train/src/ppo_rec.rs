//! The PPO update for a recurrent actor (`Config::recurrent > 0`): a minibatch is a set of
//! robots with their whole batch of `horizon` steps, so that the gradient flows through time
//! (from the state stored when the batch began, with the state cleared for replaced robots).
//! The critic is the same MLP as before, on the same rows.

use crate::gru::{RecRef, with_rec_ws};
use crate::mlp::with_workspace;
use crate::ppo::{ChunkOut, REC_ROBOTS, Trainer, gauss_logp, reduce};
use crate::rng::Rng;
use rayon::prelude::*;

impl Trainer {
    /// Like `update`: returns (kl, value loss, policy loss, clip fraction, minibatches run,
    /// stopped early).
    pub(crate) fn update_rec(&mut self) -> (f64, f64, f64, f64, usize, bool) {
        let (n, t_len) = (self.n, self.cfg.horizon);
        let s = n * t_len;
        let (od, pd, ad) = (self.od, self.pd, self.ad);
        let cd = od + pd;
        let cfg = self.cfg.clone();
        let hg = cfg.recurrent;
        if cfg.normalise_advantage {
            let mean = self.buf.adv.iter().map(|&a| a as f64).sum::<f64>() / s as f64;
            let var =
                self.buf.adv.iter().map(|&a| (a as f64 - mean).powi(2)).sum::<f64>() / s as f64;
            let sd = (var.sqrt() + 1e-8) as f32;
            for a in self.buf.adv.iter_mut() {
                *a = (*a - mean as f32) / sd;
            }
        }
        let mbr = n / cfg.minibatches; // robots per minibatch
        let np_a = self.actor.n_params();
        let gn = self.gru.as_ref().unwrap().n();
        let pa = gn + np_a + ad;
        let pc = self.critic.n_params();
        let mut perm: Vec<u32> = (0..n as u32).collect();
        let (mut kl_sum, mut vl_sum, mut pl_sum, mut cf_sum, mut count) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
        let mut stopped = false;
        let mut ga = vec![0.0f32; pa];
        let mut gc = vec![0.0f32; pc];
        'outer: for epoch in 0..cfg.epochs {
            let mut rng = Rng::stream(cfg.seed, 0xE_90C, self.iteration * 1000 + epoch as u64);
            rng.shuffle(&mut perm);
            for m in 0..cfg.minibatches {
                let idx = &perm[m * mbr..(m + 1) * mbr];
                let nch = mbr.div_ceil(REC_ROBOTS);
                let (actor, critic, log_std, b, gru) = (
                    &self.actor,
                    &self.critic,
                    &self.log_std,
                    &self.buf,
                    self.gru.as_ref().unwrap(),
                );
                let rn = RecRef { od, gru, mlp: actor };
                let outs: Vec<ChunkOut> = self.part_a[..nch * pa]
                    .par_chunks_mut(pa)
                    .zip(self.part_c[..nch * pc].par_chunks_mut(pc))
                    .enumerate()
                    .map(|(ci, (pga, pgc))| {
                        let robots = &idx[ci * REC_ROBOTS..((ci + 1) * REC_ROBOTS).min(mbr)];
                        let mm = robots.len();
                        let rows = t_len * mm;
                        let mut xa = vec![0.0f32; rows * od];
                        let mut xc = vec![0.0f32; rows * cd];
                        let mut fr = vec![false; rows];
                        let mut h0 = vec![0.0f32; mm * hg];
                        let mut src = vec![0usize; rows];
                        for (q, &i) in robots.iter().enumerate() {
                            let i = i as usize;
                            h0[q * hg..(q + 1) * hg].copy_from_slice(&b.h0[i * hg..(i + 1) * hg]);
                            for t in 0..t_len {
                                let (sr, dst) = (t * n + i, t * mm + q);
                                src[dst] = sr;
                                xa[dst * od..(dst + 1) * od]
                                    .copy_from_slice(&b.xa[sr * od..(sr + 1) * od]);
                                xc[dst * cd..(dst + 1) * cd]
                                    .copy_from_slice(&b.xc[sr * cd..(sr + 1) * cd]);
                                fr[dst] = b.fresh[sr];
                            }
                        }
                        let inv_m = 1.0 / (mbr * t_len) as f32;
                        let mut out = ChunkOut::default();
                        let mut dmu = vec![0.0f32; rows * ad];
                        let (g_net, g_ls) = pga.split_at_mut(gn + np_a);
                        g_ls.fill(0.0);
                        with_rec_ws(rn, rows, |ws| {
                            rn.forward(&xa, &fr, &h0, t_len, mm, ws);
                            let mu = ws.m.act.last().unwrap();
                            for (r, &si) in src.iter().enumerate() {
                                let mut logp = 0.0;
                                for a in 0..ad {
                                    logp +=
                                        gauss_logp(b.u[si * ad + a], mu[r * ad + a], log_std[a]);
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
                            rn.backward(&xa, &fr, t_len, mm, ws, &dmu, g_net);
                        });
                        // critic on the same rows
                        let mut dv = vec![0.0f32; rows];
                        with_workspace(&critic.dims, rows, |wc| {
                            critic.forward(&xc, rows, wc);
                            let v = wc.act.last().unwrap();
                            for (r, &si) in src.iter().enumerate() {
                                let (vn, vo, tg) = (v[r], b.val[si], b.tgt[si]);
                                let diff = vn - tg;
                                let (loss, grad) = if cfg.value_clip > 0.0 {
                                    let vc = vo + (vn - vo).clamp(-cfg.value_clip, cfg.value_clip);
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
                            critic.backward(&xc, rows, wc, &dv, pgc);
                        });
                        out
                    })
                    .collect();
                let mut tot = ChunkOut::default();
                for o in &outs {
                    tot.pol += o.pol;
                    tot.val += o.val;
                    tot.kl += o.kl;
                    tot.clip += o.clip;
                }
                let rows_mb = (mbr * t_len) as f64;
                let kl = tot.kl / rows_mb;
                if cfg.target_kl > 0.0 && kl > 1.5 * cfg.target_kl as f64 {
                    stopped = true;
                    break 'outer;
                }
                kl_sum += kl;
                vl_sum += tot.val / rows_mb;
                pl_sum += tot.pol / rows_mb;
                cf_sum += tot.clip / rows_mb;
                count += 1;
                reduce(&self.part_a[..nch * pa], pa, &mut ga);
                reduce(&self.part_c[..nch * pc], pc, &mut gc);
                if cfg.ent_coef != 0.0 {
                    for a in 0..ad {
                        ga[gn + np_a + a] -= cfg.ent_coef;
                    }
                }
                {
                    let (g_gru, rest) = ga.split_at(gn);
                    let (g_mlp, g_ls) = rest.split_at(np_a);
                    self.adam_a.step(
                        &mut [
                            &mut self.gru.as_mut().unwrap().params,
                            &mut self.actor.params,
                            &mut self.log_std,
                        ],
                        &[g_gru, g_mlp, g_ls],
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
                self.gru.as_mut().unwrap().sync();
                self.actor.sync();
                self.critic.sync();
            }
        }
        let c = count.max(1) as f64;
        (kl_sum / c, vl_sum / c, pl_sum / c, cf_sum / c, count, stopped)
    }
}
