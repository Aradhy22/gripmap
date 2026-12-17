//! The grip sensor (phase 4, step 2): recorded drives, two models that estimate from the
//! robot's own readings the floor grip under it (soft rubber) and its own tyre factors, each
//! with a variance (Gaussian likelihood), and their export to `gripmap_task::model`.
//!
//! * Window model: an MLP on the 68 base values and the last 20 readings (2 s).
//! * GRU model: a GRU over the base values, with the state kept while the robot lives.
//!
//! Targets are `ln(grip_soft)`, `ln(tyre_dry)`, `ln(tyre_wet)` (the last two constant for
//! a robot). Outputs are a mean and a log variance for each, so 6 numbers.

use crate::gru::{RecNet, RecWs};
use crate::mlp::{Mlp, with_buf, with_workspace};
use crate::optim::Adam;
use crate::ppo::reduce;
use crate::rng::Rng;
use gripmap_task::model::{GruPolicy, Model, SENSOR_OUT};
use gripmap_task::policy::{Activation, Layer, Policy};
use gripmap_task::{OBS, WINDOW_FEATURES, o};
use rayon::prelude::*;

pub const CLIP: f32 = 10.0;
const LV_MIN: f32 = -8.0;
const LV_MAX: f32 = 3.0;

/// Recorded drives (`examples/record_drives.rs`).
pub struct Drives {
    pub robots: usize,
    pub steps: usize,
    pub width: usize,
    pub data: Vec<f32>,
    /// Row index (within the robot) where the life of each row's robot began.
    life: Vec<u32>,
}

/// Names of the label columns after the base row.
pub mod label {
    pub const GRIP: usize = 0;
    pub const WET: usize = 1;
    pub const TYRE_DRY: usize = 2;
    pub const TYRE_WET: usize = 3;
    pub const GRIP_OWN: usize = 4;
    pub const VX: usize = 5;
    pub const VY: usize = 6;
    pub const WZ: usize = 7;
    pub const FRESH: usize = 8;
    pub const DRIVER: usize = 9;
    pub const TRIP_START: usize = 10;
    pub const INCIDENT: usize = 11;
}

impl Drives {
    pub fn load(path: &str) -> Result<Drives, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let nl = bytes.iter().position(|&b| b == b'\n').ok_or("no header")?;
        let head = std::str::from_utf8(&bytes[..nl]).map_err(|e| e.to_string())?;
        let num = |k: &str| -> Result<usize, String> {
            let key = format!("\"{k}\":");
            let p = head.find(&key).ok_or(format!("missing {k}"))? + key.len();
            let e = head[p..].find([',', '}']).unwrap();
            head[p..p + e].trim().parse::<usize>().map_err(|e| e.to_string())
        };
        let (robots, steps, width) = (num("robots")?, num("steps")?, num("width")?);
        if num("base")? != OBS || bytes.len() != nl + 1 + 4 * robots * steps * width {
            return Err("drives file does not match".into());
        }
        let data: Vec<f32> =
            bytes[nl + 1..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let mut d = Drives { robots, steps, width, data, life: vec![0; robots * steps] };
        for i in 0..robots {
            let mut start = 0usize;
            for t in 0..steps {
                if d.lab(i, t, label::FRESH) > 0.5 {
                    start = t;
                }
                d.life[i * steps + t] = start as u32;
            }
        }
        Ok(d)
    }

    pub fn row(&self, i: usize, t: usize) -> &[f32] {
        let k = (i * self.steps + t) * self.width;
        &self.data[k..k + self.width]
    }
    pub fn lab(&self, i: usize, t: usize, l: usize) -> f32 {
        self.row(i, t)[OBS + l]
    }
    /// Where the current life of robot `i` began, as of step `t`.
    pub fn life_start(&self, i: usize, t: usize) -> usize {
        self.life[i * self.steps + t] as usize
    }
    pub fn rows(&self) -> usize {
        self.robots * self.steps
    }

    /// 1 if the floor under the robot is slick (soft rubber grip below 0.3).
    pub fn slick(&self, i: usize, t: usize) -> f32 {
        (self.lab(i, t, label::GRIP) < 0.3) as u8 as f32
    }

    /// The targets of one row: ln grip (soft rubber), ln tyre factor dry, ln tyre factor wet.
    pub fn target(&self, i: usize, t: usize) -> [f32; 3] {
        [
            self.lab(i, t, label::GRIP).max(0.02).ln(),
            self.lab(i, t, label::TYRE_DRY).ln(),
            self.lab(i, t, label::TYRE_WET).ln(),
        ]
    }

    /// Input of the window model for step `t` of robot `i`: the base row, then the readings of
    /// the `k` steps before it (zeros before the robot's life began), oldest first.
    pub fn window_input(&self, i: usize, t: usize, k: usize, out: &mut [f32]) {
        out[..OBS].copy_from_slice(&self.row(i, t)[..OBS]);
        let ls = self.life_start(i, t);
        for j in 0..k {
            let dst = &mut out[OBS + j * WINDOW_FEATURES..OBS + (j + 1) * WINDOW_FEATURES];
            let tp = t as isize - k as isize + j as isize;
            if tp >= ls as isize {
                dst.copy_from_slice(
                    &self.row(i, tp as usize)[o::MOTION..o::MOTION + WINDOW_FEATURES],
                );
            } else {
                dst.fill(0.0);
            }
        }
    }
}

/// Mean and standard deviation of the base columns over (a subsample of) the rows; constant
/// columns get a deviation of 1.
pub fn base_stats(d: &Drives) -> (Vec<f32>, Vec<f32>) {
    let stride = (d.rows() / 400_000).max(1);
    let (mut n, mut m, mut m2) = (0.0f64, vec![0.0f64; OBS], vec![0.0f64; OBS]);
    for r in (0..d.rows()).step_by(stride) {
        let row = &d.data[r * d.width..r * d.width + OBS];
        n += 1.0;
        for j in 0..OBS {
            let x = row[j] as f64;
            let dlt = x - m[j];
            m[j] += dlt / n;
            m2[j] += dlt * (x - m[j]);
        }
    }
    let mean: Vec<f32> = m.iter().map(|&x| x as f32).collect();
    let std: Vec<f32> = m2
        .iter()
        .map(|&v| {
            let s = (v / n).sqrt() as f32;
            if s < 1e-4 { 1.0 } else { s }
        })
        .collect();
    (mean, std)
}

/// Mean and standard deviation of the three targets.
pub fn target_stats(d: &Drives) -> ([f32; 3], [f32; 3]) {
    let stride = (d.rows() / 400_000).max(1);
    let (mut n, mut m, mut m2) = (0.0f64, [0.0f64; 3], [0.0f64; 3]);
    for r in (0..d.rows()).step_by(stride) {
        let y = d.target(r / d.steps, r % d.steps);
        n += 1.0;
        for j in 0..3 {
            let dlt = y[j] as f64 - m[j];
            m[j] += dlt / n;
            m2[j] += dlt * (y[j] as f64 - m[j]);
        }
    }
    (
        [m[0] as f32, m[1] as f32, m[2] as f32],
        [(m2[0] / n).sqrt() as f32, (m2[1] / n).sqrt() as f32, (m2[2] / n).sqrt() as f32],
    )
}

/// Gaussian negative log likelihood of standardised targets `y` for outputs `out` (7 numbers).
/// Adds the gradient with respect to `out` to `d` (scaled by `scale`) and returns the loss.
fn nll(out: &[f32], y: &[f32; 4], d: &mut [f32], scale: f32) -> f32 {
    let mut loss = 0.0;
    for k in 0..3 {
        let (mu, raw) = (out[2 * k], out[2 * k + 1]);
        let lv = raw.clamp(LV_MIN, LV_MAX);
        let e = y[k] - mu;
        let inv = (-lv).exp();
        loss += 0.5 * (lv + e * e * inv);
        d[2 * k] = -e * inv * scale;
        d[2 * k + 1] =
            if raw > LV_MIN && raw < LV_MAX { 0.5 * (1.0 - e * e * inv) * scale } else { 0.0 };
    }
    // Probability of slick floor: cross entropy on the logit. A single Gaussian cannot say
    // "mostly about 0.7, but sometimes 0.15"; this output can, and it is calibrated by the loss.
    let z = out[6];
    loss += z.max(0.0) - z * y[3] + (-z.abs()).exp().ln_1p();
    d[6] = (1.0 / (1.0 + (-z).exp()) - y[3]) * scale;
    loss
}

#[derive(Clone, Debug)]
pub struct SensorConfig {
    pub seed: u64,
    pub epochs: usize,
    pub hidden: usize,
    /// GRU state size.
    pub gru: usize,
    /// Window length in steps (window model).
    pub window: usize,
    /// Window of readings in front of the GRU as well (0 = the GRU sees only the base row).
    pub gru_window: usize,
    /// Sequence length in steps and number of sequences per batch (GRU model).
    pub seq: usize,
    pub batch_seqs: usize,
    /// Rows per batch (window model).
    pub batch: usize,
    pub lr: f32,
    /// Share of robots held back to watch the loss.
    pub holdout: f32,
}

impl Default for SensorConfig {
    fn default() -> Self {
        SensorConfig {
            seed: 1,
            epochs: 12,
            hidden: 128,
            gru: 64,
            window: 20,
            gru_window: 0,
            seq: 1000,
            batch_seqs: 32,
            batch: 2048,
            lr: 1e-3,
            holdout: 0.05,
        }
    }
}

fn cosine(lr: f32, step: usize, total: usize) -> f32 {
    let f = step as f32 / total.max(1) as f32;
    lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * f).cos()))
}

/// Fold the standardisation of the targets into the last layer: outputs become the real
/// ln-values (mean) and log variances.
fn fold_targets(last: &mut Layer, ym: &[f32; 3], ys: &[f32; 3]) {
    for k in 0..3 {
        for c in 0..last.inputs {
            last.weights[(2 * k) * last.inputs + c] *= ys[k];
        }
        last.bias[2 * k] = last.bias[2 * k] * ys[k] + ym[k];
        last.bias[2 * k + 1] += 2.0 * ys[k].ln();
    }
}

fn layers_of(net: &Mlp) -> Vec<Layer> {
    let mut v = vec![];
    for l in 0..net.n_layers() {
        let (i, o) = (net.dims[l], net.dims[l + 1]);
        let off = net.offset(l);
        v.push(Layer {
            inputs: i,
            outputs: o,
            weights: net.params[off..off + o * i].to_vec(),
            bias: net.params[off + o * i..off + o * i + o].to_vec(),
        });
    }
    v
}

/// Train the window model; returns the exported model. `log` gets a line per epoch.
pub fn train_window(d: &Drives, cfg: &SensorConfig, mut log: impl FnMut(String)) -> Model {
    let k = cfg.window;
    let od = OBS + k * WINDOW_FEATURES;
    let (bm, bs) = base_stats(d);
    let (ym, ys) = target_stats(d);
    let mut mean = bm.clone();
    let mut std = bs.clone();
    for _ in 0..k {
        mean.extend_from_slice(&bm[o::MOTION..o::MOTION + WINDOW_FEATURES]);
        std.extend_from_slice(&bs[o::MOTION..o::MOTION + WINDOW_FEATURES]);
    }
    let mut rng = Rng::new(cfg.seed ^ 0x5E75);
    let mut net = Mlp::new(&[od, cfg.hidden, cfg.hidden, SENSOR_OUT], 2f32.sqrt(), 0.1, &mut rng);
    let mut adam = Adam::new(net.n_params());
    let hold_from = ((1.0 - cfg.holdout) * d.robots as f32) as usize;
    let train_rows: Vec<u32> = (0..hold_from * d.steps).map(|r| r as u32).collect();
    let hold_rows: Vec<u32> =
        (hold_from * d.steps..d.rows()).step_by(7).map(|r| r as u32).collect();
    const CH: usize = 128;
    let nb = cfg.batch;
    let nch = nb.div_ceil(CH);
    let np = net.n_params();
    let mut part = vec![0.0f32; nch * np];
    let mut grad = vec![0.0f32; np];
    let steps_per_epoch = train_rows.len() / nb;
    let total = steps_per_epoch * cfg.epochs;
    let mut perm = train_rows.clone();
    let mut step = 0;
    let (mean_f, std_f) = (&mean, &std);
    let fill = |r: usize, x: &mut [f32]| {
        let (i, t) = (r / d.steps, r % d.steps);
        d.window_input(i, t, k, x);
        for ((v, m), s) in x.iter_mut().zip(mean_f).zip(std_f) {
            *v = ((*v - m) / s).clamp(-CLIP, CLIP);
        }
    };
    let ystd = |r: usize| -> [f32; 4] {
        let (i, t) = (r / d.steps, r % d.steps);
        let y = d.target(i, t);
        [(y[0] - ym[0]) / ys[0], (y[1] - ym[1]) / ys[1], (y[2] - ym[2]) / ys[2], d.slick(i, t)]
    };
    for epoch in 0..cfg.epochs {
        let mut r = Rng::stream(cfg.seed, 77, epoch as u64);
        r.shuffle(&mut perm);
        let mut sum = 0.0f64;
        for b in 0..steps_per_epoch {
            let idx = &perm[b * nb..(b + 1) * nb];
            let net_ref = &net;
            let outs: Vec<f64> = part[..nch * np]
                .par_chunks_mut(np)
                .enumerate()
                .map(|(ci, pg)| {
                    let rows = &idx[ci * CH..((ci + 1) * CH).min(nb)];
                    let m = rows.len();
                    with_workspace(&net_ref.dims, CH, |ws| {
                        with_buf(CH * od + CH * SENSOR_OUT, |buf| {
                            let (x, dout) = buf.split_at_mut(CH * od);
                            for (q, &rr) in rows.iter().enumerate() {
                                fill(rr as usize, &mut x[q * od..(q + 1) * od]);
                            }
                            net_ref.forward(&x[..m * od], m, ws);
                            let out = ws.act.last().unwrap();
                            let mut l = 0.0f64;
                            for (q, &rr) in rows.iter().enumerate() {
                                l += nll(
                                    &out[q * SENSOR_OUT..(q + 1) * SENSOR_OUT],
                                    &ystd(rr as usize),
                                    &mut dout[q * SENSOR_OUT..(q + 1) * SENSOR_OUT],
                                    1.0 / nb as f32,
                                ) as f64;
                            }
                            net_ref.backward(&x[..m * od], m, ws, &dout[..m * SENSOR_OUT], pg);
                            l
                        })
                    })
                })
                .collect();
            sum += outs.iter().sum::<f64>() / nb as f64;
            reduce(&part[..nch * np], np, &mut grad);
            adam.step(&mut [&mut net.params], &[&grad], cosine(cfg.lr, step, total), 1.0);
            net.sync();
            step += 1;
        }
        // held-out robots
        let hl = hold_rows
            .par_chunks(CH)
            .map(|rows| {
                with_workspace(&net.dims, CH, |ws| {
                    with_buf(CH * od, |x| {
                        for (q, &rr) in rows.iter().enumerate() {
                            fill(rr as usize, &mut x[q * od..(q + 1) * od]);
                        }
                        net.forward(&x[..rows.len() * od], rows.len(), ws);
                        let out = ws.act.last().unwrap();
                        let mut dummy = [0.0f32; SENSOR_OUT];
                        rows.iter()
                            .enumerate()
                            .map(|(q, &rr)| {
                                nll(
                                    &out[q * SENSOR_OUT..(q + 1) * SENSOR_OUT],
                                    &ystd(rr as usize),
                                    &mut dummy,
                                    1.0,
                                ) as f64
                            })
                            .sum::<f64>()
                    })
                })
            })
            .sum::<f64>()
            / hold_rows.len() as f64;
        log(format!(
            "window epoch {} train nll {:.4} held-out nll {:.4} (standardised targets)",
            epoch + 1,
            sum / steps_per_epoch as f64,
            hl
        ));
    }
    let mut layers = layers_of(&net);
    fold_targets(layers.last_mut().unwrap(), &ym, &ys);
    Model::Mlp {
        policy: Policy {
            obs: od,
            activation: Activation::Tanh,
            mean,
            std,
            normalise: true,
            layers,
        },
        squash: false,
    }
}

/// Train the GRU model; returns the exported model.
pub fn train_gru(d: &Drives, cfg: &SensorConfig, mut log: impl FnMut(String)) -> Model {
    let (bm0, bs0) = base_stats(d);
    let (ym, ys) = target_stats(d);
    let kw = cfg.gru_window;
    let od = OBS + kw * WINDOW_FEATURES;
    let (mut bm, mut bs) = (bm0.clone(), bs0.clone());
    for _ in 0..kw {
        bm.extend_from_slice(&bm0[o::MOTION..o::MOTION + WINDOW_FEATURES]);
        bs.extend_from_slice(&bs0[o::MOTION..o::MOTION + WINDOW_FEATURES]);
    }
    let mut rng = Rng::new(cfg.seed ^ 0x6A3);
    let mut net = RecNet::new(od, cfg.gru, &[cfg.hidden], SENSOR_OUT, 0.1, &mut rng);
    let mut adam = Adam::new(net.n_params());
    let hold_from = ((1.0 - cfg.holdout) * d.robots as f32) as usize;
    let (l, bsz) = (cfg.seq.min(d.steps), cfg.batch_seqs);
    let per_chunk = 4usize;
    let nch = bsz.div_ceil(per_chunk);
    let np = net.n_params();
    let mut part = vec![0.0f32; nch * np];
    let mut grad = vec![0.0f32; np];
    let steps_per_epoch = (hold_from * d.steps / (l * bsz)).max(1);
    let total = steps_per_epoch * cfg.epochs;
    let mut step = 0;
    let norm_fill = |i: usize,
                     t0: usize,
                     t_len: usize,
                     m: usize,
                     q: usize,
                     x: &mut [f32],
                     fr: &mut [bool],
                     y: &mut [[f32; 4]]| {
        for t in 0..t_len {
            let row = d.row(i, t0 + t);
            let dst = &mut x[(t * m + q) * od..(t * m + q + 1) * od];
            d.window_input(i, t0 + t, kw, dst);
            for (j, v) in dst.iter_mut().enumerate() {
                *v = ((*v - bm[j]) / bs[j]).clamp(-CLIP, CLIP);
            }
            fr[t * m + q] = t == 0 || row[OBS + label::FRESH] > 0.5;
            let tg = d.target(i, t0 + t);
            y[t * m + q] = [
                (tg[0] - ym[0]) / ys[0],
                (tg[1] - ym[1]) / ys[1],
                (tg[2] - ym[2]) / ys[2],
                d.slick(i, t0 + t),
            ];
        }
    };
    // Evaluate the loss on held-out robots, whole sequences from their start.
    let hold_loss = |net: &RecNet| -> f64 {
        let robots: Vec<usize> = (hold_from..d.robots).collect();
        let (s, n) = robots
            .par_iter()
            .map(|&i| {
                let t_len = d.steps;
                let mut x = vec![0.0f32; t_len * od];
                let mut fr = vec![false; t_len];
                let mut y = vec![[0.0f32; 4]; t_len];
                norm_fill(i, 0, t_len, 1, 0, &mut x, &mut fr, &mut y);
                let mut ws = net.workspace(t_len);
                net.forward(&x, &fr, &vec![0.0; net.hid()], t_len, 1, &mut ws);
                let out = ws.m.act.last().unwrap();
                let mut dummy = [0.0f32; SENSOR_OUT];
                let mut s = 0.0f64;
                for t in 0..t_len {
                    s += nll(&out[t * SENSOR_OUT..(t + 1) * SENSOR_OUT], &y[t], &mut dummy, 1.0)
                        as f64;
                }
                (s, t_len)
            })
            .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        s / n as f64
    };
    for epoch in 0..cfg.epochs {
        let mut sum = 0.0f64;
        for b in 0..steps_per_epoch {
            let mut r = Rng::stream(cfg.seed, 99, (epoch * steps_per_epoch + b) as u64);
            let picks: Vec<(usize, usize)> = (0..bsz)
                .map(|_| {
                    let i = r.below(hold_from);
                    let t0 = if r.uniform() < 0.5 { 0 } else { r.below(d.steps - l + 1) };
                    (i, t0)
                })
                .collect();
            let net_ref = &net;
            let outs: Vec<f64> = part[..nch * np]
                .par_chunks_mut(np)
                .enumerate()
                .map(|(ci, pg)| {
                    let seqs = &picks[ci * per_chunk..((ci + 1) * per_chunk).min(bsz)];
                    let m = seqs.len();
                    let rows = l * m;
                    let mut x = vec![0.0f32; rows * od];
                    let mut fr = vec![false; rows];
                    let mut y = vec![[0.0f32; 4]; rows];
                    for (q, &(i, t0)) in seqs.iter().enumerate() {
                        norm_fill(i, t0, l, m, q, &mut x, &mut fr, &mut y);
                    }
                    let mut ws: RecWs = net_ref.workspace(rows);
                    net_ref.forward(&x, &fr, &vec![0.0; m * net_ref.hid()], l, m, &mut ws);
                    let out = ws.m.act.last().unwrap();
                    let mut dout = vec![0.0f32; rows * SENSOR_OUT];
                    let mut loss = 0.0f64;
                    for q in 0..rows {
                        loss += nll(
                            &out[q * SENSOR_OUT..(q + 1) * SENSOR_OUT],
                            &y[q],
                            &mut dout[q * SENSOR_OUT..(q + 1) * SENSOR_OUT],
                            1.0 / (bsz * l) as f32,
                        ) as f64;
                    }
                    net_ref.backward(&x, &fr, l, m, &mut ws, &dout, pg);
                    loss
                })
                .collect();
            sum += outs.iter().sum::<f64>() / (bsz * l) as f64;
            reduce(&part[..nch * np], np, &mut grad);
            let ng = net.gru.n();
            {
                let (gg, gm) = grad.split_at(ng);
                adam.step(
                    &mut [&mut net.gru.params, &mut net.mlp.params],
                    &[gg, gm],
                    cosine(cfg.lr, step, total),
                    1.0,
                );
            }
            net.sync();
            step += 1;
        }
        log(format!(
            "gru epoch {} train nll {:.4} held-out nll {:.4} (standardised targets)",
            epoch + 1,
            sum / steps_per_epoch as f64,
            hold_loss(&net)
        ));
    }
    Model::Gru(export_gru(&net, &bm, &bs, Some((&ym, &ys))))
}

/// A trained `RecNet` as a `GruPolicy`; with `targets`, their standardisation is folded
/// into the output layer (linear output, a sensor), without it the output is tanh (a driver).
pub fn export_gru(
    net: &RecNet,
    mean: &[f32],
    std: &[f32],
    targets: Option<(&[f32; 3], &[f32; 3])>,
) -> GruPolicy {
    export_parts(net.od, &net.gru, &net.mlp, mean, std, targets)
}

/// As `export_gru`, from the parts.
pub fn export_parts(
    od: usize,
    gru: &crate::gru::Gru,
    mlp: &Mlp,
    mean: &[f32],
    std: &[f32],
    targets: Option<(&[f32; 3], &[f32; 3])>,
) -> GruPolicy {
    let hd = gru.hid;
    let p = &gru.params;
    let (h3, o1) = (3 * hd, 3 * hd * od);
    let mut layers = layers_of(mlp);
    if let Some((ym, ys)) = targets {
        fold_targets(layers.last_mut().unwrap(), ym, ys);
    }
    GruPolicy {
        obs: od,
        hid: hd,
        normalise: true,
        mean: mean.to_vec(),
        std: std.to_vec(),
        wx: p[..o1].to_vec(),
        bx: p[o1..o1 + h3].to_vec(),
        wh: p[o1 + h3..o1 + h3 + h3 * hd].to_vec(),
        bh: p[o1 + h3 + h3 * hd..].to_vec(),
        activation: Activation::Tanh,
        layers,
        squash: targets.is_none(),
    }
}

// --- the hindsight sensor (phase 5) --------------------------------------------------------

pub use gripmap_task::shared_map::situation_inputs;
use gripmap_task::shared_map::{HIND_HALF, HIND_IN, HIND_ROWS};

/// Whether step `t` of robot `i` has a full hindsight window inside one life.
pub fn hind_ok(d: &Drives, i: usize, t: usize) -> bool {
    t >= HIND_HALF && t + HIND_HALF < d.steps && d.life_start(i, t + HIND_HALF) <= t - HIND_HALF
}

/// Input of the hindsight sensor for step `t`: every second reading from `t - 20` to `t + 20`.
pub fn hind_input(d: &Drives, i: usize, t: usize, out: &mut [f32]) {
    for k in 0..HIND_ROWS {
        let tp = t - HIND_HALF + 2 * k;
        out[k * WINDOW_FEATURES..(k + 1) * WINDOW_FEATURES]
            .copy_from_slice(&d.row(i, tp)[o::MOTION..o::MOTION + WINDOW_FEATURES]);
    }
}

/// All rows of the files with a full window: (file, robot, step).
pub fn hind_rows(
    ds: &[Drives],
    robots: impl Fn(usize) -> std::ops::Range<usize>,
) -> Vec<(u8, u32, u32)> {
    let mut v = vec![];
    for (f, d) in ds.iter().enumerate() {
        for i in robots(f) {
            for t in HIND_HALF..d.steps.saturating_sub(HIND_HALF) {
                if hind_ok(d, i, t) {
                    v.push((f as u8, i as u32, t as u32));
                }
            }
        }
    }
    v
}

fn bce(z: f32, y: f32, d: &mut f32, scale: f32) -> f32 {
    *d = (1.0 / (1.0 + (-z).exp()) - y) * scale;
    z.max(0.0) - z * y + (-z.abs()).exp().ln_1p()
}

/// Train the hindsight sensor: an MLP from the 21 x 13 readings to the logit of slick floor
/// under the robot at the middle of the window. 5% of the robots of every file are held out.
/// Returns the policy (linear output) and the base rate of slick floor in the training rows.
pub fn train_hindsight(
    ds: &[Drives],
    cfg: &SensorConfig,
    log: impl FnMut(String),
) -> (Policy, f32) {
    train_logit(ds, cfg, &(0..HIND_IN).collect::<Vec<_>>(), log)
}

/// As `train_hindsight`, on the inputs `sel` of the 273 of the window only.
pub fn train_logit(
    ds: &[Drives],
    cfg: &SensorConfig,
    sel: &[usize],
    mut log: impl FnMut(String),
) -> (Policy, f32) {
    let od = sel.len();
    let mut full = vec![0.0f32; HIND_IN];
    let hold = |f: usize| ((1.0 - cfg.holdout) * ds[f].robots as f32) as usize;
    let train_rows = hind_rows(ds, |f| 0..hold(f));
    let hold_rows: Vec<_> =
        hind_rows(ds, |f| hold(f)..ds[f].robots).into_iter().step_by(5).collect();
    // normalisation and base rate
    let (mut m, mut m2, mut n, mut pos) = (vec![0.0f64; od], vec![0.0f64; od], 0.0f64, 0.0f64);
    let mut x = vec![0.0f32; od];
    for &(f, i, t) in train_rows.iter().step_by(37) {
        hind_input(&ds[f as usize], i as usize, t as usize, &mut full);
        for (v, &j) in x.iter_mut().zip(sel) {
            *v = full[j];
        }
        n += 1.0;
        for j in 0..od {
            let v = x[j] as f64;
            let dl = v - m[j];
            m[j] += dl / n;
            m2[j] += dl * (v - m[j]);
        }
    }
    for &(f, i, t) in &train_rows {
        pos += ds[f as usize].slick(i as usize, t as usize) as f64;
    }
    let base = (pos / train_rows.len() as f64) as f32;
    let mean: Vec<f32> = m.iter().map(|&v| v as f32).collect();
    let std: Vec<f32> = m2
        .iter()
        .map(|&v| {
            let s = (v / n).sqrt() as f32;
            if s < 1e-4 { 1.0 } else { s }
        })
        .collect();
    log(format!(
        "hindsight: {} train rows, {} held-out rows, base rate of slick {:.4}",
        train_rows.len(),
        hold_rows.len(),
        base
    ));
    let mut rng = Rng::new(cfg.seed ^ 0x4811);
    let mut net = Mlp::new(&[od, cfg.hidden, cfg.hidden, 1], 2f32.sqrt(), 0.1, &mut rng);
    let mut adam = Adam::new(net.n_params());
    const CH: usize = 128;
    let nb = cfg.batch;
    let nch = nb.div_ceil(CH);
    let np = net.n_params();
    let mut part = vec![0.0f32; nch * np];
    let mut grad = vec![0.0f32; np];
    let steps_per_epoch = train_rows.len() / nb;
    let total = steps_per_epoch * cfg.epochs;
    let mut perm: Vec<u32> = (0..train_rows.len() as u32).collect();
    let mut step = 0;
    let (mean_f, std_f) = (&mean, &std);
    let fill = |r: (u8, u32, u32), x: &mut [f32]| {
        let mut full = [0.0f32; HIND_IN];
        hind_input(&ds[r.0 as usize], r.1 as usize, r.2 as usize, &mut full);
        for (v, &j) in x.iter_mut().zip(sel) {
            *v = full[j];
        }
        for ((v, m), s) in x.iter_mut().zip(mean_f).zip(std_f) {
            *v = ((*v - m) / s).clamp(-CLIP, CLIP);
        }
    };
    for epoch in 0..cfg.epochs {
        let mut r = Rng::stream(cfg.seed, 78, epoch as u64);
        r.shuffle(&mut perm);
        let mut sum = 0.0f64;
        for b in 0..steps_per_epoch {
            let idx = &perm[b * nb..(b + 1) * nb];
            let net_ref = &net;
            let rows_ref = &train_rows;
            let outs: Vec<f64> = part[..nch * np]
                .par_chunks_mut(np)
                .enumerate()
                .map(|(ci, pg)| {
                    let rows = &idx[ci * CH..((ci + 1) * CH).min(nb)];
                    let m = rows.len();
                    with_workspace(&net_ref.dims, CH, |ws| {
                        with_buf(CH * od + CH, |buf| {
                            let (x, dout) = buf.split_at_mut(CH * od);
                            for (q, &rr) in rows.iter().enumerate() {
                                fill(rows_ref[rr as usize], &mut x[q * od..(q + 1) * od]);
                            }
                            net_ref.forward(&x[..m * od], m, ws);
                            let out = ws.act.last().unwrap();
                            let mut l = 0.0f64;
                            for (q, &rr) in rows.iter().enumerate() {
                                let (f, i, t) = rows_ref[rr as usize];
                                let y = ds[f as usize].slick(i as usize, t as usize);
                                l += bce(out[q], y, &mut dout[q], 1.0 / nb as f32) as f64;
                            }
                            net_ref.backward(&x[..m * od], m, ws, &dout[..m], pg);
                            l
                        })
                    })
                })
                .collect();
            sum += outs.iter().sum::<f64>() / nb as f64;
            reduce(&part[..nch * np], np, &mut grad);
            adam.step(&mut [&mut net.params], &[&grad], cosine(cfg.lr, step, total), 1.0);
            net.sync();
            step += 1;
        }
        let hl = hold_rows
            .par_chunks(CH)
            .map(|rows| {
                with_workspace(&net.dims, CH, |ws| {
                    with_buf(CH * od, |x| {
                        for (q, &rr) in rows.iter().enumerate() {
                            fill(rr, &mut x[q * od..(q + 1) * od]);
                        }
                        net.forward(&x[..rows.len() * od], rows.len(), ws);
                        let out = ws.act.last().unwrap();
                        let mut dummy = 0.0f32;
                        rows.iter()
                            .enumerate()
                            .map(|(q, &(f, i, t))| {
                                bce(
                                    out[q],
                                    ds[f as usize].slick(i as usize, t as usize),
                                    &mut dummy,
                                    1.0,
                                ) as f64
                            })
                            .sum::<f64>()
                    })
                })
            })
            .sum::<f64>()
            / hold_rows.len() as f64;
        log(format!(
            "hindsight epoch {} train loss {:.4} held-out loss {:.4}",
            epoch + 1,
            sum / steps_per_epoch as f64,
            hl
        ));
    }
    let layers = layers_of(&net);
    (Policy { obs: od, activation: Activation::Tanh, mean, std, normalise: true, layers }, base)
}
