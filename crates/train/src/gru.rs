//! A GRU layer, forward and backward through time by hand (same style as `mlp.rs`).
//!
//! Gates as in PyTorch (reset gate applied after the recurrent product):
//!
//! ```text
//! r = sigmoid(Wir x + bir + Whr h + bhr)
//! z = sigmoid(Wiz x + biz + Whz h + bhz)
//! n = tanh(Win x + bin + r * (Whn h + bhn))
//! h' = (1 - z) * n + z * h
//! ```
//!
//! Parameters in one flat vector: `Wx` (3H x inputs, rows r, z, n), `bx` (3H), `Wh` (3H x H),
//! `bh` (3H). Sequences are laid out time-major: row `t * m + r` is robot `r` at step `t`.
//! `fresh[t * m + r]` clears the state of robot `r` before step `t` (a replaced robot).
//! All sums run in a fixed order inside one call, so results do not depend on threads.

use crate::kernel::{gemm, tanh_slice};
use crate::mlp::{Mlp, Workspace, orthogonal};
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct Gru {
    pub inp: usize,
    pub hid: usize,
    pub params: Vec<f32>,
    /// Transposed copies for the forward products (inputs x 3H, H x 3H); `sync` rebuilds them.
    wxt: Vec<f32>,
    wht: Vec<f32>,
}

/// Scratch space for sequences of at most `cap` rows (steps times robots).
pub struct GruWs {
    pub hid: usize,
    pub inp: usize,
    pub cap: usize,
    gi: Vec<f32>,
    r: Vec<f32>,
    z: Vec<f32>,
    n: Vec<f32>,
    ghn: Vec<f32>,
    hp: Vec<f32>,
    /// The state after every step (the output of the layer).
    pub h: Vec<f32>,
    gh: Vec<f32>,
    rz: Vec<f32>,
    dgi: Vec<f32>,
    dgh: Vec<f32>,
    dh: Vec<f32>,
    dh2: Vec<f32>,
    tmp: Vec<f32>,
}

impl GruWs {
    pub fn new(inp: usize, hid: usize, cap: usize) -> Self {
        let z = |n: usize| vec![0.0f32; n];
        GruWs {
            hid,
            inp,
            cap,
            gi: z(cap * 3 * hid),
            r: z(cap * hid),
            z: z(cap * hid),
            n: z(cap * hid),
            ghn: z(cap * hid),
            hp: z(cap * hid),
            h: z(cap * hid),
            gh: z(cap * 3 * hid),
            rz: z(cap * 2 * hid),
            dgi: z(cap * 3 * hid),
            dgh: z(cap * 3 * hid),
            dh: z(cap * hid),
            dh2: z(cap * hid),
            tmp: z(3 * hid * inp.max(hid)),
        }
    }
}

impl Gru {
    pub fn n_params(inp: usize, hid: usize) -> usize {
        3 * hid * (inp + hid + 2)
    }

    pub fn new(inp: usize, hid: usize, rng: &mut Rng) -> Self {
        let mut params = orthogonal(3 * hid, inp, 1.0, rng);
        params.extend(std::iter::repeat_n(0.0, 3 * hid));
        for g in 0..3 {
            params.extend(orthogonal(hid, hid, 1.0, rng));
            let _ = g;
        }
        params.extend(std::iter::repeat_n(0.0, 3 * hid));
        // A positive bias on the update gate: the state is kept unless the input says otherwise.
        for j in 0..hid {
            params[3 * hid * inp + hid + j] = 1.0;
        }
        Self::from_params(inp, hid, params)
    }

    pub fn from_params(inp: usize, hid: usize, params: Vec<f32>) -> Self {
        assert_eq!(params.len(), Self::n_params(inp, hid));
        let mut g =
            Gru { inp, hid, wxt: vec![0.0; 3 * hid * inp], wht: vec![0.0; 3 * hid * hid], params };
        g.sync();
        g
    }

    pub fn n(&self) -> usize {
        self.params.len()
    }
    fn o_bx(&self) -> usize {
        3 * self.hid * self.inp
    }
    fn o_wh(&self) -> usize {
        self.o_bx() + 3 * self.hid
    }
    fn o_bh(&self) -> usize {
        self.o_wh() + 3 * self.hid * self.hid
    }

    pub fn sync(&mut self) {
        let (h3, i, h) = (3 * self.hid, self.inp, self.hid);
        for r in 0..h3 {
            for c in 0..i {
                self.wxt[c * h3 + r] = self.params[r * i + c];
            }
        }
        let o = self.o_wh();
        for r in 0..h3 {
            for c in 0..h {
                self.wht[c * h3 + r] = self.params[o + r * h + c];
            }
        }
    }

    /// Run `t_len` steps for `m` robots. `x` is `t_len * m` rows of `inp`; `h0` is `m` rows of
    /// the state before step 0. The states after each step are in `ws.h`.
    pub fn forward(
        &self,
        x: &[f32],
        fresh: &[bool],
        h0: &[f32],
        t_len: usize,
        m: usize,
        ws: &mut GruWs,
    ) {
        let (hd, h3) = (self.hid, 3 * self.hid);
        let rows = t_len * m;
        assert!(rows <= ws.cap && ws.hid == hd && ws.inp == self.inp);
        let bx = &self.params[self.o_bx()..self.o_bx() + h3];
        let bh = &self.params[self.o_bh()..self.o_bh() + h3];
        for r in 0..rows {
            ws.gi[r * h3..(r + 1) * h3].copy_from_slice(bx);
        }
        gemm(x, self.inp, 1, &self.wxt, h3, &mut ws.gi, h3, rows, self.inp, h3, true);
        for t in 0..t_len {
            let r0 = t * m;
            for r in 0..m {
                let dst = (r0 + r) * hd;
                if fresh[r0 + r] {
                    ws.hp[dst..dst + hd].fill(0.0);
                } else if t == 0 {
                    ws.hp[dst..dst + hd].copy_from_slice(&h0[r * hd..(r + 1) * hd]);
                } else {
                    let src = (r0 - m + r) * hd;
                    let (a, b) = ws.h.split_at(dst);
                    ws.hp[dst..dst + hd].copy_from_slice(&a[src..src + hd]);
                    let _ = b;
                }
                ws.gh[r * h3..(r + 1) * h3].copy_from_slice(bh);
            }
            gemm(
                &ws.hp[r0 * hd..(r0 + m) * hd],
                hd,
                1,
                &self.wht,
                h3,
                &mut ws.gh,
                h3,
                m,
                hd,
                h3,
                true,
            );
            // r and z: sigmoid(a) = 0.5 + 0.5 tanh(a / 2)
            for r in 0..m {
                for j in 0..2 * hd {
                    ws.rz[r * 2 * hd + j] = 0.5 * (ws.gi[(r0 + r) * h3 + j] + ws.gh[r * h3 + j]);
                }
            }
            tanh_slice(&mut ws.rz[..m * 2 * hd]);
            for r in 0..m {
                for j in 0..hd {
                    ws.r[(r0 + r) * hd + j] = 0.5 + 0.5 * ws.rz[r * 2 * hd + j];
                    ws.z[(r0 + r) * hd + j] = 0.5 + 0.5 * ws.rz[r * 2 * hd + hd + j];
                    let g = ws.gh[r * h3 + 2 * hd + j];
                    ws.ghn[(r0 + r) * hd + j] = g;
                    ws.n[(r0 + r) * hd + j] =
                        ws.gi[(r0 + r) * h3 + 2 * hd + j] + ws.r[(r0 + r) * hd + j] * g;
                }
            }
            tanh_slice(&mut ws.n[r0 * hd..(r0 + m) * hd]);
            for k in r0 * hd..(r0 + m) * hd {
                ws.h[k] = (1.0 - ws.z[k]) * ws.n[k] + ws.z[k] * ws.hp[k];
            }
        }
    }

    /// Backward after `forward` with the same arguments. `dh_out` (rows x H) is the gradient
    /// of the loss with respect to the state after every step, as used by the layers above.
    /// Overwrites `grad` (layout of `params`); writes the gradient with respect to `x` if
    /// given. Returns nothing about the initial state (training starts from stored states).
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        x: &[f32],
        fresh: &[bool],
        t_len: usize,
        m: usize,
        ws: &mut GruWs,
        dh_out: &[f32],
        grad: &mut [f32],
        dx: Option<&mut [f32]>,
    ) {
        let (hd, h3, inp) = (self.hid, 3 * self.hid, self.inp);
        let rows = t_len * m;
        ws.dh2[..m * hd].fill(0.0); // gradient arriving from the next step
        for t in (0..t_len).rev() {
            let r0 = t * m;
            for r in 0..m {
                for j in 0..hd {
                    let k = (r0 + r) * hd + j;
                    let dh = dh_out[k] + ws.dh2[r * hd + j];
                    let (rr, zz, nn) = (ws.r[k], ws.z[k], ws.n[k]);
                    let dn_pre = dh * (1.0 - zz) * (1.0 - nn * nn);
                    let dz_pre = dh * (ws.hp[k] - nn) * zz * (1.0 - zz);
                    let dr_pre = dn_pre * ws.ghn[k] * rr * (1.0 - rr);
                    let gi = (r0 + r) * h3 + j;
                    ws.dgi[gi] = dr_pre;
                    ws.dgi[gi + hd] = dz_pre;
                    ws.dgi[gi + 2 * hd] = dn_pre;
                    ws.dgh[gi] = dr_pre;
                    ws.dgh[gi + hd] = dz_pre;
                    ws.dgh[gi + 2 * hd] = dn_pre * rr;
                    ws.dh[r * hd + j] = dh * zz; // straight through the update gate
                }
            }
            // to the previous state: dgh * Wh
            let wh = &self.params[self.o_wh()..self.o_wh() + h3 * hd];
            gemm(&ws.dgh[r0 * h3..(r0 + m) * h3], h3, 1, wh, hd, &mut ws.dh, hd, m, h3, hd, true);
            for r in 0..m {
                if fresh[r0 + r] {
                    ws.dh[r * hd..(r + 1) * hd].fill(0.0);
                }
            }
            ws.dh2[..m * hd].copy_from_slice(&ws.dh[..m * hd]);
        }
        // weight gradients over all rows
        let (g_wx, rest) = grad.split_at_mut(self.o_bx());
        let (g_bx, rest) = rest.split_at_mut(h3);
        let (g_wh, g_bh) = rest.split_at_mut(h3 * hd);
        // dWx[o][i] = sum_rows dgi[row][o] * x[row][i]
        gemm(x, 1, inp, &ws.dgi, h3, &mut ws.tmp[..inp * h3], h3, inp, rows, h3, false);
        for o in 0..h3 {
            for i in 0..inp {
                g_wx[o * inp + i] = ws.tmp[i * h3 + o];
            }
        }
        gemm(&ws.hp, 1, hd, &ws.dgh, h3, &mut ws.tmp[..hd * h3], h3, hd, rows, h3, false);
        for o in 0..h3 {
            for i in 0..hd {
                g_wh[o * hd + i] = ws.tmp[i * h3 + o];
            }
        }
        g_bx.fill(0.0);
        g_bh.fill(0.0);
        for r in 0..rows {
            for o in 0..h3 {
                g_bx[o] += ws.dgi[r * h3 + o];
                g_bh[o] += ws.dgh[r * h3 + o];
            }
        }
        if let Some(dx) = dx {
            let wx = &self.params[..h3 * inp];
            gemm(&ws.dgi, h3, 1, wx, inp, dx, inp, rows, h3, inp, false);
        }
    }
}

/// A recurrent network: a GRU over the (normalised) input, then an MLP on the input and the
/// state together. Used for the recurrent driver and for the grip sensor.
#[derive(Clone, Debug)]
pub struct RecNet {
    pub od: usize,
    pub gru: Gru,
    /// Layer sizes `[od + hid, ..., out]`.
    pub mlp: Mlp,
}

pub struct RecWs {
    pub g: GruWs,
    pub m: Workspace,
    cat: Vec<f32>,
    dcat: Vec<f32>,
    dh: Vec<f32>,
    od: usize,
    hid: usize,
    dims: Vec<usize>,
    cap: usize,
}

/// Borrowed view of a recurrent network: what `RecNet` and the trainer both run.
#[derive(Clone, Copy)]
pub struct RecRef<'a> {
    pub od: usize,
    pub gru: &'a Gru,
    pub mlp: &'a Mlp,
}

impl RecNet {
    pub fn new(
        od: usize,
        hid: usize,
        hidden: &[usize],
        out: usize,
        out_gain: f32,
        rng: &mut Rng,
    ) -> Self {
        let gru = Gru::new(od, hid, rng);
        let mut dims = vec![od + hid];
        dims.extend_from_slice(hidden);
        dims.push(out);
        let mlp = Mlp::new(&dims, 2f32.sqrt(), out_gain, rng);
        RecNet { od, gru, mlp }
    }

    pub fn as_ref(&self) -> RecRef<'_> {
        RecRef { od: self.od, gru: &self.gru, mlp: &self.mlp }
    }
    pub fn hid(&self) -> usize {
        self.gru.hid
    }
    pub fn out_size(&self) -> usize {
        self.mlp.out_size()
    }
    pub fn n_params(&self) -> usize {
        self.gru.n() + self.mlp.n_params()
    }
    pub fn sync(&mut self) {
        self.gru.sync();
        self.mlp.sync();
    }
    pub fn workspace(&self, cap: usize) -> RecWs {
        self.as_ref().workspace(cap)
    }
    pub fn forward(
        &self,
        x: &[f32],
        fresh: &[bool],
        h0: &[f32],
        t_len: usize,
        m: usize,
        ws: &mut RecWs,
    ) {
        self.as_ref().forward(x, fresh, h0, t_len, m, ws)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        x: &[f32],
        fresh: &[bool],
        t_len: usize,
        m: usize,
        ws: &mut RecWs,
        dout: &[f32],
        grad: &mut [f32],
    ) {
        self.as_ref().backward(x, fresh, t_len, m, ws, dout, grad)
    }
}

impl RecRef<'_> {
    pub fn hid(&self) -> usize {
        self.gru.hid
    }
    pub fn workspace(&self, cap: usize) -> RecWs {
        RecWs {
            g: GruWs::new(self.od, self.gru.hid, cap),
            m: Workspace::new(&self.mlp.dims, cap),
            cat: vec![0.0; cap * (self.od + self.gru.hid)],
            dcat: vec![0.0; cap * (self.od + self.gru.hid)],
            dh: vec![0.0; cap * self.gru.hid],
            od: self.od,
            hid: self.gru.hid,
            dims: self.mlp.dims.clone(),
            cap,
        }
    }

    /// `t_len * m` rows of normalised input, time-major. The outputs are in
    /// `ws.m.act.last()` and the states after each step in `ws.g.h`.
    pub fn forward(
        &self,
        x: &[f32],
        fresh: &[bool],
        h0: &[f32],
        t_len: usize,
        m: usize,
        ws: &mut RecWs,
    ) {
        let (od, hd) = (self.od, self.gru.hid);
        let rows = t_len * m;
        self.gru.forward(x, fresh, h0, t_len, m, &mut ws.g);
        for r in 0..rows {
            ws.cat[r * (od + hd)..r * (od + hd) + od].copy_from_slice(&x[r * od..(r + 1) * od]);
            ws.cat[r * (od + hd) + od..(r + 1) * (od + hd)]
                .copy_from_slice(&ws.g.h[r * hd..(r + 1) * hd]);
        }
        self.mlp.forward(&ws.cat[..rows * (od + hd)], rows, &mut ws.m);
    }

    /// Backward after `forward`; `dout` is the gradient at the outputs. `grad` has the layout
    /// `[gru params, mlp params]` and is overwritten.
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        x: &[f32],
        fresh: &[bool],
        t_len: usize,
        m: usize,
        ws: &mut RecWs,
        dout: &[f32],
        grad: &mut [f32],
    ) {
        let (od, hd) = (self.od, self.gru.hid);
        let rows = t_len * m;
        let (gg, gm) = grad.split_at_mut(self.gru.n());
        self.mlp.backward_to_input(
            &ws.cat[..rows * (od + hd)],
            rows,
            &mut ws.m,
            dout,
            gm,
            &mut ws.dcat,
        );
        for r in 0..rows {
            ws.dh[r * hd..(r + 1) * hd]
                .copy_from_slice(&ws.dcat[r * (od + hd) + od..(r + 1) * (od + hd)]);
        }
        let RecWs { g, dh, .. } = ws;
        self.gru.backward(x, fresh, t_len, m, g, &dh[..rows * hd], gg, None);
    }
}

thread_local! {
    static REC_POOL: std::cell::RefCell<Vec<RecWs>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` with a per-thread, reused workspace for at most `cap` rows of this network.
pub fn with_rec_ws<R>(net: RecRef<'_>, cap: usize, f: impl FnOnce(&mut RecWs) -> R) -> R {
    let mut ws = REC_POOL.with(|p| {
        let mut p = p.borrow_mut();
        match p.iter().position(|w| {
            w.od == net.od && w.hid == net.gru.hid && w.dims == net.mlp.dims && w.cap >= cap
        }) {
            Some(i) => p.swap_remove(i),
            None => net.workspace(cap),
        }
    });
    let r = f(&mut ws);
    REC_POOL.with(|p| p.borrow_mut().push(ws));
    r
}

thread_local! {
    static GRU_POOL: std::cell::RefCell<Vec<GruWs>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` with a per-thread, reused workspace for at most `cap` rows.
pub fn with_gru_ws<R>(inp: usize, hid: usize, cap: usize, f: impl FnOnce(&mut GruWs) -> R) -> R {
    let mut ws = GRU_POOL.with(|p| {
        let mut p = p.borrow_mut();
        match p.iter().position(|w| w.hid == hid && w.inp == inp && w.cap >= cap) {
            Some(i) => p.swap_remove(i),
            None => GruWs::new(inp, hid, cap),
        }
    });
    let r = f(&mut ws);
    GRU_POOL.with(|p| p.borrow_mut().push(ws));
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup(
        seed: u64,
        inp: usize,
        hid: usize,
        t_len: usize,
        m: usize,
    ) -> (Gru, Vec<f32>, Vec<bool>, Vec<f32>, Vec<f32>) {
        let mut rng = Rng::new(seed);
        let mut g = Gru::new(inp, hid, &mut rng);
        for p in g.params.iter_mut() {
            *p += 0.1 * rng.normal();
        }
        g.sync();
        let x: Vec<f32> = (0..t_len * m * inp).map(|_| rng.normal()).collect();
        let fresh: Vec<bool> = (0..t_len * m).map(|_| rng.uniform() < 0.15).collect();
        let h0: Vec<f32> = (0..m * hid).map(|_| 0.5 * rng.normal()).collect();
        let tgt: Vec<f32> = (0..t_len * m * hid).map(|_| 0.5 * rng.normal()).collect();
        (g, x, fresh, h0, tgt)
    }

    fn loss(
        g: &Gru,
        x: &[f32],
        fresh: &[bool],
        h0: &[f32],
        tgt: &[f32],
        t: usize,
        m: usize,
    ) -> f64 {
        let mut ws = GruWs::new(g.inp, g.hid, t * m);
        g.forward(x, fresh, h0, t, m, &mut ws);
        ws.h[..t * m * g.hid].iter().zip(tgt).map(|(a, b)| 0.5 * ((a - b) as f64).powi(2)).sum()
    }

    /// Gradients of the parameters and of the inputs against central finite differences,
    /// through a sequence with replaced robots (state cleared) and a stored initial state.
    #[test]
    fn gradient_matches_finite_differences() {
        let (inp, hid, t_len, m) = (5usize, 7usize, 9usize, 4usize);
        let (g, x, fresh, h0, tgt) = setup(11, inp, hid, t_len, m);
        let mut ws = GruWs::new(inp, hid, t_len * m);
        g.forward(&x, &fresh, &h0, t_len, m, &mut ws);
        let dh: Vec<f32> = ws.h[..t_len * m * hid].iter().zip(&tgt).map(|(a, b)| a - b).collect();
        let mut grad = vec![0.0f32; g.n()];
        let mut dx = vec![0.0f32; x.len()];
        g.backward(&x, &fresh, t_len, m, &mut ws, &dh, &mut grad, Some(&mut dx));
        let eps = 1e-2f32;
        let mut worst = 0.0f64;
        for j in 0..g.n() {
            let (mut p, mut q) = (g.clone(), g.clone());
            p.params[j] += eps;
            p.sync();
            q.params[j] -= eps;
            q.sync();
            let fd = (loss(&p, &x, &fresh, &h0, &tgt, t_len, m)
                - loss(&q, &x, &fresh, &h0, &tgt, t_len, m))
                / (2.0 * eps as f64);
            worst = worst.max((fd - grad[j] as f64).abs() / (1.0 + fd.abs()));
        }
        assert!(worst < 3e-3, "worst relative parameter gradient error {worst}");
        let mut worst = 0.0f64;
        for j in 0..x.len() {
            let (mut p, mut q) = (x.clone(), x.clone());
            p[j] += eps;
            q[j] -= eps;
            let fd = (loss(&g, &p, &fresh, &h0, &tgt, t_len, m)
                - loss(&g, &q, &fresh, &h0, &tgt, t_len, m))
                / (2.0 * eps as f64);
            worst = worst.max((fd - dx[j] as f64).abs() / (1.0 + fd.abs()));
        }
        assert!(worst < 3e-3, "worst relative input gradient error {worst}");
    }

    /// The recurrent network (GRU, then MLP on input and state) against finite differences.
    #[test]
    fn recnet_gradient_matches_finite_differences() {
        let (od, hid, t_len, m) = (4usize, 6usize, 7usize, 3usize);
        let mut rng = Rng::new(21);
        let mut net = RecNet::new(od, hid, &[8], 2, 1.0, &mut rng);
        for p in net.gru.params.iter_mut().chain(net.mlp.params.iter_mut()) {
            *p += 0.1 * rng.normal();
        }
        net.sync();
        let x: Vec<f32> = (0..t_len * m * od).map(|_| rng.normal()).collect();
        let fresh: Vec<bool> = (0..t_len * m).map(|_| rng.uniform() < 0.2).collect();
        let h0: Vec<f32> = (0..m * hid).map(|_| 0.5 * rng.normal()).collect();
        let tgt: Vec<f32> = (0..t_len * m * 2).map(|_| rng.normal()).collect();
        let loss = |net: &RecNet| -> f64 {
            let mut ws = net.workspace(t_len * m);
            net.forward(&x, &fresh, &h0, t_len, m, &mut ws);
            ws.m.act.last().unwrap()[..t_len * m * 2]
                .iter()
                .zip(&tgt)
                .map(|(a, b)| 0.5 * ((a - b) as f64).powi(2))
                .sum()
        };
        let mut ws = net.workspace(t_len * m);
        net.forward(&x, &fresh, &h0, t_len, m, &mut ws);
        let dout: Vec<f32> = ws.m.act.last().unwrap()[..t_len * m * 2]
            .iter()
            .zip(&tgt)
            .map(|(a, b)| a - b)
            .collect();
        let mut grad = vec![0.0f32; net.n_params()];
        net.backward(&x, &fresh, t_len, m, &mut ws, &dout, &mut grad);
        let ng = net.gru.n();
        let mut worst = 0.0f64;
        let eps = 1e-2f32;
        for j in 0..net.n_params() {
            let (mut p, mut q) = (net.clone(), net.clone());
            let (pp, qq) = if j < ng {
                (&mut p.gru.params[j], &mut q.gru.params[j])
            } else {
                (&mut p.mlp.params[j - ng], &mut q.mlp.params[j - ng])
            };
            *pp += eps;
            *qq -= eps;
            p.sync();
            q.sync();
            let fd = (loss(&p) - loss(&q)) / (2.0 * eps as f64);
            worst = worst.max((fd - grad[j] as f64).abs() / (1.0 + fd.abs()));
        }
        assert!(worst < 3e-3, "worst relative gradient error {worst}");
    }

    /// One long call equals many one-step calls with the state carried by hand, and a
    /// robot's result does not depend on which other robots share the call.
    #[test]
    fn steps_compose_and_robots_are_independent() {
        let (inp, hid, t_len, m) = (6usize, 8usize, 12usize, 5usize);
        let (g, x, fresh, h0, _) = setup(3, inp, hid, t_len, m);
        let mut ws = GruWs::new(inp, hid, t_len * m);
        g.forward(&x, &fresh, &h0, t_len, m, &mut ws);
        let long = ws.h[..t_len * m * hid].to_vec();
        let mut h = h0.clone();
        for t in 0..t_len {
            let mut w1 = GruWs::new(inp, hid, m);
            g.forward(
                &x[t * m * inp..(t + 1) * m * inp],
                &fresh[t * m..(t + 1) * m],
                &h,
                1,
                m,
                &mut w1,
            );
            h.copy_from_slice(&w1.h[..m * hid]);
            assert_eq!(&long[t * m * hid..(t + 1) * m * hid], &h[..], "step {t}");
        }
        // robot 2 alone
        let r = 2;
        let xs: Vec<f32> =
            (0..t_len).flat_map(|t| x[(t * m + r) * inp..(t * m + r + 1) * inp].to_vec()).collect();
        let fs: Vec<bool> = (0..t_len).map(|t| fresh[t * m + r]).collect();
        let mut w2 = GruWs::new(inp, hid, t_len);
        g.forward(&xs, &fs, &h0[r * hid..(r + 1) * hid], t_len, 1, &mut w2);
        for t in 0..t_len {
            let a = &w2.h[t * hid..(t + 1) * hid];
            let b = &long[(t * m + r) * hid..(t * m + r + 1) * hid];
            for (u, v) in a.iter().zip(b) {
                assert!((u - v).abs() < 1e-5, "robot alone, step {t}");
            }
        }
    }
}
