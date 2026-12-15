//! A multilayer perceptron with tanh hidden units, forward and backward by hand.
//! Parameters live in one flat vector: for each layer the weight matrix row by row
//! (outputs x inputs) and then the biases.

use crate::kernel::{gemm, mul_tanh_grad, tanh_slice};
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct Mlp {
    /// Layer sizes including input and output, e.g. [80, 128, 128, 2].
    pub dims: Vec<usize>,
    pub params: Vec<f32>,
    /// Weights transposed (inputs x outputs) for the forward product. Rebuilt by `sync`.
    wt: Vec<f32>,
}

/// Scratch space for one chunk of rows.
pub struct Workspace {
    pub dims: Vec<usize>,
    pub rows: usize,
    /// Post-activation outputs of each layer (the last one is linear).
    pub act: Vec<Vec<f32>>,
    d_a: Vec<f32>,
    d_b: Vec<f32>,
    tmp: Vec<f32>,
}

impl Workspace {
    pub fn new(dims: &[usize], rows: usize) -> Self {
        let m = *dims.iter().max().unwrap();
        Workspace {
            dims: dims.to_vec(),
            rows,
            act: dims[1..].iter().map(|&d| vec![0.0; rows * d]).collect(),
            d_a: vec![0.0; rows * m],
            d_b: vec![0.0; rows * m],
            tmp: vec![0.0; m * m],
        }
    }
}

/// Orthogonal matrix (rows x cols, row-major) scaled by `gain`, by Gram-Schmidt on
/// Gaussian vectors in f64.
pub fn orthogonal(rows: usize, cols: usize, gain: f32, rng: &mut Rng) -> Vec<f32> {
    // Orthonormalise the shorter side: `n` vectors of length `m` (n <= m).
    let transpose = rows > cols;
    let (n, m) = if transpose { (cols, rows) } else { (rows, cols) };
    let mut v: Vec<Vec<f64>> = Vec::with_capacity(n);
    for _ in 0..n {
        loop {
            let mut x: Vec<f64> = (0..m).map(|_| rng.normal() as f64).collect();
            for _ in 0..2 {
                for u in &v {
                    let d: f64 = x.iter().zip(u).map(|(a, b)| a * b).sum();
                    for (a, b) in x.iter_mut().zip(u) {
                        *a -= d * b;
                    }
                }
            }
            let norm = x.iter().map(|a| a * a).sum::<f64>().sqrt();
            if norm > 1e-6 {
                for a in x.iter_mut() {
                    *a /= norm;
                }
                v.push(x);
                break;
            }
        }
    }
    let mut out = vec![0.0f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            let val = if transpose { v[j][i] } else { v[i][j] };
            out[i * cols + j] = val as f32 * gain;
        }
    }
    out
}

impl Mlp {
    /// Orthogonal initialisation: `hidden_gain` for hidden layers, `out_gain` for the last.
    pub fn new(dims: &[usize], hidden_gain: f32, out_gain: f32, rng: &mut Rng) -> Self {
        let mut m = Mlp { dims: dims.to_vec(), params: vec![0.0; 0], wt: vec![] };
        let nl = dims.len() - 1;
        for l in 0..nl {
            let gain = if l + 1 == nl { out_gain } else { hidden_gain };
            m.params.extend(orthogonal(dims[l + 1], dims[l], gain, rng));
            m.params.extend(std::iter::repeat_n(0.0, dims[l + 1]));
        }
        m.wt = vec![0.0; m.params.len()];
        m.sync();
        m
    }

    pub fn from_params(dims: &[usize], params: Vec<f32>) -> Self {
        let mut m = Mlp { dims: dims.to_vec(), params, wt: vec![] };
        assert_eq!(m.params.len(), m.n_params());
        m.wt = vec![0.0; m.params.len()];
        m.sync();
        m
    }

    pub fn n_params(&self) -> usize {
        (0..self.dims.len() - 1).map(|l| self.dims[l + 1] * (self.dims[l] + 1)).sum()
    }
    pub fn n_layers(&self) -> usize {
        self.dims.len() - 1
    }
    pub fn in_size(&self) -> usize {
        self.dims[0]
    }
    pub fn out_size(&self) -> usize {
        *self.dims.last().unwrap()
    }
    /// Offset of layer `l`'s weights in `params` (biases follow the weights).
    pub fn offset(&self, l: usize) -> usize {
        (0..l).map(|k| self.dims[k + 1] * (self.dims[k] + 1)).sum()
    }

    /// Rebuild the transposed weight copy after `params` changed.
    pub fn sync(&mut self) {
        for l in 0..self.n_layers() {
            let (i, o) = (self.dims[l], self.dims[l + 1]);
            let off = self.offset(l);
            for r in 0..o {
                for c in 0..i {
                    self.wt[off + c * o + r] = self.params[off + r * i + c];
                }
            }
        }
    }

    /// Forward pass for `n` rows of `x`; the result is in `ws.act.last()`.
    pub fn forward(&self, x: &[f32], n: usize, ws: &mut Workspace) {
        let nl = self.n_layers();
        for l in 0..nl {
            let (i, o) = (self.dims[l], self.dims[l + 1]);
            let off = self.offset(l);
            let bias = &self.params[off + o * i..off + o * i + o];
            let (before, after) = ws.act.split_at_mut(l);
            let out = &mut after[0][..n * o];
            for r in 0..n {
                out[r * o..(r + 1) * o].copy_from_slice(bias);
            }
            let input: &[f32] = if l == 0 { x } else { &before[l - 1][..n * i] };
            gemm(input, i, 1, &self.wt[off..off + i * o], o, out, o, n, i, o, true);
            if l + 1 < nl {
                tanh_slice(out);
            }
        }
    }

    /// Backward pass after `forward` with the same `x`. `dout` (n x out) is the gradient of
    /// the loss with respect to the output. Overwrites `grad` (same layout as `params`).
    pub fn backward(
        &self,
        x: &[f32],
        n: usize,
        ws: &mut Workspace,
        dout: &[f32],
        grad: &mut [f32],
    ) {
        self.backward_impl(x, n, ws, dout, grad, None);
    }

    /// Like `backward`, and also writes the gradient with respect to the input `x` (n x in).
    pub fn backward_to_input(
        &self,
        x: &[f32],
        n: usize,
        ws: &mut Workspace,
        dout: &[f32],
        grad: &mut [f32],
        dx: &mut [f32],
    ) {
        self.backward_impl(x, n, ws, dout, grad, Some(dx));
    }

    fn backward_impl(
        &self,
        x: &[f32],
        n: usize,
        ws: &mut Workspace,
        dout: &[f32],
        grad: &mut [f32],
        dx: Option<&mut [f32]>,
    ) {
        let nl = self.n_layers();
        let Workspace { act, d_a, d_b, tmp, .. } = ws;
        d_a[..dout.len()].copy_from_slice(dout);
        let (mut cur, mut nxt) = (d_a, d_b);
        for l in (0..nl).rev() {
            let (i, o) = (self.dims[l], self.dims[l + 1]);
            let off = self.offset(l);
            let input: &[f32] = if l == 0 { x } else { &act[l - 1][..n * i] };
            // weight gradient, computed transposed (i x o) then written as (o x i)
            gemm(input, 1, i, &cur[..n * o], o, &mut tmp[..i * o], o, i, n, o, false);
            for r in 0..o {
                for c in 0..i {
                    grad[off + r * i + c] = tmp[c * o + r];
                }
            }
            let gb = &mut grad[off + o * i..off + o * i + o];
            gb.fill(0.0);
            for r in 0..n {
                for (g, d) in gb.iter_mut().zip(&cur[r * o..(r + 1) * o]) {
                    *g += d;
                }
            }
            if l > 0 {
                let w = &self.params[off..off + o * i];
                gemm(&cur[..n * o], o, 1, w, i, &mut nxt[..n * i], i, n, o, i, false);
                mul_tanh_grad(&mut nxt[..n * i], &act[l - 1][..n * i]);
                std::mem::swap(&mut cur, &mut nxt);
            } else if let Some(dx) = dx {
                let w = &self.params[off..off + o * i];
                gemm(&cur[..n * o], o, 1, w, i, &mut dx[..n * i], i, n, o, i, false);
                return;
            }
        }
    }
}

thread_local! {
    static WS_POOL: std::cell::RefCell<Vec<Workspace>> = const { std::cell::RefCell::new(Vec::new()) };
    static BUF_POOL: std::cell::RefCell<Vec<Vec<f32>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` with a per-thread, reused workspace for `rows` rows (no allocation after the
/// first use). Calls may be nested.
pub fn with_workspace<R>(dims: &[usize], rows: usize, f: impl FnOnce(&mut Workspace) -> R) -> R {
    let mut ws = WS_POOL.with(|p| {
        let mut p = p.borrow_mut();
        match p.iter().position(|w| w.dims == dims && w.rows >= rows) {
            Some(i) => p.swap_remove(i),
            None => Workspace::new(dims, rows),
        }
    });
    let r = f(&mut ws);
    WS_POOL.with(|p| p.borrow_mut().push(ws));
    r
}

/// Run `f` with a per-thread, reused scratch vector of at least `len` floats (contents arbitrary).
pub fn with_buf<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    let mut b = BUF_POOL.with(|p| {
        let mut p = p.borrow_mut();
        match p.iter().position(|v| v.len() >= len) {
            Some(i) => p.swap_remove(i),
            None => vec![0.0; len],
        }
    });
    let r = f(&mut b[..len]);
    BUF_POOL.with(|p| p.borrow_mut().push(b));
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orthogonal_rows_and_columns() {
        let mut rng = Rng::new(1);
        for &(r, c) in &[(128usize, 80usize), (80, 128), (128, 128)] {
            let w = orthogonal(r, c, 1.0, &mut rng);
            // the shorter side is orthonormal
            let (n, m, rowwise) = if r <= c { (r, c, true) } else { (c, r, false) };
            for a in 0..n {
                for b in 0..n {
                    let mut d = 0.0f64;
                    for k in 0..m {
                        let (x, y) = if rowwise {
                            (w[a * c + k], w[b * c + k])
                        } else {
                            (w[k * c + a], w[k * c + b])
                        };
                        d += x as f64 * y as f64;
                    }
                    let want = if a == b { 1.0 } else { 0.0 };
                    assert!((d - want).abs() < 1e-5);
                }
            }
        }
    }

    /// Gradients against central finite differences in f64-accumulated loss.
    #[test]
    fn gradient_matches_finite_differences() {
        let mut rng = Rng::new(5);
        let dims = [7usize, 16, 16, 3];
        let mut net = Mlp::new(&dims, 1.4, 1.0, &mut rng);
        for b in net.params.iter_mut() {
            *b += 0.05 * rng.normal();
        }
        net.sync();
        let n = 11;
        let x: Vec<f32> = (0..n * 7).map(|_| rng.normal()).collect();
        let tgt: Vec<f32> = (0..n * 3).map(|_| rng.normal()).collect();
        let loss = |net: &Mlp| -> f64 {
            let mut ws = Workspace::new(&dims, n);
            net.forward(&x, n, &mut ws);
            let o = ws.act.last().unwrap();
            o.iter().zip(&tgt).map(|(a, t)| 0.5 * ((a - t) as f64).powi(2)).sum()
        };
        let mut ws = Workspace::new(&dims, n);
        net.forward(&x, n, &mut ws);
        let dout: Vec<f32> = ws.act.last().unwrap().iter().zip(&tgt).map(|(a, t)| a - t).collect();
        let mut grad = vec![0.0; net.n_params()];
        net.backward(&x, n, &mut ws, &dout, &mut grad);
        let mut worst = 0.0f64;
        let eps = 1e-2f32;
        for j in (0..net.n_params()).step_by(7) {
            let mut p = net.clone();
            p.params[j] += eps;
            p.sync();
            let mut m = net.clone();
            m.params[j] -= eps;
            m.sync();
            let fd = (loss(&p) - loss(&m)) / (2.0 * eps as f64);
            let err = (fd - grad[j] as f64).abs() / (1.0 + fd.abs());
            worst = worst.max(err);
        }
        assert!(worst < 2e-3, "worst relative gradient error {worst}");
    }
}
