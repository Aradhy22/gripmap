//! Running mean and variance (parallel batches merged in a fixed order, so the result does
//! not depend on the number of threads).

use rayon::prelude::*;

const BLOCK: usize = 512;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunningStat {
    pub n: f64,
    pub mean: Vec<f64>,
    pub m2: Vec<f64>,
}

impl RunningStat {
    pub fn new(dim: usize) -> Self {
        RunningStat { n: 0.0, mean: vec![0.0; dim], m2: vec![0.0; dim] }
    }
    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    /// Merge another set of moments (Chan et al.).
    pub fn merge(&mut self, n_b: f64, mean_b: &[f64], m2_b: &[f64]) {
        if n_b == 0.0 {
            return;
        }
        let n = self.n + n_b;
        for j in 0..self.mean.len() {
            let d = mean_b[j] - self.mean[j];
            self.mean[j] += d * n_b / n;
            self.m2[j] += m2_b[j] + d * d * self.n * n_b / n;
        }
        self.n = n;
    }

    /// Add `rows` rows of `dim` values.
    pub fn update(&mut self, x: &[f32], rows: usize) {
        let dim = self.dim();
        assert_eq!(x.len(), rows * dim);
        let blocks: Vec<(f64, Vec<f64>, Vec<f64>)> = x
            .par_chunks(BLOCK * dim)
            .map(|blk| {
                let n = blk.len() / dim;
                let mut mean = vec![0.0f64; dim];
                for row in blk.chunks_exact(dim) {
                    for (m, v) in mean.iter_mut().zip(row) {
                        *m += *v as f64;
                    }
                }
                for m in mean.iter_mut() {
                    *m /= n as f64;
                }
                let mut m2 = vec![0.0f64; dim];
                for row in blk.chunks_exact(dim) {
                    for j in 0..dim {
                        let d = row[j] as f64 - mean[j];
                        m2[j] += d * d;
                    }
                }
                (n as f64, mean, m2)
            })
            .collect();
        for (n, mean, m2) in blocks {
            self.merge(n, &mean, &m2);
        }
    }

    /// Add one value (single dimension) sequentially.
    pub fn push(&mut self, v: f64) {
        self.n += 1.0;
        let d = v - self.mean[0];
        self.mean[0] += d / self.n;
        self.m2[0] += d * (v - self.mean[0]);
    }

    /// Standard deviation with a floor so that constant features do not explode.
    pub fn std(&self, j: usize) -> f32 {
        let var = if self.n > 0.0 { self.m2[j] / self.n } else { 1.0 };
        (var + 1e-4).sqrt() as f32
    }
    pub fn mean_f32(&self) -> Vec<f32> {
        if self.n > 0.0 {
            self.mean.iter().map(|&m| m as f32).collect()
        } else {
            vec![0.0; self.dim()]
        }
    }
    pub fn std_f32(&self) -> Vec<f32> {
        (0..self.dim()).map(|j| self.std(j)).collect()
    }
}

/// A frozen normaliser: `(x - mean) / std`, clipped.
#[derive(Clone, Debug)]
pub struct Norm {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub clip: f32,
}

impl Norm {
    pub fn identity(dim: usize, clip: f32) -> Self {
        Norm { mean: vec![0.0; dim], std: vec![1.0; dim], clip }
    }
    #[inline]
    pub fn apply(&self, x: &[f32], out: &mut [f32]) {
        for j in 0..x.len() {
            out[j] = ((x[j] - self.mean[j]) / self.std[j]).clamp(-self.clip, self.clip);
        }
    }
}
