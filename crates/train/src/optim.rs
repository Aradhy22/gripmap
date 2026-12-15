//! Adam over several parameter segments, with global-norm gradient clipping.

#[derive(Clone, Debug, PartialEq)]
pub struct Adam {
    pub t: u64,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
}

impl Adam {
    pub fn new(n: usize) -> Self {
        Adam { t: 0, m: vec![0.0; n], v: vec![0.0; n], beta1: 0.9, beta2: 0.999, eps: 1e-5 }
    }

    /// One step. `params` and `grads` are lists of equally long segments; their total length
    /// is the size given to `new`. Returns the gradient norm before clipping.
    pub fn step(
        &mut self,
        params: &mut [&mut [f32]],
        grads: &[&[f32]],
        lr: f32,
        max_norm: f32,
    ) -> f32 {
        let norm = grads
            .iter()
            .map(|g| g.iter().map(|&x| x as f64 * x as f64).sum::<f64>())
            .sum::<f64>()
            .sqrt() as f32;
        let scale = if max_norm > 0.0 && norm > max_norm { max_norm / (norm + 1e-6) } else { 1.0 };
        self.t += 1;
        let bc1 = 1.0 - self.beta1.powi(self.t as i32);
        let bc2 = 1.0 - self.beta2.powi(self.t as i32);
        let step = lr / bc1;
        let mut k = 0;
        for (p, g) in params.iter_mut().zip(grads) {
            for (pv, gv) in p.iter_mut().zip(g.iter()) {
                let gv = gv * scale;
                let m = &mut self.m[k];
                let v = &mut self.v[k];
                *m = self.beta1 * *m + (1.0 - self.beta1) * gv;
                *v = self.beta2 * *v + (1.0 - self.beta2) * gv * gv;
                *pv -= step * *m / ((*v / bc2).sqrt() + self.eps);
                k += 1;
            }
        }
        norm
    }
}
