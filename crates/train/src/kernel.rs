//! Dense kernels for small networks: a register-blocked matrix product (AVX2 + FMA when
//! the machine has it, portable otherwise) and a vectorised tanh.
//!
//! The summation order inside every output element is fixed (increasing k), so results do
//! not depend on how rows are split between threads.

/// `C[r*ldc + c] (+)= sum_k A[r*ars + k*aks] * B[k*ldb + c]`
/// for `r < rows`, `c < cols`, `k < kdim`. With `accumulate == false` C is overwritten.
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    a: &[f32],
    ars: usize,
    aks: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    rows: usize,
    kdim: usize,
    cols: usize,
    accumulate: bool,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    assert!(a.len() > (rows - 1) * ars + (kdim.max(1) - 1) * aks || kdim == 0);
    assert!(kdim == 0 || b.len() >= (kdim - 1) * ldb + cols);
    assert!(c.len() >= (rows - 1) * ldc + cols);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: bounds asserted above, CPU features checked.
            unsafe { avx2::gemm(a, ars, aks, b, ldb, c, ldc, rows, kdim, cols, accumulate) };
            return;
        }
    }
    portable_gemm(a, ars, aks, b, ldb, c, ldc, rows, kdim, cols, accumulate);
}

#[allow(clippy::too_many_arguments)]
fn portable_gemm(
    a: &[f32],
    ars: usize,
    aks: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    rows: usize,
    kdim: usize,
    cols: usize,
    accumulate: bool,
) {
    for r in 0..rows {
        let crow = &mut c[r * ldc..r * ldc + cols];
        if !accumulate {
            crow.fill(0.0);
        }
        for k in 0..kdim {
            let av = a[r * ars + k * aks];
            let brow = &b[k * ldb..k * ldb + cols];
            for (cv, bv) in crow.iter_mut().zip(brow) {
                *cv = av.mul_add(*bv, *cv);
            }
        }
    }
}

/// Scalar loop for the last (fewer than 16) columns; same order of summation.
#[allow(clippy::too_many_arguments)]
fn tail_cols(
    a: &[f32],
    ars: usize,
    aks: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    rows: usize,
    kdim: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    for r in 0..rows {
        for col in c0..c1 {
            let mut s = if accumulate { c[r * ldc + col] } else { 0.0 };
            for k in 0..kdim {
                s = a[r * ars + k * aks].mul_add(b[k * ldb + col], s);
            }
            c[r * ldc + col] = s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::tail_cols;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn micro<const MR: usize>(
        a: *const f32,
        ars: usize,
        aks: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
        kdim: usize,
        accumulate: bool,
    ) {
        unsafe {
            let mut c0 = [_mm256_setzero_ps(); MR];
            let mut c1 = [_mm256_setzero_ps(); MR];
            if accumulate {
                for r in 0..MR {
                    c0[r] = _mm256_loadu_ps(c.add(r * ldc));
                    c1[r] = _mm256_loadu_ps(c.add(r * ldc + 8));
                }
            }
            for k in 0..kdim {
                let b0 = _mm256_loadu_ps(b.add(k * ldb));
                let b1 = _mm256_loadu_ps(b.add(k * ldb + 8));
                for r in 0..MR {
                    let av = _mm256_set1_ps(*a.add(r * ars + k * aks));
                    c0[r] = _mm256_fmadd_ps(av, b0, c0[r]);
                    c1[r] = _mm256_fmadd_ps(av, b1, c1[r]);
                }
            }
            for r in 0..MR {
                _mm256_storeu_ps(c.add(r * ldc), c0[r]);
                _mm256_storeu_ps(c.add(r * ldc + 8), c1[r]);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm(
        a: &[f32],
        ars: usize,
        aks: usize,
        b: &[f32],
        ldb: usize,
        c: &mut [f32],
        ldc: usize,
        rows: usize,
        kdim: usize,
        cols: usize,
        accumulate: bool,
    ) {
        let full = cols / 16 * 16;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let cp = c.as_mut_ptr();
        unsafe {
            let mut cb = 0;
            while cb < full {
                let mut r = 0;
                while r + 6 <= rows {
                    micro::<6>(
                        ap.add(r * ars),
                        ars,
                        aks,
                        bp.add(cb),
                        ldb,
                        cp.add(r * ldc + cb),
                        ldc,
                        kdim,
                        accumulate,
                    );
                    r += 6;
                }
                let (ar, br, cr) = (ap.add(r * ars), bp.add(cb), cp.add(r * ldc + cb));
                match rows - r {
                    1 => micro::<1>(ar, ars, aks, br, ldb, cr, ldc, kdim, accumulate),
                    2 => micro::<2>(ar, ars, aks, br, ldb, cr, ldc, kdim, accumulate),
                    3 => micro::<3>(ar, ars, aks, br, ldb, cr, ldc, kdim, accumulate),
                    4 => micro::<4>(ar, ars, aks, br, ldb, cr, ldc, kdim, accumulate),
                    5 => micro::<5>(ar, ars, aks, br, ldb, cr, ldc, kdim, accumulate),
                    _ => {}
                }
                cb += 16;
            }
        }
        if full < cols {
            tail_cols(a, ars, aks, b, ldb, c, ldc, rows, kdim, full, cols, accumulate);
        }
    }
}

// ---------------------------------------------------------------- tanh

/// Rational approximation of tanh (max error about 1e-7 for f32).
#[inline(always)]
#[allow(clippy::excessive_precision)]
fn tanh_approx(x: f32) -> f32 {
    let x = x.clamp(-7.905_311, 7.905_311);
    let x2 = x * x;
    let mut p = -2.760_768_5e-16_f32;
    p = p.mul_add(x2, 2.000_187_9e-13);
    p = p.mul_add(x2, -8.604_671_5e-11);
    p = p.mul_add(x2, 5.122_297e-8);
    p = p.mul_add(x2, 1.485_722_4e-5);
    p = p.mul_add(x2, 6.372_619e-4);
    p = p.mul_add(x2, 4.893_524_6e-3);
    p *= x;
    let mut q = 1.198_258_4e-6_f32;
    q = q.mul_add(x2, 1.185_347e-4);
    q = q.mul_add(x2, 2.268_434_6e-3);
    q = q.mul_add(x2, 4.893_525e-3);
    p / q
}

#[inline(always)]
fn tanh_loop(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = tanh_approx(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_avx2(x: &mut [f32]) {
    tanh_loop(x)
}

/// In-place tanh of every element.
pub fn tanh_slice(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPU features checked.
            unsafe { tanh_avx2(x) };
            return;
        }
    }
    tanh_loop(x)
}

/// `d[i] *= 1 - h[i]^2` (derivative of tanh given its output).
pub fn mul_tanh_grad(d: &mut [f32], h: &[f32]) {
    for (dv, hv) in d.iter_mut().zip(h) {
        *dv *= 1.0 - hv * hv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn tanh_is_accurate() {
        let mut worst = 0.0f64;
        let mut x: Vec<f32> = (-4000..4000).map(|i| i as f32 * 0.003).collect();
        let r: Vec<f32> = x.clone();
        tanh_slice(&mut x);
        for (a, b) in x.iter().zip(&r) {
            worst = worst.max((*a as f64 - (*b as f64).tanh()).abs());
        }
        assert!(worst < 3e-7, "tanh error {worst}");
    }

    #[test]
    fn gemm_matches_naive_for_odd_shapes() {
        let mut rng = Rng::new(3);
        for &(rows, k, cols) in
            &[(1, 5, 1), (7, 13, 16), (13, 80, 128), (6, 128, 2), (11, 9, 37), (128, 17, 90)]
        {
            let a: Vec<f32> = (0..rows * k).map(|_| rng.normal()).collect();
            let b: Vec<f32> = (0..k * cols).map(|_| rng.normal()).collect();
            let init: Vec<f32> = (0..rows * cols).map(|_| rng.normal()).collect();
            for acc in [false, true] {
                let mut c = init.clone();
                gemm(&a, k, 1, &b, cols, &mut c, cols, rows, k, cols, acc);
                // transposed access of A: treat a as k x rows
                let mut c2 = init.clone();
                gemm(&a, 1, rows, &b, cols, &mut c2, cols, rows, k, cols, acc);
                for r in 0..rows {
                    for col in 0..cols {
                        let mut s = if acc { init[r * cols + col] as f64 } else { 0.0 };
                        let mut s2 = s;
                        for kk in 0..k {
                            s += a[r * k + kk] as f64 * b[kk * cols + col] as f64;
                            s2 += a[kk * rows + r] as f64 * b[kk * cols + col] as f64;
                        }
                        assert!((c[r * cols + col] as f64 - s).abs() < 1e-3, "{rows}x{k}x{cols}");
                        assert!((c2[r * cols + col] as f64 - s2).abs() < 1e-3);
                    }
                }
            }
        }
    }
}
