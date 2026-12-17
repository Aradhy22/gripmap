//! Same work as the burn benchmark: actor (80-128-128-2) and critic (90-128-128-1),
//! forward + backward + Adam on a minibatch of 16384 rows, and inference of 2560 rows.
use gripmap_train::mlp::{Mlp, Workspace};
use gripmap_train::rng::Rng;
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let mut rng = Rng::new(1);
    let ad = [80, 128, 128, 2];
    let cd = [90, 128, 128, 1];
    let actor = Mlp::new(&ad, 1.4, 0.01, &mut rng);
    let critic = Mlp::new(&cd, 1.4, 1.0, &mut rng);
    let n = 16384;
    let chunk: usize = std::env::var("CH").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let n = n / chunk * chunk;
    let x: Vec<f32> = (0..n * 90).map(|_| rng.normal()).collect();
    let xa: Vec<f32> = (0..n * 80).map(|_| rng.normal()).collect();
    let np = actor.n_params();
    let nc = critic.n_params();
    let nchunks = n / chunk;
    let mut ga = vec![0.0f32; nchunks * np];
    let mut gc = vec![0.0f32; nchunks * nc];
    let mut run = || {
        ga.par_chunks_mut(np).zip(gc.par_chunks_mut(nc)).enumerate().for_each_init(
            || (Workspace::new(&ad, chunk), Workspace::new(&cd, chunk)),
            |(wa, wc), (ci, (ga, gc))| {
                let r = ci * chunk;
                actor.forward(&xa[r * 80..(r + chunk) * 80], chunk, wa);
                let d: Vec<f32> = wa.act[2][..chunk * 2].to_vec();
                actor.backward(&xa[r * 80..(r + chunk) * 80], chunk, wa, &d, ga);
                critic.forward(&x[r * 90..(r + chunk) * 90], chunk, wc);
                let d: Vec<f32> = wc.act[2][..chunk].to_vec();
                critic.backward(&x[r * 90..(r + chunk) * 90], chunk, wc, &d, gc);
            },
        );
    };
    for _ in 0..3 {
        run();
    }
    let t = Instant::now();
    for _ in 0..20 {
        run();
    }
    let per = t.elapsed().as_secs_f64() / 20.0;
    println!(
        "minibatch16k fwd+bwd actor+critic: {:.1} ms; full update (20 mb): {:.0} ms",
        per * 1e3,
        per * 20e3
    );
    let xi: Vec<f32> = (0..2560 * 80).map(|_| rng.normal()).collect();
    let mut out = vec![0.0f32; 2560 * 2];
    let mut inf = || {
        out.par_chunks_mut(48 * 2).enumerate().for_each_init(
            || Workspace::new(&ad, 48),
            |w, (ci, o)| {
                let r = ci * 48;
                let m = o.len() / 2;
                actor.forward(&xi[r * 80..(r + m) * 80], m, w);
                o.copy_from_slice(&w.act[2][..m * 2]);
            },
        );
    };
    for _ in 0..5 {
        inf();
    }
    let t = Instant::now();
    for _ in 0..200 {
        inf();
    }
    println!("inference 2560x80: {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / 200.0);
}
