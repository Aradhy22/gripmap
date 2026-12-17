use gripmap_train::envs::pointmass::*;
fn main() {
    for visible in [false, true] {
        for &c in &[0.0f32, 0.25, 0.5, 0.75, 1.0] {
            let trips = eval_trips(2000, c, 99);
            let (r, st) = reference_return(&trips, visible);
            let (mut inc, mut onset, mut k, mut steps) = (0, 0.0f64, 0, 0.0f64);
            for t in &trips {
                let mu_a = if visible { t.mu * st.mu_assumed } else { st.mu_assumed };
                let (_, i, s, o) = run_strategy(&Strategy { mu_assumed: mu_a, ..st }, t);
                inc += i as usize;
                steps += s as f64;
                if o.is_finite() {
                    onset += o as f64;
                    k += 1;
                }
            }
            println!(
                "visible={visible} c={c}: return {r:.3} incidents {:.3} mean steps {:.1} onset {:.2} best {:?}",
                inc as f64 / 2000.0,
                steps / 2000.0,
                onset / k as f64,
                st
            );
        }
    }
}
