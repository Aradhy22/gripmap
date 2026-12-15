//! Run a fixed policy in an environment and report what it did.

use crate::env::VecEnv;
use crate::policy::Policy;

#[derive(Clone, Debug, Default)]
pub struct EvalResult {
    pub episodes: usize,
    pub mean_return: f64,
    /// Share of ended trips that ended in an incident (NaN if the environment does not say).
    pub incident_share: f64,
    /// Mean speed over all robot steps (NaN if unknown).
    pub mean_speed: f64,
}

/// Step `env` for `steps` steps with the deterministic policy; undiscounted return per trip.
pub fn evaluate<E: VecEnv>(env: &mut E, policy: &Policy, steps: usize) -> EvalResult {
    let n = env.len();
    let ad = env.action_size();
    let mut act = vec![0.0f32; n * ad];
    let mut acc = vec![0.0f64; n];
    let (mut sum, mut eps, mut inc, mut spd, mut spn) = (0.0f64, 0usize, 0usize, 0.0f64, 0usize);
    let mut have_inc = false;
    for _ in 0..steps {
        policy.act(env.obs(), n, &mut act);
        env.step(&act);
        if let Some(s) = env.speeds() {
            spd += s.iter().map(|&v| v as f64).sum::<f64>();
            spn += n;
        }
        for i in 0..n {
            acc[i] += env.rewards()[i] as f64;
            if env.done()[i] {
                sum += acc[i];
                acc[i] = 0.0;
                eps += 1;
                if let Some(x) = env.incidents() {
                    have_inc = true;
                    inc += x[i] as usize;
                }
            }
        }
    }
    EvalResult {
        episodes: eps,
        mean_return: if eps > 0 { sum / eps as f64 } else { f64::NAN },
        incident_share: if have_inc && eps > 0 { inc as f64 / eps as f64 } else { f64::NAN },
        mean_speed: if spn > 0 { spd / spn as f64 } else { f64::NAN },
    }
}
