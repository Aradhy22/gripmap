//! The training loop with logging, checkpoints and export, for any environment.

use crate::config::Config;
use crate::env::VecEnv;
use crate::ppo::{LogRow, Trainer};
use std::io::Write;

/// Train until `cfg.steps` samples have been used. Returns the trainer.
pub fn run<E: VecEnv>(cfg: &Config, env: &mut E) -> Result<Trainer, String> {
    run_with(cfg, env, |_| {})
}

/// Like `run`, with a callback for every logged row.
pub fn run_with<E: VecEnv>(
    cfg: &Config,
    env: &mut E,
    mut on_row: impl FnMut(&LogRow),
) -> Result<Trainer, String> {
    let mut tr = Trainer::new(cfg.clone(), env);
    let mut csv = None;
    if !cfg.resume.is_empty() {
        tr.load_checkpoint(env, &cfg.resume)?;
        eprintln!("resumed from {} at iteration {} ({} steps)", cfg.resume, tr.iteration, tr.steps);
    }
    if !cfg.log.is_empty() {
        let fresh = !std::path::Path::new(&cfg.log).exists() || cfg.resume.is_empty();
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(!fresh)
            .truncate(fresh)
            .open(&cfg.log)
            .map_err(|e| format!("{}: {e}", cfg.log))?;
        if fresh {
            writeln!(f, "{}", LogRow::HEADER).map_err(|e| e.to_string())?;
        }
        csv = Some(f);
    }
    while tr.steps < cfg.steps {
        let row = tr.iterate(env);
        if let Some(f) = csv.as_mut() {
            writeln!(f, "{}", row.csv()).map_err(|e| e.to_string())?;
        }
        if cfg.print_every > 0 && row.iteration.is_multiple_of(cfg.print_every) {
            eprintln!(
                "it {:5} steps {:10} t {:7.1}s ret {:9.3} inc {:5.3} spd {:5.3} ent {:6.3} kl {:.4} vl {:.4} ev {:6.3} lr {:.1e} [{:.2}s roll, {:.2}s upd]",
                row.iteration,
                row.steps,
                row.time,
                row.mean_return,
                row.incident_share,
                row.speed,
                row.entropy,
                row.kl,
                row.value_loss,
                row.explained_variance,
                row.lr,
                row.t_rollout,
                row.t_update
            );
        }
        on_row(&row);
        if !cfg.checkpoint.is_empty() && row.iteration.is_multiple_of(cfg.checkpoint_every) {
            tr.save_checkpoint(env, &cfg.checkpoint).map_err(|e| e.to_string())?;
        }
    }
    if !cfg.checkpoint.is_empty() {
        tr.save_checkpoint(env, &cfg.checkpoint).map_err(|e| e.to_string())?;
    }
    if !cfg.export.is_empty() {
        match (tr.rec_policy(), env.export_policy(&tr.policy())) {
            (Some(g), _) => {
                let bytes = env.export_rec_policy(&g).unwrap_or_else(|| g.to_bytes());
                std::fs::write(&cfg.export, bytes).map_err(|e| e.to_string())?
            }
            (None, Some(bytes)) => std::fs::write(&cfg.export, bytes).map_err(|e| e.to_string())?,
            (None, None) => tr.policy().save(&cfg.export).map_err(|e| e.to_string())?,
        }
    }
    Ok(tr)
}
