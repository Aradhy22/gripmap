//! The drivers `gripmap-bench` can score: built-in rules, policy files, and external programs.

use crate::protocol::{ExecError, ExecSession, Hello, RowDriver, Timeouts};
use gripmap_task::model::{MappedDriver, MappedPolicy, Model, RobotSense, Scratch, SensedPolicy};
use gripmap_task::policy::{Policy, PolicyFamily};
use gripmap_task::rules::{A_PARAMS, A_PLUS_GRIP, A_PLUS_PARAMS, F0_PARAMS, MapRules, Params};
use gripmap_task::score::{Family, RuleFamily};
use gripmap_task::shared_map::{Groups, MapConfig, SharedMaps};
use gripmap_task::*;
use std::path::Path;

/// What a user names on the command line.
#[derive(Clone, Debug, PartialEq)]
pub enum Spec {
    /// `A`, `F0` (tuned rules), `A+` (rules with the shared map; built from `models/E1.policy`).
    Rules(String),
    /// A policy file with options: `known` (true grip ahead, F) and `gN` (sharing group of E).
    Policy {
        path: String,
        known: bool,
        group: Option<usize>,
    },
    Exec {
        command: String,
    },
}

impl Spec {
    /// `A`, `F0`, `A+`, or `FILE[:known][:gN]`.
    pub fn parse(s: &str) -> Spec {
        match s {
            "A" | "F0" | "A+" => Spec::Rules(s.into()),
            _ => {
                let mut parts = s.split(':');
                let path = parts.next().unwrap().to_string();
                let (mut known, mut group) = (false, None);
                for o in parts.flat_map(|p| p.split(',')) {
                    if o == "known" {
                        known = true;
                    } else if let Some(g) = o.strip_prefix('g').and_then(|g| g.parse().ok()) {
                        group = Some(g);
                    }
                }
                Spec::Policy { path, known, group }
            }
        }
    }
}

/// Family of a mapped policy (E, E-own, E*).
pub struct Mapped {
    pub name: String,
    pub policy: MappedPolicy,
    pub groups: Option<usize>,
    pub threads: usize,
}

impl Family for Mapped {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn driver(&self, _knob: f32) -> Box<dyn Driver> {
        let mut d = MappedDriver::new(self.policy.clone(), self.threads);
        if let Some(g) = self.groups {
            d.config.groups = Groups::Size(g);
        }
        Box::new(d)
    }
    fn caution(&self, knob: f32) -> Option<f32> {
        Some(1.0 - knob)
    }
    fn grip_known(&self) -> bool {
        false
    }
    fn extra(&self) -> Extra {
        Extra { window: self.policy.sensed.sensor.window(), ..Extra::default() }
    }
    fn knob_range(&self) -> (f32, f32) {
        (0.0, 1.0)
    }
    fn log_knob(&self) -> bool {
        false
    }
}

/// A+: tuned rules with the shared map. The map's hindsight sensor and parameters are those
/// inside `models/E1.policy` (the files of `runs/phase5/hind` they were made from are not in git).
pub struct APlus {
    pub hind: gripmap_task::shared_map::Hindsight,
    pub map: MapConfig,
    pub threads: usize,
}

impl APlus {
    pub fn from_e_policy(path: &Path, threads: usize) -> Result<APlus, String> {
        match Model::load(path).map_err(|e| format!("{}: {e}", path.display()))? {
            Model::Mapped(m) => Ok(APlus { hind: m.hind, map: m.map, threads }),
            _ => Err(format!("{}: not a mapped (E) policy", path.display())),
        }
    }
}

impl Family for APlus {
    fn name(&self) -> String {
        "A+".into()
    }
    fn driver(&self, knob: f32) -> Box<dyn Driver> {
        let cfg = MapConfig { groups: Groups::Size(10), ..self.map };
        Box::new(MapRules::new(
            Params { a_corner: knob, ..A_PLUS_PARAMS },
            A_PLUS_GRIP,
            SharedMaps::new(cfg, self.hind.clone(), 1),
        ))
    }
    fn grip_known(&self) -> bool {
        false
    }
    fn knob_range(&self) -> (f32, f32) {
        (0.08, 40.0)
    }
}

// --- external drivers ----------------------------------------------------------------------

/// Panic payload for a failed external driver (`Driver::act` cannot return an error).
#[derive(Debug)]
pub struct ExecFailure(pub ExecError);

pub struct ExecDriver {
    command: String,
    timeouts: Timeouts,
    session: Option<ExecSession>,
}

impl Driver for ExecDriver {
    fn act(&mut self, env: &TaskEnv, actions: &mut [f32]) {
        let mut go = |this: &mut ExecDriver| -> Result<(), ExecError> {
            if this.session.is_none() {
                let mut s = ExecSession::open(&this.command, this.timeouts)?;
                s.start(env.len())?;
                this.session = Some(s);
            }
            this.session.as_mut().unwrap().step(env.obs(), env.fresh(), actions)
        };
        if let Err(e) = go(self) {
            self.session = None; // kills the process
            std::panic::panic_any(ExecFailure(e));
        }
    }
}

impl Drop for ExecDriver {
    fn drop(&mut self) {
        if let Some(s) = self.session.take() {
            s.finish();
        }
    }
}

/// An external program as a family: the knob is boldness, `1 - c` with the caution `c` fixed in
/// the observation (`obs[53] = 2c - 1`).
pub struct ExecFamily {
    pub command: String,
    pub timeouts: Timeouts,
    pub hello: Hello,
}

impl ExecFamily {
    pub fn new(command: &str, timeouts: Timeouts) -> Result<ExecFamily, ExecError> {
        let hello = ExecSession::probe(command, timeouts)?;
        Ok(ExecFamily { command: command.into(), timeouts, hello })
    }
}

impl Family for ExecFamily {
    fn name(&self) -> String {
        self.hello.name.clone()
    }
    fn driver(&self, _knob: f32) -> Box<dyn Driver> {
        Box::new(ExecDriver {
            command: self.command.clone(),
            timeouts: self.timeouts,
            session: None,
        })
    }
    fn caution(&self, knob: f32) -> Option<f32> {
        Some(1.0 - knob)
    }
    fn grip_known(&self) -> bool {
        self.hello.grip_known
    }
    fn extra(&self) -> Extra {
        Extra { window: self.hello.window, ..Extra::default() }
    }
    fn knob_range(&self) -> (f32, f32) {
        (0.0, 1.0)
    }
    fn log_knob(&self) -> bool {
        false
    }
}

// --- hosting a policy file through the protocol (`gripmap-bench serve`) ------------------------

pub struct PolicyHost(pub Policy);

impl RowDriver for PolicyHost {
    fn act(&mut self, rows: &[f32], width: usize, _fresh: &[bool], out: &mut [f32]) {
        let w = self.0.width();
        let mut scratch = [Vec::with_capacity(w), Vec::with_capacity(w)];
        for (row, a) in rows.chunks(width).zip(out.chunks_mut(ACTIONS)) {
            self.0.act(row, a, &mut scratch);
        }
    }
}

pub struct SensedHost {
    policy: SensedPolicy,
    states: Vec<RobotSense>,
}

impl RowDriver for SensedHost {
    fn act(&mut self, rows: &[f32], width: usize, fresh: &[bool], out: &mut [f32]) {
        let proto = self.policy.new_state();
        self.states.resize_with(fresh.len(), || proto.clone());
        let mut sc = Scratch::default();
        let mut sc2 = [Vec::new(), Vec::new()];
        let mut input = vec![0.0f32; OBS + gripmap_task::model::SENSOR_FEATURES];
        for (i, (row, a)) in rows.chunks(width).zip(out.chunks_mut(ACTIONS)).enumerate() {
            let s = &mut self.states[i];
            if fresh[i] {
                self.policy.clear(s);
            }
            let f = self.policy.features(s, row, &mut sc);
            s.last = f;
            input[..OBS].copy_from_slice(&row[..OBS]);
            input[OBS..].copy_from_slice(&f);
            match &self.policy.rec {
                Some(g) => g.step(&mut s.ha, &input, a, &mut sc),
                None => self.policy.actor.act(&input, a, &mut sc2),
            }
        }
    }
}

/// A policy file that works from the observation row alone (C, D, F) as a host, with what it asks for.
pub fn host_for(path: &str, known: bool) -> Result<(Hello, Box<dyn RowDriver>), String> {
    let name =
        Path::new(path).file_stem().map_or("policy".into(), |s| s.to_string_lossy().to_string());
    match Model::load(path).map_err(|e| format!("{path}: {e}"))? {
        Model::Mlp { policy, squash: true } => {
            let window = if policy.obs > OBS && !known {
                (policy.obs - OBS) / WINDOW_FEATURES
            } else {
                0
            };
            Ok((Hello { name, window, grip_known: known }, Box::new(PolicyHost(policy))))
        }
        Model::Sensed(s) => {
            let window = s.sensor.window();
            Ok((
                Hello { name, window, grip_known: false },
                Box::new(SensedHost { policy: s, states: Vec::new() }),
            ))
        }
        Model::Mapped(_) => Err("a mapped (E) policy needs the shared map, which is not part of the observation: it cannot be served through the protocol".into()),
        _ => Err("this kind of model cannot be served".into()),
    }
}

// --- building families ----------------------------------------------------------------------

/// Where `models/` is: next to the sources of this crate, unless told otherwise.
pub fn default_models_dir() -> String {
    format!("{}/../../models", env!("CARGO_MANIFEST_DIR"))
}

pub fn family(
    spec: &Spec,
    threads: usize,
    models: &str,
    timeouts: Timeouts,
) -> Result<Box<dyn Family>, String> {
    Ok(match spec {
        Spec::Rules(r) => match r.as_str() {
            "A" => Box::new(RuleFamily { params: A_PARAMS, seeing: false }),
            "F0" => Box::new(RuleFamily { params: F0_PARAMS, seeing: true }),
            _ => Box::new(APlus::from_e_policy(&Path::new(models).join("E1.policy"), threads)?),
        },
        Spec::Policy { path, known, group } => {
            let name = Path::new(path)
                .file_stem()
                .map_or("policy".into(), |s| s.to_string_lossy().to_string());
            match Model::load(path).map_err(|e| format!("{path}: {e}"))? {
                Model::Mapped(m) => Box::new(Mapped { name, policy: m, groups: *group, threads }),
                other => Box::new(PolicyFamily {
                    name,
                    policy: other,
                    grip_known: *known,
                    extra: Extra::default(),
                    threads,
                }),
            }
        }
        Spec::Exec { command } => {
            Box::new(ExecFamily::new(command, timeouts).map_err(|e| e.to_string())?)
        }
    })
}
