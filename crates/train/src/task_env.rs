//! Adapter from the mopped-floor task (`fleet_task::TaskEnv`) to `VecEnv`.

use crate::env::VecEnv;
use fleet_task::{ACTIONS, Incident, OBS, PRIVILEGED, TaskConfig, TaskEnv, o};

pub struct TaskVec {
    pub env: TaskEnv,
    incidents: Vec<bool>,
    speeds: Vec<f32>,
}

impl TaskVec {
    pub fn new(env: TaskEnv) -> Self {
        let n = env.len();
        let mut s = TaskVec { env, incidents: vec![false; n], speeds: vec![0.0; n] };
        s.refresh();
        s
    }

    /// Training environment of a driver: `b` dry floor, `c` varied floors, `f` varied floors
    /// with the true grip ahead in the observation. `robots` robots, ten per world.
    pub fn for_driver(
        driver: &str,
        robots: usize,
        seed: u64,
        threads: usize,
    ) -> Result<Self, String> {
        let (varied, grip_known) = match driver.to_ascii_lowercase().as_str() {
            "b" => (false, false),
            "c" => (true, false),
            "f" => (true, true),
            other => return Err(format!("driver '{other}' is not trained here (use b, c or f)")),
        };
        let per = 10;
        let cfg = TaskConfig {
            worlds: robots.div_ceil(per),
            robots_per_world: per,
            base_seed: seed,
            varied,
            grip_known,
            threads,
            ..TaskConfig::default()
        };
        Ok(Self::new(TaskEnv::new(cfg)))
    }

    fn refresh(&mut self) {
        self.incidents.fill(false);
        for t in self.env.trips() {
            self.incidents[t.robot] = t.incident != Incident::None;
        }
        let obs = self.env.obs();
        for (i, s) in self.speeds.iter_mut().enumerate() {
            *s = obs[i * OBS + o::MOTION] * 1.5;
        }
    }
}

impl VecEnv for TaskVec {
    fn len(&self) -> usize {
        self.env.len()
    }
    fn obs_size(&self) -> usize {
        OBS
    }
    fn privileged_size(&self) -> usize {
        PRIVILEGED
    }
    fn action_size(&self) -> usize {
        ACTIONS
    }
    fn obs(&self) -> &[f32] {
        self.env.obs()
    }
    fn privileged(&self) -> &[f32] {
        self.env.privileged()
    }
    fn step(&mut self, actions: &[f32]) {
        self.env.step(actions);
        self.refresh();
    }
    fn rewards(&self) -> &[f32] {
        self.env.rewards()
    }
    fn done(&self) -> &[bool] {
        self.env.done()
    }
    fn truncated(&self) -> &[bool] {
        self.env.truncated()
    }
    fn final_obs(&self, i: usize) -> &[f32] {
        self.env.final_obs(i)
    }
    fn final_privileged(&self, i: usize) -> &[f32] {
        self.env.final_privileged(i)
    }
    fn incidents(&self) -> Option<&[bool]> {
        Some(&self.incidents)
    }
    fn speeds(&self) -> Option<&[f32]> {
        Some(&self.speeds)
    }
}
