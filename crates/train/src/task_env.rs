//! Adapter from the mopped-floor task (`gripmap_task::TaskEnv`) to `VecEnv`.

use crate::env::VecEnv;
use gripmap_task::{ACTIONS, Extra, Incident, PRIVILEGED, TaskConfig, TaskEnv, o};

/// 2 s of readings at 10 Hz.
pub const WINDOW_STEPS: usize = 20;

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
        Self::for_driver_with(driver, robots, seed, threads, Extra::default())
    }

    /// As `for_driver`, with more observation options on top (the window a sensor needs).
    pub fn for_driver_with(
        driver: &str,
        robots: usize,
        seed: u64,
        threads: usize,
        base: Extra,
    ) -> Result<Self, String> {
        let mut extra = base;
        let (varied, grip_known) = match driver.to_ascii_lowercase().as_str() {
            "b" => (false, false),
            "c" => (true, false),
            "f" => (true, true),
            // Phase 4, step 1: given the true grip here (H), the robot's own properties (R),
            // or both (HR).
            "h" => {
                extra.here = true;
                (true, false)
            }
            "r" => {
                extra.robot = true;
                (true, false)
            }
            "hr" => {
                extra.here = true;
                extra.robot = true;
                (true, false)
            }
            // Phase 4, step 3: the last 2 s of sensor readings as extra inputs.
            "dwin" => {
                extra.window = WINDOW_STEPS;
                (true, false)
            }
            // The varied floors of C; the sensor is put in front by `SensedVec`.
            "dsens" => (true, false),
            other => {
                return Err(format!(
                    "driver '{other}' is not trained here (b, c, f, h, r, hr, dwin)"
                ));
            }
        };
        let per = 10;
        let cfg = TaskConfig {
            worlds: robots.div_ceil(per),
            robots_per_world: per,
            base_seed: seed,
            varied,
            grip_known,
            extra,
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
        let (obs, w) = (self.env.obs(), self.env.obs_size());
        for (i, s) in self.speeds.iter_mut().enumerate() {
            *s = obs[i * w + o::MOTION] * 1.5;
        }
    }
}

impl VecEnv for TaskVec {
    fn len(&self) -> usize {
        self.env.len()
    }
    fn obs_size(&self) -> usize {
        self.env.obs_size()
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
    fn fresh(&self) -> Option<&[bool]> {
        Some(self.env.fresh())
    }
}
