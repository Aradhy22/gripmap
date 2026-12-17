//! The task environment seen through a frozen grip sensor (driver D-sensor): the observation
//! is the base observation plus the features the sensor makes from the robot's own readings
//! (`SensedPolicy::features`). The sensor keeps a memory per robot that is cleared when the
//! robot is replaced, exactly as `gripmap_task::model::SensedDriver` does when scoring.

use crate::env::VecEnv;
use crate::task_env::TaskVec;
use gripmap_task::OBS;
use gripmap_task::model::{RobotSense, SENSOR_FEATURES, Scratch, SensedPolicy};
use rayon::prelude::*;

const W: usize = OBS + SENSOR_FEATURES;

pub struct SensedVec {
    pub inner: TaskVec,
    pub sensed: SensedPolicy,
    states: Vec<RobotSense>,
    obs: Vec<f32>,
    /// Features of the previous step (used for the final observation of a trip, one step old).
    prev: Vec<[f32; SENSOR_FEATURES]>,
    fin: Vec<f32>,
}

impl SensedVec {
    /// `inner` must have the window the sensor needs (`TaskVec::for_driver_with`).
    pub fn new(inner: TaskVec, sensed: SensedPolicy) -> Self {
        let n = inner.len();
        let proto = sensed.new_state();
        let mut s = SensedVec {
            inner,
            sensed,
            states: vec![proto; n],
            obs: vec![0.0; n * W],
            prev: vec![[0.0; SENSOR_FEATURES]; n],
            fin: vec![0.0; n * W],
        };
        s.refresh();
        s
    }

    fn refresh(&mut self) {
        let width = self.inner.obs_size();
        let (inner, sensed) = (&self.inner, &self.sensed);
        let fresh = inner.env.fresh();
        let rows = inner.env.obs();
        let feats: Vec<[f32; SENSOR_FEATURES]> = self
            .states
            .par_chunks_mut(32)
            .enumerate()
            .flat_map_iter(|(c, st)| {
                let mut sc = Scratch::default();
                st.iter_mut()
                    .enumerate()
                    .map(|(k, s)| {
                        let i = c * 32 + k;
                        if fresh[i] {
                            sensed.clear(s);
                        }
                        sensed.features(s, &rows[i * width..(i + 1) * width], &mut sc)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        for (i, f) in feats.iter().enumerate() {
            self.obs[i * W..i * W + OBS].copy_from_slice(&rows[i * width..i * width + OBS]);
            self.obs[i * W + OBS..(i + 1) * W].copy_from_slice(f);
        }
        // the final observations of ended trips: new base values, old features
        for i in 0..self.inner.len() {
            if self.inner.env.done()[i] {
                let fo = self.inner.env.final_obs(i);
                self.fin[i * W..i * W + OBS].copy_from_slice(&fo[..OBS]);
                self.fin[i * W + OBS..(i + 1) * W].copy_from_slice(&self.prev[i]);
            }
        }
        self.prev.copy_from_slice(&feats);
    }
}

impl VecEnv for SensedVec {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn obs_size(&self) -> usize {
        W
    }
    fn privileged_size(&self) -> usize {
        self.inner.privileged_size()
    }
    fn action_size(&self) -> usize {
        self.inner.action_size()
    }
    fn obs(&self) -> &[f32] {
        &self.obs
    }
    fn privileged(&self) -> &[f32] {
        self.inner.privileged()
    }
    fn step(&mut self, actions: &[f32]) {
        self.inner.step(actions);
        self.refresh();
    }
    fn rewards(&self) -> &[f32] {
        self.inner.rewards()
    }
    fn done(&self) -> &[bool] {
        self.inner.done()
    }
    fn truncated(&self) -> &[bool] {
        self.inner.truncated()
    }
    fn final_obs(&self, i: usize) -> &[f32] {
        &self.fin[i * W..(i + 1) * W]
    }
    fn final_privileged(&self, i: usize) -> &[f32] {
        self.inner.final_privileged(i)
    }
    fn incidents(&self) -> Option<&[bool]> {
        self.inner.incidents()
    }
    fn speeds(&self) -> Option<&[f32]> {
        self.inner.speeds()
    }
    fn fresh(&self) -> Option<&[bool]> {
        self.inner.fresh()
    }
    fn export_rec_policy(&self, actor: &gripmap_task::model::GruPolicy) -> Option<Vec<u8>> {
        let mut s = self.sensed.clone();
        s.rec = Some(actor.clone());
        Some(s.to_bytes())
    }
    /// The exported policy is the sensor and the actor together.
    fn export_policy(&self, actor: &crate::policy::Policy) -> Option<Vec<u8>> {
        let mut s = self.sensed.clone();
        s.actor = gripmap_task::policy::Policy::from_bytes(&actor.to_bytes()).ok()?;
        Some(s.to_bytes())
    }
}
