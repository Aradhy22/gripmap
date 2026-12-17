//! The task environment of drivers E and E*: the base observation, the features of the frozen
//! grip sensor ([`SensedVec`]) and the values of the shared map ([`SharedMaps`]) for the
//! 12 points of the route ahead. The maps are updated once after every step, the same way
//! `fleet_task::model::MappedDriver` does when scoring.

use crate::env::VecEnv;
use crate::sensed_env::SensedVec;
use fleet_task::OBS;
use fleet_task::model::{MappedPolicy, SENSOR_FEATURES};
use fleet_task::shared_map::{Hindsight, MAP_FEATURES, MapConfig, SharedMaps};
use rayon::prelude::*;

pub const W: usize = OBS + SENSOR_FEATURES + MAP_FEATURES;
const B: usize = OBS + SENSOR_FEATURES;

pub struct MappedVec {
    pub inner: SensedVec,
    pub maps: SharedMaps,
    obs: Vec<f32>,
    fin: Vec<f32>,
    prev: Vec<[f32; MAP_FEATURES]>,
}

impl MappedVec {
    pub fn new(inner: SensedVec, cfg: MapConfig, hind: Hindsight, threads: usize) -> Self {
        let n = inner.len();
        let mut s = MappedVec {
            inner,
            maps: SharedMaps::new(cfg, hind, threads),
            obs: vec![0.0; n * W],
            fin: vec![0.0; n * W],
            prev: vec![[0.0; MAP_FEATURES]; n],
        };
        s.refresh();
        s
    }

    fn refresh(&mut self) {
        self.maps.update(&self.inner.inner.env);
        let (maps, env) = (&self.maps, &self.inner.inner.env);
        let feats: Vec<[f32; MAP_FEATURES]> = (0..self.inner.len())
            .into_par_iter()
            .map(|i| {
                let mut f = [0.0f32; MAP_FEATURES];
                maps.features(env, i, &mut f);
                f
            })
            .collect();
        let inner_obs = self.inner.obs();
        for (i, f) in feats.iter().enumerate() {
            self.obs[i * W..i * W + B].copy_from_slice(&inner_obs[i * B..(i + 1) * B]);
            self.obs[i * W + B..(i + 1) * W].copy_from_slice(f);
        }
        for i in 0..self.inner.len() {
            if self.inner.done()[i] {
                // new base values and sensor features of the ended trip, the map as it was
                self.fin[i * W..i * W + B].copy_from_slice(self.inner.final_obs(i));
                self.fin[i * W + B..(i + 1) * W].copy_from_slice(&self.prev[i]);
            }
        }
        self.prev.copy_from_slice(&feats);
    }
}

impl VecEnv for MappedVec {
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
    fn export_policy(&self, actor: &crate::policy::Policy) -> Option<Vec<u8>> {
        let mut sensed = self.inner.sensed.clone();
        sensed.actor = fleet_task::policy::Policy::from_bytes(&actor.to_bytes()).ok()?;
        let mut map = self.maps.cfg;
        // The file holds the training values; scoring sets groups and dirt itself.
        map.groups = fleet_task::shared_map::MapConfig::default().groups;
        Some(MappedPolicy { sensed, hind: self.maps.hind.clone(), map }.to_bytes())
    }
}
