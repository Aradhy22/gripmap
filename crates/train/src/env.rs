//! The interface between the learner and a vectorised environment.

/// Many robots stepped together. The environment restarts a robot at once when its
/// trip ends; `obs()` after `step` is then the first observation of the new trip, and
/// `final_obs(i)` the last observation of the ended one.
///
/// Conventions
/// * `done[i]`: the trip of robot `i` ended in this step (any reason).
/// * `truncated[i]`: it ended by time only (the state is not terminal, so the learner
///   bootstraps from the value of `final_obs`). `truncated[i]` implies `done[i]`.
/// * Terminated = `done && !truncated`: incident or goal; the value after it is zero.
/// * `final_obs(i)` / `final_privileged(i)` are only read when `done[i]`.
pub trait VecEnv {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn obs_size(&self) -> usize;
    fn privileged_size(&self) -> usize;
    fn action_size(&self) -> usize;
    /// `len * obs_size` values, robot-major.
    fn obs(&self) -> &[f32];
    /// `len * privileged_size` values (seen by the critic only).
    fn privileged(&self) -> &[f32];
    /// `actions` is `len * action_size` values in [-1, 1].
    fn step(&mut self, actions: &[f32]);
    fn rewards(&self) -> &[f32];
    fn done(&self) -> &[bool];
    fn truncated(&self) -> &[bool];
    fn final_obs(&self, i: usize) -> &[f32];
    fn final_privileged(&self, i: usize) -> &[f32];

    /// Optional: `true` where the current observation is the first of a new robot, so that
    /// recurrent memory must be cleared before it is used. Without it memory is never cleared.
    fn fresh(&self) -> Option<&[bool]> {
        None
    }
    /// Optional: the file to export for this policy, if it is more than the plain policy
    /// (the sensor in front of it, for example).
    fn export_policy(&self, _actor: &crate::policy::Policy) -> Option<Vec<u8>> {
        None
    }
    /// As `export_policy`, for a recurrent actor.
    fn export_rec_policy(&self, _actor: &gripmap_task::model::GruPolicy) -> Option<Vec<u8>> {
        None
    }
    /// Optional, for the log: `true` where the trip that ended in the last step ended
    /// in an incident.
    fn incidents(&self) -> Option<&[bool]> {
        None
    }
    /// Optional, for the log: current forward speed of each robot in m/s.
    fn speeds(&self) -> Option<&[f32]> {
        None
    }
    /// Optional: serialise the complete state (for exact resume of test environments).
    fn snapshot(&self) -> Option<Vec<u8>> {
        None
    }
    /// Optional: restore a state written by `snapshot`.
    fn restore(&mut self, _bytes: &[u8]) -> Result<(), String> {
        Err("this environment cannot restore snapshots".into())
    }
}
