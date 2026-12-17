//! The mopped-floor task of docs/TASK.md: environment ([`env`]), the floor generator
//! ([`mop`]), the score ([`score`]), the rule drivers A and F0 ([`rules`]) and plain
//! inference of trained policies ([`policy`]).
//!
//! * One trip: a planned route of at least 9 m with sharp corners through a random hall, a
//!   standing start, a stop at the goal. A trip ends with an [`Incident`] (not at rest within
//!   0.70 m in a protective stop; more than 0.30 m from the route; stopped more than 0.20 m
//!   beyond the goal or more than 0.30 m from it; touched a solid; not finished within 4
//!   times the time at 1 m/s) or when the robot is at rest within 0.30 m of the goal. Then
//!   the robot gets a new route from where it stands (after an incident: from a new random
//!   place, at rest).
//! * Protective stops: the safety system cuts in once at a random point of every slippery
//!   stretch of the route (soft-rubber grip below 0.3, at least 1.5 m from the start and the
//!   goal, stretches under 0.3 m ignored) and, with probability one half, once at a random
//!   point of the route. It commands standstill, ignoring the driver, until the robot has been
//!   at rest for a second. The distance is measured from the control step at which it was
//!   triggered. Drivers see only a flag that a stop is active.
//! * Control at 10 Hz. A shared law below the driver: pure pursuit with a look-ahead of
//!   0.25 m + 0.12 s of speed, a slew limit on the speed (+1.2 / -4 m/s2), no forward speed
//!   beyond a heading error of 0.7 rad, and a PID on the gyro yaw rate. A driver chooses a
//!   target speed (0 to 1.5 m/s) and adds up to +-0.6 rad/s to the pursuit turn rate.
//! * Floor: the mixed surfaces of phase 2, dry, without puddles or spills
//!   (`WorldConfig::puddles: false`), plus mopped stretches of 1.6 to 3.6 m ([`mop`]), half
//!   of them at turns of likely routes, mostly on tile and polished concrete, on average 3
//!   wet at any time; they dry with the world's drying time (60 to 600 s) and stay slippery
//!   for many trips. 20% of goals lie on a wet stretch.
//! * Everything a robot meets depends on its own random stream and on the seed and time of
//!   its world, so a run is identical for any number of threads and does not depend on the
//!   other robots.
//!
//! The interface for training is in [`env`]: [`TaskConfig`], [`TaskEnv`], [`OBS`],
//! [`PRIVILEGED`], [`ACTIONS`] and the [`Driver`] trait.

pub mod announce;
pub mod env;
pub mod model;
pub mod mop;
pub mod policy;
pub mod route;
pub mod rules;
pub mod score;
pub mod shared_map;

pub use env::*;
pub use route::{DS, Route};
