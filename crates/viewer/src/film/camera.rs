//! Named camera rigs for the film: slow, eased, never through a rack or a wall, always level.
//!
//! A rig turns the video time `tv` (0 to the length of the clip) and the simulated time into a
//! pose. Rigs that follow the robot use the smoothed track of the whole run, so there is no
//! lag and no shake. `validate` walks a clip's whole camera path before anything is drawn.

use bevy::math::Vec3;

use super::track::Track;
use crate::layout::{HALL, Layout};

/// A camera pose in Bevy's axes.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub pos: Vec3,
    pub look: Vec3,
    pub up: Vec3,
    pub fov: f32,
}

/// Sim to Bevy coordinates.
pub fn bv(x: f32, y: f32, h: f32) -> Vec3 {
    Vec3::new(x, h, -y)
}

pub fn smooth(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * u * (u * (6.0 * u - 15.0) + 10.0)
}

fn lerp(a: f32, b: f32, u: f32) -> f32 {
    a + (b - a) * u
}

/// What an orbit or a following camera looks at.
#[derive(Clone, Copy, Debug)]
pub enum Anchor {
    /// A point of the hall: sim x, y and height.
    Point(f32, f32, f32),
}

#[derive(Clone, Copy, Debug)]
pub enum Rig {
    /// Circles the anchor, azimuth in degrees (0 = from +x, 90 = from +y), radius and height
    /// blended from the first to the last value, eased over the whole clip.
    Orbit { anchor: Anchor, az: (f32, f32), radius: (f32, f32), height: (f32, f32), fov: f32 },
    /// Behind the robot along its (smoothed) direction of travel.
    Chase { back: f32, height: f32, side: f32, ahead: f32, fov: f32 },
    /// Moves along the aisle at the given sim y, level with the robot, looking at it.
    Side { y: f32, height: f32, xs: (f32, f32), lead: f32, look_ahead: f32, look_h: f32, fov: f32 },
    /// Ahead of the robot and a little to the side, low, looking back at it.
    LowFront { ahead: f32, side: f32, height: f32, fov: f32 },
    /// Straight down from above a fixed point (sim x, y) or above the robot.
    Overhead { at: Option<(f32, f32)>, height: f32, fov: f32 },
    /// Close to one of the front wheels (left), looking at it, moving with the robot.
    Wheel { distance: f32, height: f32, az: f32, shift: f32, fov: f32 },
    /// Straight line between two positions, looking at a point that also moves in a line.
    Dolly { from: Vec3, to: Vec3, look_from: Vec3, look_to: Vec3, fov: f32 },
}

/// Heading of the robot's smoothed motion at simulated time `t`, from the track.
fn heading(track: &Track, t: f32) -> (f32, f32) {
    let a = track.smooth((t - 0.5).max(0.0), 0.3);
    let b = track.smooth(t + 0.5, 0.3);
    let d = (b.0 - a.0, b.1 - a.1);
    let l = d.0.hypot(d.1);
    if l < 0.05 {
        let s = track.at(t);
        (s.yaw.cos(), s.yaw.sin())
    } else {
        (d.0 / l, d.1 / l)
    }
}

impl Rig {
    pub fn pose(&self, tv: f32, dur: f32, t: f32, track: &Track) -> Pose {
        let u = smooth(tv / dur.max(1e-3));
        match *self {
            Rig::Orbit { anchor, az, radius, height, fov } => {
                let Anchor::Point(x, y, h) = anchor;
                let c = bv(x, y, h);
                let a = lerp(az.0, az.1, u).to_radians();
                let r = lerp(radius.0, radius.1, u);
                let h = lerp(height.0, height.1, u);
                let pos = Vec3::new(c.x + r * a.cos(), h, c.z - r * a.sin());
                Pose { pos, look: c, up: Vec3::Y, fov }
            }
            Rig::Chase { back, height, side, ahead, fov } => {
                let p = track.smooth(t, 0.25);
                let d = heading(track, t);
                let n = (-d.1, d.0);
                let pos = bv(p.0 - d.0 * back + n.0 * side, p.1 - d.1 * back + n.1 * side, height);
                let look = bv(p.0 + d.0 * ahead, p.1 + d.1 * ahead, 0.22);
                Pose { pos, look, up: Vec3::Y, fov }
            }
            Rig::Side { y, height, xs, lead, look_ahead, look_h, fov } => {
                let p = track.smooth(t, 0.3);
                let x = (p.0 + lead).clamp(xs.0, xs.1);
                Pose {
                    pos: bv(x, y, height),
                    look: bv(p.0 + look_ahead, p.1, look_h),
                    up: Vec3::Y,
                    fov,
                }
            }
            Rig::LowFront { ahead, side, height, fov } => {
                let p = track.smooth(t, 0.3);
                let d = heading(track, t);
                let n = (-d.1, d.0);
                let pos =
                    bv(p.0 + d.0 * ahead + n.0 * side, p.1 + d.1 * ahead + n.1 * side, height);
                Pose { pos, look: bv(p.0, p.1, 0.25), up: Vec3::Y, fov }
            }
            Rig::Overhead { at, height, fov } => {
                let c = at.unwrap_or_else(|| track.smooth(t, 0.6));
                Pose { pos: bv(c.0, c.1, height), look: bv(c.0, c.1, 0.0), up: Vec3::NEG_Z, fov }
            }
            Rig::Wheel { distance, height, az, shift, fov } => {
                let p = track.smooth(t, 0.15);
                let s = track.at(t);
                let (sn, cs) = s.yaw.sin_cos();
                // Front left wheel in the body frame; the camera stands `distance` from it, `az`
                // degrees round from straight out to the left towards the front, and looks at a
                // point `shift` back towards the middle of the robot.
                let (wx, wy) = (0.27, 0.25);
                let a = az.to_radians();
                let local = |x: f32, y: f32| (p.0 + cs * x - sn * y, p.1 + sn * x + cs * y);
                let c = local(wx + distance * a.sin(), wy + distance * a.cos());
                let l = local(wx - shift, wy - 0.1 * shift.abs());
                Pose { pos: bv(c.0, c.1, height), look: bv(l.0, l.1, 0.12), up: Vec3::Y, fov }
            }
            Rig::Dolly { from, to, look_from, look_to, fov } => {
                Pose { pos: from.lerp(to, u), look: look_from.lerp(look_to, u), up: Vec3::Y, fov }
            }
        }
    }
}

/// Whether a camera at this Bevy position is inside a rack, a column, a pallet or a wall.
pub fn blocked(layout: &Layout, pos: Vec3) -> bool {
    let (x, y) = (pos.x, -pos.z);
    if pos.y < 6.2 && (x.abs() > HALL.0 / 2.0 - 0.3 || y.abs() > HALL.1 / 2.0 - 0.3) {
        return true;
    }
    pos.y < 4.6
        && layout.solids.iter().any(|s| {
            let r = s.rect;
            // Racks are tall; props are not as tall as a camera at 2 m.
            let tall = matches!(s.name, "rack" | "column" | "office partition");
            let top = if tall { 4.6 } else { 1.6 };
            pos.y < top && x > r.x0 - 0.2 && x < r.x1 + 0.2 && y > r.y0 - 0.2 && y < r.y1 + 0.2
        })
}
