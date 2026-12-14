//! Parts container keyed by material, and small shared pieces (screws, decals).

use std::collections::BTreeMap;

use bevy::prelude::*;

use super::mesh::{Geo, cylinder, quad};
use super::wheel::Detail;

/// Every material of the model.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Mat {
    White,
    Graphite,
    /// Dark inner surfaces; left out of the ghost.
    Inner,
    Orange,
    Rubber,
    Deck,
    Aluminium,
    Steel,
    Glass,
    Red,
    Yellow,
    Brass,
    Strip,
    Logo,
    Warning,
    Plate,
    Vents,
    Carton,
    Tape,
    Label,
    Strap,
    Tread,
    Side,
    Rim,
}

impl Mat {
    /// Parts that make up the ghost's outer shell.
    pub fn in_ghost(self) -> bool {
        use Mat::*;
        matches!(self, White | Graphite | Rubber | Deck | Glass | Carton | Tread | Side | Aluminium)
    }
}

#[derive(Default)]
pub struct Parts {
    pub map: BTreeMap<Mat, Geo>,
}

impl Parts {
    pub fn put(&mut self, m: Mat, g: &Geo, xf: Mat4) {
        self.map.entry(m).or_default().add(g, xf);
    }
}

/// A transform that puts a z-up local frame at `at`, with local z along `normal` and
/// local y along `up` (so local x is to the right for someone looking at the face).
pub fn facing(at: Vec3, normal: Vec3, up: Vec3) -> Mat4 {
    let n = normal.normalize();
    let right = up.cross(n).normalize();
    let u = n.cross(right);
    Mat4::from_cols(right.extend(0.0), u.extend(0.0), n.extend(0.0), at.extend(1.0))
}

/// A flat decal quad on a face, upright when seen from outside.
pub fn decal(p: &mut Parts, m: Mat, at: Vec3, normal: Vec3, up: Vec3, w: f32, h: f32) {
    p.put(m, &quad(w, h), facing(at, normal.normalize(), up));
}

/// A socket-head cap screw lying on a surface at `at`, head pointing along `normal`.
pub fn screw(p: &mut Parts, at: Vec3, normal: Vec3, r: f32, detail: Detail) {
    if detail == Detail::Low {
        return;
    }
    let up = if normal.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
    let xf = facing(at, normal, up);
    p.put(Mat::Steel, &cylinder(r, -0.0004, r * 0.55, r * 0.22, 10), xf);
    p.put(Mat::Inner, &cylinder(r * 0.42, 0.0, r * 0.55 + 0.0002, 0.0, 6), xf);
}
