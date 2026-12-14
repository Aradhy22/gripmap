//! Decals, screws, charging contacts, antenna and the payload.

use std::f32::consts::{FRAC_PI_2, PI};

use bevy::prelude::*;

use super::body::{DECK_Z, HX, HY};
use super::mesh::{Geo, cylinder, grid, lathe, rounded_box};
use super::parts::{Mat, Parts, decal, screw};
use super::wheel::Detail;

pub fn details(p: &mut Parts, detail: Detail) {
    let hi = detail == Detail::High;
    let e = 0.0007;
    // Wordmark on both flanks, reading from front to back on each side.
    for s in [1.0f32, -1.0] {
        decal(
            p,
            Mat::Logo,
            Vec3::new(0.0, s * (HY + e), 0.186),
            Vec3::Y * s,
            Vec3::Z,
            0.092,
            0.0288,
        );
    }
    if !hi {
        return;
    }
    // Rear: vents, warning label, rating plate.
    let n = -Vec3::X;
    decal(p, Mat::Vents, Vec3::new(-HX - e, 0.0, 0.234), n, Vec3::Z, 0.12, 0.030);
    decal(p, Mat::Warning, Vec3::new(-HX - e, -0.115, 0.203), n, Vec3::Z, 0.070, 0.0467);
    decal(p, Mat::Plate, Vec3::new(-HX - e, 0.115, 0.205), n, Vec3::Z, 0.070, 0.035);

    // Charging contacts on the rear bumper.
    let bx = -(HX + 0.011);
    p.put(
        Mat::Graphite,
        &rounded_box(Vec3::new(0.008, 0.110, 0.026), 0.003, 1),
        Mat4::from_translation(Vec3::new(bx - 0.002, 0.0, 0.129)),
    );
    for y in [-0.032f32, 0.032] {
        p.put(
            Mat::Brass,
            &rounded_box(Vec3::new(0.005, 0.042, 0.016), 0.002, 1),
            Mat4::from_translation(Vec3::new(bx - 0.0065, y, 0.129)),
        );
    }

    // Cover and bumper screws.
    for s in [1.0f32, -1.0] {
        for x in [-0.055f32, 0.055] {
            screw(p, Vec3::new(x, s * HY, 0.176), Vec3::Y * s, 0.0032, Detail::High);
        }
    }
    for y in [-0.14f32, 0.14] {
        screw(p, Vec3::new(HX, y, 0.176), Vec3::X, 0.0032, Detail::High);
        screw(p, Vec3::new(-HX, y, 0.176), -Vec3::X, 0.0032, Detail::High);
        screw(p, Vec3::new(HX + 0.011, y, 0.095), Vec3::X, 0.0034, Detail::High);
        screw(p, Vec3::new(-HX - 0.011, y, 0.095), -Vec3::X, 0.0034, Detail::High);
    }

    // Antenna on the front left of the deck.
    let base = Mat4::from_translation(Vec3::new(0.27, 0.165, DECK_Z));
    p.put(Mat::Graphite, &cylinder(0.013, 0.0, 0.010, 0.003, 20), base);
    let rod: Vec<Vec2> = [
        (0.0070, 0.0),
        (0.0070, 0.012),
        (0.0050, 0.022),
        (0.0046, 0.120),
        (0.0040, 0.132),
        (0.0025, 0.138),
        (0.0, 0.140),
    ]
    .iter()
    .map(|&(r, z)| Vec2::new(r, z))
    .collect();
    p.put(
        Mat::Rubber,
        &lathe(&[rod], 14),
        base * Mat4::from_translation(Vec3::Z * 0.008) * Mat4::from_rotation_y(-0.12),
    );
}

/// A flat strap along `path`, `w` wide along x, drawn on both faces.
fn webbing(path: &[Vec3], w: f32) -> Geo {
    let rows: Vec<Vec<Vec3>> =
        path.iter().map(|q| vec![*q - Vec3::X * w / 2.0, *q + Vec3::X * w / 2.0]).collect();
    let mut back = rows.clone();
    back.reverse();
    let mut g = grid(&rows, false, None, None);
    // Back face: the same ribbon, 2 mm thick, reversed.
    let thick = 0.0016;
    let inner: Vec<Vec<Vec3>> = back
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let k = back.len() - 1 - i;
            let tan = (path[(k + 1).min(path.len() - 1)] - path[k.saturating_sub(1)]).normalize();
            let nrm = Vec3::X.cross(tan);
            r.iter().map(|q| *q - nrm * thick).collect()
        })
        .collect();
    g.add(&grid(&inner, false, None, None), Mat4::IDENTITY);
    g
}

/// Corner points joined by short curves.
fn rounded(points: &[Vec3], r: f32) -> Vec<Vec3> {
    let mut out = vec![points[0]];
    for w in points.windows(3) {
        let (a, b, c) = (w[0], w[1], w[2]);
        let da = (a - b).normalize() * r.min(a.distance(b) * 0.5);
        let dc = (c - b).normalize() * r.min(c.distance(b) * 0.5);
        for k in 0..=4 {
            let t = k as f32 / 4.0;
            let p0 = b + da;
            let p2 = b + dc;
            out.push(p0.lerp(b, t).lerp(b.lerp(p2, t), t));
        }
    }
    out.push(*points.last().unwrap());
    out
}

fn kraft_box(p: &mut Parts, size: Vec3, at: Vec3, label: bool) {
    p.put(Mat::Carton, &rounded_box(size, 0.004, 2), Mat4::from_translation(at));
    let top = at + Vec3::Z * (size.z / 2.0 + 0.0006);
    decal(p, Mat::Tape, top, Vec3::Z, Vec3::X, 0.05, size.y * 0.999);
    if label {
        decal(
            p,
            Mat::Label,
            at + Vec3::new(0.0, size.y / 2.0 + 0.0006, size.z * 0.05),
            Vec3::Y,
            Vec3::Z,
            0.095,
            0.0713,
        );
    }
}

fn strap(p: &mut Parts, x: f32, outline: &[(f32, f32)]) {
    // Path in the yz plane: from the left rail, up and over the load, down to the right rail.
    let pts: Vec<Vec3> = outline.iter().map(|&(y, z)| Vec3::new(x, y, z)).collect();
    let path = rounded(&pts, 0.012);
    p.put(Mat::Strap, &webbing(&path, 0.026), Mat4::IDENTITY);
    // Ratchet buckle on top.
    let top = outline.iter().map(|q| q.1).fold(f32::MIN, f32::max);
    p.put(
        Mat::Steel,
        &rounded_box(Vec3::new(0.040, 0.050, 0.010), 0.003, 1),
        Mat4::from_translation(Vec3::new(x, 0.02, top + 0.0045)),
    );
    for y in [-0.2135f32, 0.2135] {
        p.put(
            Mat::Steel,
            &rounded_box(Vec3::new(0.030, 0.014, 0.012), 0.003, 1),
            Mat4::from_translation(Vec3::new(x, y, DECK_Z + 0.025)),
        );
    }
}

/// Payload on the deck. `cx, cy`: centre of the footprint. Sizes stay inside
/// 0.40 x 0.40 x 0.30.
pub fn payload(p: &mut Parts, mass: f32, cx: f32, cy: f32) {
    if mass <= 0.0 {
        return;
    }
    let z0 = DECK_Z + 0.0005;
    let s = 0.0025;
    if mass < 30.0 {
        let size = Vec3::new(0.36, 0.32, 0.22);
        kraft_box(p, size, Vec3::new(cx, cy, z0 + size.z / 2.0), true);
        let (hy, top) = (size.y / 2.0 + s, z0 + size.z + s);
        strap(
            p,
            cx,
            &[
                (cy - 0.2135, DECK_Z + 0.02),
                (cy - hy, z0 + 0.012),
                (cy - hy, top),
                (cy + hy, top),
                (cy + hy, z0 + 0.012),
                (cy + 0.2135, DECK_Z + 0.02),
            ],
        );
    } else {
        let low = Vec3::new(0.40, 0.38, 0.16);
        let high = Vec3::new(0.34, 0.30, 0.13);
        kraft_box(p, low, Vec3::new(cx, cy, z0 + low.z / 2.0), true);
        kraft_box(p, high, Vec3::new(cx - 0.012, cy + 0.006, z0 + low.z + high.z / 2.0), false);
        let (ly, hy) = (low.y / 2.0 + s, high.y / 2.0 + s);
        let (zl, zt) = (z0 + low.z + s, z0 + low.z + high.z + s);
        for dx in [-0.10f32, 0.10] {
            strap(
                p,
                cx + dx,
                &[
                    (cy - 0.2135, DECK_Z + 0.02),
                    (cy - ly, z0 + 0.012),
                    (cy - ly, zl),
                    (cy + 0.006 - hy, zl),
                    (cy + 0.006 - hy, zt),
                    (cy + 0.006 + hy, zt),
                    (cy + 0.006 + hy, zl),
                    (cy + ly, zl),
                    (cy + ly, z0 + 0.012),
                    (cy + 0.2135, DECK_Z + 0.02),
                ],
            );
        }
    }
    let _ = (PI, FRAC_PI_2);
}
