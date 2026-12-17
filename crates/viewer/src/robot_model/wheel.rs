//! The four tyres and the wheel centre. Built about the z axis, outer face towards +z;
//! the caller turns the axis to the robot's y axis.

use std::f32::consts::{FRAC_PI_2, TAU};

use bevy::prelude::*;
use gripmap_sim::TyreType;

use super::mesh::{Geo, arc, cap, cylinder, grid, lathe, rounded_box};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Detail {
    High,
    Low,
}

/// One wheel, split by material.
pub struct WheelGeo {
    pub tread: Geo,
    pub side: Geo,
    pub rim: Geo,
    pub dark: Geo,
    pub mark: Geo,
}

const R: f32 = 0.10;
const HW: f32 = 0.025;

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Tread depth in 0..1 (1 = bottom of a groove) of the pneumatic block pattern.
/// `t` runs across the tread from -1 to 1, `a` is the angle round the wheel.
fn block_groove(a: f32, t: f32) -> f32 {
    let w = t.abs();
    let lon = 1.0 - smooth(0.05, 0.11, (w - 0.37).abs());
    let pitch = TAU / 16.0;
    // Slanted lateral grooves, mirrored staggered between the two shoulders.
    let phase = (a + t.signum() * pitch * 0.5 + (w - 0.37) * 0.30) / pitch;
    let frac = phase.rem_euclid(1.0);
    let d = frac.min(1.0 - frac) * pitch;
    let lat = (1.0 - smooth(0.040, 0.100, d)) * smooth(0.40, 0.48, w);
    // Short sipes across the centre rib.
    let ph2 = (a / (pitch * 0.5)).rem_euclid(1.0);
    let sipe = (1.0 - smooth(0.012, 0.040, ph2.min(1.0 - ph2) * pitch * 0.5))
        * (1.0 - smooth(0.25, 0.32, w))
        * 0.45;
    lon.max(lat).max(sipe)
}

/// Cross-section of the tyre as rows `(radius, z)` from the inner bead of the -z side
/// to the +z side. Returns the rows and the index range of the tread.
fn profile(kind: TyreType, detail: Detail) -> (Vec<Vec2>, usize, usize) {
    let mut rows: Vec<Vec2> = Vec::new();
    let low = detail == Detail::Low;
    match kind {
        TyreType::Pneumatic => {
            let half = [
                (0.0640, 0.0205),
                (0.0668, 0.0240),
                (0.0720, 0.0256),
                (0.0800, 0.0262),
                (0.0880, 0.0250),
                (0.0935, 0.0225),
            ];
            let left: Vec<Vec2> = half.iter().map(|&(r, z)| Vec2::new(r, -z)).collect();
            rows.extend(left.iter().copied());
            let start = rows.len();
            let step = if low { 0.25 } else { 0.0625 };
            let n = (2.0 / step) as i32;
            for k in 0..=n {
                let t = -1.0 + k as f32 * step;
                let z = t * 0.0205;
                let crown = R - 0.0028 * t.powi(4) - 0.0022 * (t.abs() * t.abs());
                rows.push(Vec2::new(crown, z));
            }
            let end = rows.len() - 1;
            rows.extend(half.iter().rev().map(|&(r, z)| Vec2::new(r, z)));
            (rows, start, end)
        }
        _ => {
            let (e, r_in) = match kind {
                TyreType::SoftRubber => (0.0070, 0.072),
                TyreType::Polyurethane75A => (0.0085, 0.070),
                _ => (0.0055, 0.070),
            };
            let grooves: &[(f32, f32, f32)] = match kind {
                TyreType::Polyurethane75A if !low => {
                    &[(-0.0105, 0.0030, 0.0013), (0.0105, 0.0030, 0.0013)]
                }
                _ => &[],
            };
            rows.push(Vec2::new(r_in, -HW));
            rows.push(Vec2::new(R - e, -HW));
            let steps = if low { 2 } else { 4 };
            rows.extend(arc(Vec2::new(R - e, -HW + e), e, -FRAC_PI_2, 0.0, steps));
            let start = rows.len() - 1;
            let z0 = -HW + e;
            let z1 = HW - e;
            let mut zs = vec![z0, z1];
            for &(zc, w, _) in grooves {
                zs.extend([zc - w, zc - w * 0.5, zc, zc + w * 0.5, zc + w]);
            }
            if grooves.is_empty() {
                zs.push(0.0);
            }
            zs.sort_by(f32::total_cmp);
            zs.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
            for z in zs {
                let dip: f32 = grooves
                    .iter()
                    .map(|&(zc, w, d)| d * (1.0 - smooth(w * 0.35, w, (z - zc).abs())))
                    .sum();
                rows.push(Vec2::new(R - dip, z));
            }
            let end = rows.len() - 1;
            rows.extend(
                arc(Vec2::new(R - e, HW - e), e, 0.0, FRAC_PI_2, steps).into_iter().skip(1),
            );
            rows.push(Vec2::new(r_in, HW));
            (rows, start, end)
        }
    }
}

fn tyre(kind: TyreType, detail: Detail) -> (Geo, Geo) {
    let (prof, t0, t1) = profile(kind, detail);
    let cols = match (kind, detail) {
        (_, Detail::Low) => 22,
        (TyreType::Pneumatic, _) => 192,
        _ => 80,
    };
    let pneu = kind == TyreType::Pneumatic && detail == Detail::High;
    let rows: Vec<Vec<Vec3>> = prof
        .iter()
        .enumerate()
        .map(|(i, q)| {
            (0..cols)
                .map(|k| {
                    let a = TAU * k as f32 / cols as f32;
                    let mut r = q.x;
                    if pneu && (t0..=t1).contains(&i) {
                        let t = q.y / 0.0205;
                        r -= 0.0055 * block_groove(a, t.clamp(-1.0, 1.0));
                    }
                    Vec3::new(r * a.cos(), r * a.sin(), q.y)
                })
                .collect()
        })
        .collect();
    // Tread UVs tile the fine-tread normal map: 40 repeats round, one per 16 mm across.
    let uv = move |i: usize, j: usize, _: usize| {
        Vec2::new(40.0 * j as f32 / cols as f32, prof[i].y / 0.016)
    };
    let all = grid(&rows, true, None, Some(&uv));
    let per_row = cols + 1;
    let tread = all.subset(&|v| (t0..t1).contains(&(v / per_row)));
    let side = all.subset(&|v| !(t0..t1).contains(&(v / per_row)));
    (tread, side)
}

/// Closed ring cross-section r0..r1, z0..z1 with rounded corners, as a lathe strip.
fn ring(r0: f32, r1: f32, z0: f32, z1: f32, e: f32) -> Vec<Vec2> {
    let mut s = Vec::new();
    s.extend(arc(Vec2::new(r0 + e, z0 + e), e, -std::f32::consts::PI, -FRAC_PI_2, 2));
    s.extend(arc(Vec2::new(r1 - e, z0 + e), e, -FRAC_PI_2, 0.0, 2));
    s.extend(arc(Vec2::new(r1 - e, z1 - e), e, 0.0, FRAC_PI_2, 2));
    s.extend(arc(Vec2::new(r0 + e, z1 - e), e, FRAC_PI_2, std::f32::consts::PI, 2));
    s.push(s[0]);
    s
}

fn hub_face(rim_r: f32, detail: Detail, spokes: usize, metal: &mut Geo, dark: &mut Geo) {
    let segs = if detail == Detail::Low { 14 } else { 40 };
    if detail == Detail::Low {
        let disc: Vec<Vec2> = (0..segs)
            .map(|k| Vec2::from_angle(TAU * k as f32 / segs as f32) * (rim_r - 0.007))
            .collect();
        dark.add(&cap(&disc, 0.0115, true), Mat4::IDENTITY);
        metal.add(&cylinder(rim_r, 0.0185, 0.0238, 0.0, segs), Mat4::IDENTITY);
        metal.add(&cylinder(0.0245, 0.009, 0.0265, 0.0, segs), Mat4::IDENTITY);
        return;
    }
    // Rim lip and back plate.
    metal.add(&lathe(&[ring(rim_r - 0.008, rim_r, 0.0185, 0.0238, 0.0014)], segs), Mat4::IDENTITY);
    let disc: Vec<Vec2> = (0..segs)
        .map(|k| Vec2::from_angle(TAU * k as f32 / segs as f32) * (rim_r - 0.007))
        .collect();
    dark.add(&cap(&disc, 0.0115, true), Mat4::IDENTITY);
    // Hub boss and centre cap.
    metal.add(&cylinder(0.0245, 0.009, 0.0265, 0.003, segs), Mat4::IDENTITY);
    dark.add(&cylinder(0.0105, 0.0262, 0.0272, 0.001, 20), Mat4::IDENTITY);
    if detail == Detail::Low {
        return;
    }
    let spoke = rounded_box(Vec3::new(rim_r - 0.020, 0.0125, 0.0085), 0.003, 1);
    for k in 0..spokes {
        let a = TAU * k as f32 / spokes as f32;
        let m = Mat4::from_rotation_z(a)
            * Mat4::from_translation(Vec3::new(0.5 * (rim_r - 0.001 + 0.0215), 0.0, 0.0188));
        metal.add(&spoke, m);
    }
    // Six socket-head screws on the boss.
    let screw = cylinder(0.0030, 0.0, 0.0030, 0.0008, 12);
    let socket = cylinder(0.0014, 0.0, 0.0003, 0.0, 6);
    for k in 0..6 {
        let a = TAU * (k as f32 + 0.5) / 6.0;
        let p = Vec3::new(0.0165 * a.cos(), 0.0165 * a.sin(), 0.0262);
        metal.add(&screw, Mat4::from_translation(p));
        dark.add(&socket, Mat4::from_translation(p + Vec3::Z * 0.0029));
    }
}

pub fn wheel(kind: TyreType, detail: Detail) -> WheelGeo {
    let (tread, side) = tyre(kind, detail);
    let rim_r = if kind == TyreType::Pneumatic { 0.0625 } else { 0.0690 };
    let (mut rim, mut dark) = (Geo::default(), Geo::default());
    hub_face(rim_r, detail, 5, &mut rim, &mut dark);
    // The inboard face: same hub turned over.
    let (mut rim_in, mut dark_in) = (Geo::default(), Geo::default());
    hub_face(rim_r, Detail::Low, 5, &mut rim_in, &mut dark_in);
    let flip = Mat4::from_rotation_x(std::f32::consts::PI);
    rim.add(&rim_in, flip);
    dark.add(&dark_in, flip);
    let mut mark = Geo::default();
    if detail == Detail::High {
        // Torque stripe on the rim lip.
        let a = 0.5;
        let m = Mat4::from_rotation_z(a)
            * Mat4::from_translation(Vec3::new(rim_r - 0.0040, 0.0, 0.0238));
        mark.add(&rounded_box(Vec3::new(0.0075, 0.0034, 0.0016), 0.0005, 1), m);
    }
    WheelGeo { tread, side, rim, dark, mark }
}
