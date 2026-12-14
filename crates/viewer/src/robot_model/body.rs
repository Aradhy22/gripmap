//! Chassis: bands of cover, bumper, light strip, wheel arches, deck and what sits on it.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use bevy::prelude::*;

use super::mesh::{Geo, Outline, Row, arc, cap, cylinder, grid, lathe, rounded_box, row, sweep};
use super::parts::{Mat, Parts, screw};
use super::wheel::Detail;

pub const HX: f32 = 0.36;
pub const HY: f32 = 0.27;
const RC: f32 = 0.095;
/// Wheel centre x and z, and the radius of the arch round it.
pub const WX: f32 = 0.20;
pub const WZ: f32 = 0.10;
const ARCH_R: f32 = 0.118;
/// Inner face of the wheel well (the chassis plate the drives are bolted to).
const Y_IN: f32 = 0.125;
pub const DECK_Z: f32 = 0.304;
pub const MAST_X: f32 = 0.20;

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Height of the underside of a cover at an outline point: the wheel arch.
fn arch_floor(p: Vec2, pad: f32) -> f32 {
    let dx = (p.x.abs() - WX).abs();
    let r = ARCH_R + pad;
    if dx >= r {
        return 0.0;
    }
    smooth(0.17, 0.215, p.y.abs()) * (WZ + (r * r - dx * dx).sqrt())
}

/// Outer y of the covers at x (the outline), for the straight side and the corner.
fn outline_y(x: f32) -> f32 {
    let c = HX - RC;
    let ax = x.abs();
    if ax <= c { HY } else { HY - RC + (RC * RC - (ax - c).powi(2)).max(0.0).sqrt() }
}

fn one(_: Vec2) -> f32 {
    1.0
}

fn rows_from(lo: &[(f32, f32, f32)]) -> Vec<Row> {
    lo.iter().map(|&(i, z, f)| row(i, z, f)).collect()
}

/// Profile of a band with a rounded outside, given as (out, z) points, `out` positive
/// towards the outside.
fn band_rows(z0: f32, z1: f32, rb: f32, rt: f32, p: f32, n: usize) -> Vec<Row> {
    let mut v: Vec<(f32, f32, f32)> = vec![(0.004, z0, 1.0), (-(p - rb), z0, 1.0)];
    for q in arc(Vec2::new(p - rb, z0 + rb), rb, -FRAC_PI_2, 0.0, n).into_iter().skip(1) {
        v.push((-q.x, q.y, 1.0));
    }
    v.push((-p, z1 - rt, 0.0));
    for q in arc(Vec2::new(p - rt, z1 - rt), rt, 0.0, FRAC_PI_2, n).into_iter().skip(1) {
        v.push((-q.x, q.y, 0.0));
    }
    v.push((0.004, z1, 0.0));
    rows_from(&v)
}

/// Sweep with the arch cut, collapsing where the arch swallows the whole band.
fn banded(o: &Outline, rows: &[Row], pad: f32) -> Geo {
    let zbot = rows.iter().map(|r| r.z).fold(f32::MAX, f32::min);
    let zlim = rows.iter().filter(|r| r.follow < 0.5).map(|r| r.z).fold(f32::MAX, f32::min);
    let inset_ref = rows.iter().find(|r| r.follow < 0.5).map_or(0.0, |r| r.inset);
    let mut g_rows: Vec<Vec<Vec3>> = Vec::new();
    let mut n_rows: Vec<Vec<Vec3>> = Vec::new();
    for (k, rw) in rows.iter().enumerate() {
        // Profile slope: outwards component and height of the surface normal.
        let (a, c) = (rows[k.saturating_sub(1)], rows[(k + 1).min(rows.len() - 1)]);
        let (d_out, dz) = (-(c.inset - a.inset), c.z - a.z);
        let t = Vec2::new(dz, -d_out).normalize_or_zero();
        let mut pts = Vec::new();
        let mut nrm = Vec::new();
        for (p, n) in &o.pts {
            let lift = (arch_floor(*p, pad) - zbot).max(0.0);
            let cf = smooth(0.7, 1.0, lift / (zlim - zbot).max(1e-4));
            let z = rw.z + lift * rw.follow;
            let z = if rw.follow > 0.0 { z.min(zlim) } else { z };
            let z = z + (zlim - z) * cf;
            let tp = if pad > 0.0 {
                let dist = (p.x.abs() - WX).abs() - (ARCH_R + pad);
                let w = smooth(0.17, 0.215, p.y.abs());
                1.0 - w * (1.0 - smooth(0.0, 0.035, dist))
            } else {
                1.0
            };
            let base = if rw.inset < 0.0 { rw.inset * tp } else { rw.inset };
            let base = base + 0.0015 * (1.0 - tp);
            let iref =
                if inset_ref < 0.0 { inset_ref * tp } else { inset_ref } + 0.0015 * (1.0 - tp);
            let inset = base + (iref - base) * cf;
            pts.push((*p - *n * inset).extend(z));
            nrm.push(Vec3::new(n.x * t.x, n.y * t.x, t.y));
        }
        g_rows.push(pts);
        n_rows.push(nrm);
    }
    grid(&g_rows, true, Some(&n_rows), None)
}

/// Arch path in the xz plane for the wheel at x = `cx`: up the near side, over the top.
fn arch_path(cx: f32, r: f32, steps: usize) -> Vec<Vec2> {
    let mut v = vec![Vec2::new(cx + r, 0.07)];
    v.extend(arc(Vec2::new(cx, WZ), r, 0.0, PI, steps));
    v.push(Vec2::new(cx - r, 0.07));
    v
}

/// Wheel-well liner, plate and trim for the left side, wheel at x = `cx`.
fn wheel_well(p: &mut Parts, cx: f32, detail: Detail) {
    let steps = if detail == Detail::Low { 8 } else { 28 };
    let path = arch_path(cx, ARCH_R, steps);
    // Roof and sides of the well, from the plate out to the cover.
    let rows: Vec<Vec<Vec3>> = [Y_IN, 0.262]
        .iter()
        .map(|&y| path.iter().map(|q| Vec3::new(q.x, y.min(outline_y(q.x) - 0.006), q.y)).collect())
        .collect();
    p.put(Mat::Inner, &grid(&rows, false, None, None), Mat4::IDENTITY);
    // The plate the drive is bolted to.
    let pts: Vec<Vec2> = path.iter().map(|q| Vec2::new(q.x, -q.y)).collect();
    let plate = cap(&pts, Y_IN, true).transformed(Mat4::from_rotation_x(-FRAC_PI_2));
    p.put(Mat::Inner, &plate, Mat4::IDENTITY);
    if detail == Detail::Low {
        return;
    }
    // Rubber fender trim along the cut edge.
    let trim_path = arch_path(cx, ARCH_R + 0.0025, steps);
    let m = trim_path.len();
    let rows: Vec<Vec<Vec3>> = (0..8)
        .map(|k| {
            let a = TAU * k as f32 / 8.0;
            (0..m)
                .map(|j| {
                    let q = trim_path[j];
                    let out = (q - Vec2::new(cx, WZ)).normalize_or_zero();
                    let rr = 0.0048;
                    let y = outline_y(q.x) - 0.0075 + rr * a.sin();
                    Vec3::new(q.x + out.x * rr * a.cos(), y, q.y + out.y * rr * a.cos())
                })
                .collect()
        })
        .collect();
    p.put(Mat::Rubber, &grid(&rows, true, None, None), Mat4::IDENTITY);
}

/// Gearbox and motor stub in the well, left side. Axis along +y, wheel at (cx, WZ).
fn drive(p: &mut Parts, cx: f32) {
    // Only gearbox, flange and motor can; all of it is out of the ghost.
    let axis = Mat4::from_translation(Vec3::new(cx, 0.0, WZ)) * Mat4::from_rotation_x(-FRAC_PI_2);
    // Gearbox GP 42: steel housing with two grooves, flange, output hub.
    p.put(Mat::Steel, &cylinder(0.021, Y_IN + 0.028, 0.208, 0.002, 28), axis);
    p.put(Mat::Steel, &cylinder(0.0265, Y_IN + 0.024, Y_IN + 0.032, 0.0015, 28), axis);
    p.put(Mat::Inner, &cylinder(0.0235, 0.196, 0.2085, 0.001, 28), axis);
    p.put(Mat::Steel, &cylinder(0.0095, 0.208, 0.2235, 0.001, 20), axis);
    // Motor can and its end cap, the part behind the flange.
    p.put(Mat::Steel, &cylinder(0.0200, Y_IN, Y_IN + 0.026, 0.0015, 28), axis);
    p.put(Mat::Inner, &cylinder(0.0212, Y_IN + 0.010, Y_IN + 0.016, 0.0008, 28), axis);
    // Four flange screws.
    for k in 0..4 {
        let a = FRAC_PI_2 * (k as f32 + 0.5);
        let q = Vec3::new(0.0 + 0.019 * a.cos(), Y_IN + 0.0322, WZ + 0.019 * a.sin());
        let at = Vec3::new(cx + q.x, q.y, q.z);
        screw(p, at, Vec3::Y, 0.0030, Detail::High);
    }
}

/// An extruded T-slot rail along x, centred at `y`.
fn t_slot(len: f32) -> Geo {
    let q = [
        (-0.010, 0.0),
        (0.010, 0.0),
        (0.010, 0.020),
        (0.0033, 0.020),
        (0.0033, 0.018),
        (0.0075, 0.018),
        (0.0075, 0.0115),
        (-0.0075, 0.0115),
        (-0.0075, 0.018),
        (-0.0033, 0.018),
        (-0.0033, 0.020),
        (-0.010, 0.020),
    ];
    let mut g = Geo::default();
    for k in 0..q.len() {
        let (a, b) = (q[k], q[(k + 1) % q.len()]);
        let rows = vec![
            vec![Vec3::new(-len / 2.0, a.0, a.1), Vec3::new(-len / 2.0, b.0, b.1)],
            vec![Vec3::new(len / 2.0, a.0, a.1), Vec3::new(len / 2.0, b.0, b.1)],
        ];
        // du along the edge, dv along +x: normal = edge x x.
        g.add(&grid(&rows, false, None, None), Mat4::IDENTITY);
    }
    // End caps from rectangles covering the section.
    let rects = [
        (-0.010, 0.0, 0.010, 0.0115),
        (-0.010, 0.0115, -0.0075, 0.018),
        (0.0075, 0.0115, 0.010, 0.018),
        (-0.010, 0.018, -0.0033, 0.020),
        (0.0033, 0.018, 0.010, 0.020),
    ];
    let to_yz = Mat4::from_cols(Vec4::Y, Vec4::Z, Vec4::X, Vec4::W);
    for &(u0, v0, u1, v1) in &rects {
        let pts = [Vec2::new(u0, v0), Vec2::new(u1, v0), Vec2::new(u1, v1), Vec2::new(u0, v1)];
        g.add(&cap(&pts, len / 2.0, true), to_yz);
        g.add(&cap(&pts, -len / 2.0, false), to_yz);
    }
    g
}

pub fn build(p: &mut Parts, detail: Detail) {
    let hi = detail == Detail::High;
    let step = if hi { 0.008 } else { 0.1 };
    let cs = if hi { 8 } else { 3 };
    let o = Outline::rounded_rect(HX, HY, RC, cs, step).with_breaks(&[
        WX + ARCH_R,
        WX - ARCH_R,
        -WX + ARCH_R,
        -WX - ARCH_R,
        WX + ARCH_R + 0.02,
        WX - ARCH_R - 0.02,
        -WX + ARCH_R + 0.02,
        -WX - ARCH_R - 0.02,
    ]);

    // Core between the bands, so gaps show dark and not the inside.
    let skirt = if hi {
        rows_from(&[
            (0.008, 0.0700, 1.0),
            (0.002, 0.0715, 1.0),
            (0.0, 0.0745, 1.0),
            (0.0, 0.1480, 0.0),
            (0.0010, 0.1510, 0.0),
            (0.0040, 0.1530, 0.0),
            (0.0080, 0.1540, 0.0),
        ])
    } else {
        rows_from(&[(0.008, 0.07, 1.0), (0.0, 0.0745, 1.0), (0.0, 0.148, 0.0), (0.008, 0.154, 0.0)])
    };
    p.put(Mat::Graphite, &banded(&o, &skirt, 0.0), Mat4::IDENTITY);
    let core = rows_from(&[(0.008, 0.1500, 1.0), (0.008, 0.1665, 0.0)]);
    p.put(Mat::Inner, &banded(&o, &core, 0.0), Mat4::IDENTITY);
    let strip = rows_from(&[(0.006, 0.1553, 1.0), (0.006, 0.1590, 0.0)]);
    p.put(Mat::Strip, &banded(&o, &strip, 0.0), Mat4::IDENTITY);

    // Upper cover.
    let mut cover =
        vec![(0.008, 0.1620, 1.0), (0.002, 0.1632, 1.0), (0.0, 0.1665, 1.0), (0.0, 0.2620, 0.0)];
    for q in
        arc(Vec2::new(0.0, 0.262), 0.03, 0.0, FRAC_PI_2, if hi { 6 } else { 2 }).into_iter().skip(1)
    {
        // `arc` gives (cos, sin) scaled: x outwards.
        cover.push((0.03 - q.x, q.y, 0.0));
    }
    let wg = banded(&o, &rows_from(&cover), 0.0);
    p.put(Mat::White, &wg, Mat4::IDENTITY);
    let capg = cap(&o.at_inset(0.03), 0.292, true);
    p.put(Mat::White, &capg, Mat4::IDENTITY);

    // Bumper with a groove, all round except where an arch takes it away.
    let mut b = band_rows(0.078, 0.146, 0.006, 0.006, 0.011, if hi { 3 } else { 2 });
    let groove: [(f32, f32); 4] =
        [(0.0108, 0.1085), (0.0090, 0.1105), (0.0090, 0.1135), (0.0108, 0.1155)];
    let at = b.iter().position(|r| r.z > 0.100 && r.follow < 0.5).unwrap_or(b.len() - 1);
    for (k, (out, z)) in groove.iter().enumerate().filter(|_| hi) {
        b.insert(at + k, row(-out, *z, 0.0));
    }
    // Rows must rise: drop wall rows that the groove overlaps.
    b.dedup_by(|a, c| (a.z - c.z).abs() < 1e-5 && (a.inset - c.inset).abs() < 1e-5);
    let mut last = f32::MIN;
    b.retain(|r| {
        let keep = r.z >= last - 1e-6;
        last = last.max(r.z);
        keep
    });
    p.put(Mat::Rubber, &banded(&o, &b, 0.02), Mat4::IDENTITY);

    // Underside.
    let c = HX - RC;
    let mut xs: Vec<f32> =
        (0..=40).map(|k| -HX + 0.012 + (2.0 * HX - 0.024) * k as f32 / 40.0).collect();
    for s in [-1.0f32, 1.0] {
        xs.push(s * WX + ARCH_R);
        xs.push(s * WX - ARCH_R);
    }
    xs.sort_by(f32::total_cmp);
    let ye = |x: f32, eps: f32| -> f32 {
        let dx = (x.abs() - WX).abs();
        if dx < ARCH_R - eps { Y_IN } else { outline_y(x) - 0.012 }
    };
    let _ = c;
    let mut top = Vec::new();
    let mut bot = Vec::new();
    for (k, &x) in xs.iter().enumerate() {
        let prev = xs.get(k.wrapping_sub(1)).copied();
        if let Some(px) = prev
            && (x - px).abs() < 1e-6
        {
            continue;
        }
        // Each arch edge appears twice with the two y extents.
        let edge = [WX + ARCH_R, WX - ARCH_R, -WX + ARCH_R, -WX - ARCH_R]
            .iter()
            .any(|e| (e - x).abs() < 1e-6);
        let sides: Vec<f32> = if edge { vec![-1.0, 1.0] } else { vec![0.0] };
        for s in sides {
            let y = ye(x + s * 1e-4, 0.0);
            top.push(Vec3::new(x, y, 0.0705));
            bot.push(Vec3::new(x, -y, 0.0705));
        }
    }
    p.put(Mat::Inner, &grid(&[top, bot], false, None, None), Mat4::IDENTITY);

    // Everything on the left side, then its mirror image for the right.
    let mut left = Parts::default();
    for sx in [WX, -WX] {
        wheel_well(&mut left, sx, detail);
        if detail == Detail::High {
            drive(&mut left, sx);
        }
    }
    estop(&mut left, detail);
    for (m, g) in &left.map {
        p.put(*m, g, Mat4::IDENTITY);
        p.put(*m, &g.mirror_y(), Mat4::IDENTITY);
    }
}

pub fn deck(p: &mut Parts, detail: Detail) {
    let hi = detail == Detail::High;
    let o = Outline::rounded_rect(0.31, 0.23, 0.05, if hi { 6 } else { 3 }, 0.03);
    let rows = rows_from(&[
        (0.004, 0.2910, 0.0),
        (0.0, 0.2935, 0.0),
        (0.0, 0.3005, 0.0),
        (0.0015, 0.3030, 0.0),
        (0.0040, 0.3040, 0.0),
    ]);
    p.put(Mat::Aluminium, &sweep(&o, &rows, &one, &|_| 0.0), Mat4::IDENTITY);
    p.put(Mat::Deck, &cap(&o.at_inset(0.004), 0.304, true), Mat4::IDENTITY);
    if !hi {
        return;
    }
    // Two T-slot rails.
    let rail = t_slot(0.56);
    for s in [-1.0f32, 1.0] {
        p.put(Mat::Steel, &rail, Mat4::from_translation(Vec3::new(0.0, s * 0.2135, DECK_Z)));
    }
    // Deck screws.
    for x in [-0.285f32, 0.285] {
        for y in [-0.13f32, 0.0, 0.13] {
            screw(p, Vec3::new(x, y, DECK_Z), Vec3::Z, 0.0042, detail);
        }
    }
}

/// Lidar on its mast: the fixed part goes into `p`, the head is returned (about its
/// own z axis, built at the origin; place it at x = MAST_X) as (white, glass).
pub fn lidar(p: &mut Parts, detail: Detail) -> (Geo, Geo) {
    let segs = if detail == Detail::High { 40 } else { 12 };
    let at = |z: f32| Mat4::from_translation(Vec3::new(MAST_X, 0.0, z));
    p.put(Mat::Graphite, &cylinder(0.034, DECK_Z, DECK_Z + 0.014, 0.004, segs), at(0.0));
    p.put(Mat::Graphite, &cylinder(0.021, DECK_Z + 0.01, 0.436, 0.0, segs), at(0.0));
    if detail == Detail::High {
        p.put(Mat::Orange, &cylinder(0.0225, 0.372, 0.378, 0.0015, segs), at(0.0));
    }
    p.put(Mat::White, &cylinder(0.046, 0.436, 0.452, 0.005, segs), at(0.0));
    p.put(Mat::Graphite, &cylinder(0.0485, 0.4505, 0.4535, 0.001, segs), at(0.0));
    // Head about z, from 0.452 up to 0.500.
    let h0 = 0.4535;
    let mut white = Geo::default();
    let mut glass = Geo::default();
    white.add(&cylinder(0.0415, h0, 0.4620, 0.0035, segs), Mat4::IDENTITY);
    let mut top = vec![Vec2::new(0.0415, 0.4880)];
    top.extend(arc(Vec2::new(0.0415 - 0.012, 0.500 - 0.012), 0.012, 0.0, FRAC_PI_2, 5));
    top.push(Vec2::new(0.0, 0.500));
    white.add(
        &lathe(&[vec![Vec2::new(0.0415, 0.4880), Vec2::new(0.0415, 0.4890)], top], segs),
        Mat4::IDENTITY,
    );
    glass.add(&cylinder(0.0398, 0.4620, 0.4880, 0.0, segs), Mat4::IDENTITY);
    if detail == Detail::High {
        // Two windows (emitter and receiver) and an orange index.
        for a in [0.0f32, PI] {
            let m =
                Mat4::from_rotation_z(a) * Mat4::from_translation(Vec3::new(0.0405, 0.0, 0.475));
            glass.add(&rounded_box(Vec3::new(0.005, 0.030, 0.019), 0.002, 1), m);
        }
    }
    (white, glass)
}

/// Stereo camera on the front face.
pub fn camera(p: &mut Parts, detail: Detail) {
    let seg = if detail == Detail::High { 24 } else { 10 };
    let face = Vec3::new(HX, 0.0, 0.222);
    p.put(
        Mat::Graphite,
        &rounded_box(Vec3::new(0.030, 0.150, 0.040), 0.008, 2),
        Mat4::from_translation(face),
    );
    let xf = |y: f32, dz: f32| {
        Mat4::from_translation(face + Vec3::new(0.0, y, dz)) * Mat4::from_rotation_y(FRAC_PI_2)
    };
    for y in [-0.050f32, 0.050] {
        p.put(Mat::Steel, &cylinder(0.0145, 0.0, 0.0158, 0.002, seg), xf(y, 0.0));
        p.put(Mat::Glass, &cylinder(0.0108, 0.0, 0.0172, 0.003, seg), xf(y, 0.0));
    }
    p.put(Mat::Glass, &cylinder(0.0075, 0.0, 0.0164, 0.002, seg), xf(0.0, 0.0));
    p.put(
        Mat::Orange,
        &rounded_box(Vec3::new(0.004, 0.058, 0.004), 0.0015, 1),
        Mat4::from_translation(face + Vec3::new(0.0155, 0.0, -0.0145)),
    );
}

/// Emergency stop on the left flank: a guard ring stands higher than the button.
fn estop(p: &mut Parts, detail: Detail) {
    let segs = if detail == Detail::High { 32 } else { 12 };
    let turn =
        Mat4::from_translation(Vec3::new(0.0, HY, 0.236)) * Mat4::from_rotation_x(-FRAC_PI_2);
    let ring = [
        Vec2::new(0.0195, 0.0),
        Vec2::new(0.0295, 0.0),
        Vec2::new(0.0295, 0.011),
        Vec2::new(0.0275, 0.0125),
        Vec2::new(0.0235, 0.0125),
        Vec2::new(0.0230, 0.0110),
        Vec2::new(0.0230, 0.0030),
    ];
    p.put(Mat::Yellow, &lathe(&[ring.to_vec()], segs), turn);
    p.put(Mat::Inner, &cylinder(0.0232, 0.0, 0.0040, 0.0, segs), turn);
    let prof: Vec<Vec2> =
        [(0.0190, 0.0040), (0.0190, 0.0075), (0.0172, 0.0100), (0.0120, 0.0118), (0.0, 0.0125)]
            .iter()
            .map(|&(r, z)| Vec2::new(r, z))
            .collect();
    p.put(Mat::Red, &lathe(&[prof], segs), turn);
}
