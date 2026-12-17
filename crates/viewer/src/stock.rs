//! Pallets, loads, drums and racks, built into shared meshes.

use bevy::prelude::*;
use gripmap_sim::rng::Rng;

use crate::geometry::{MeshBuilder, Place};
use crate::layout::{BEAM_LEVELS, RACK_HEIGHT, RackRow};

/// One mesh builder per material.
#[derive(Default)]
pub struct Parts {
    pub plaster: MeshBuilder,
    pub corrugated: MeshBuilder,
    pub steel: MeshBuilder,
    pub ceiling: MeshBuilder,
    pub upright: MeshBuilder,
    pub beam: MeshBuilder,
    pub wood: MeshBuilder,
    pub cardboard: MeshBuilder,
    pub plastic: MeshBuilder,
    pub paint: MeshBuilder,
    pub rubber: MeshBuilder,
    pub wrap: MeshBuilder,
    pub glass: MeshBuilder,
    pub lamp: MeshBuilder,
    pub shutter: MeshBuilder,
    pub sign: MeshBuilder,
    pub label: MeshBuilder,
}

/// sRGB colour to the linear vertex colour Bevy expects.
pub fn col(r: f32, g: f32, b: f32) -> [f32; 4] {
    Color::srgb(r, g, b).to_linear().to_f32_array()
}

/// Multiply a colour by a random brightness in `1 +- var`.
pub fn vary(rng: &mut Rng, base: [f32; 3], var: f32) -> [f32; 4] {
    let k = 1.0 + rng.range(-var, var);
    col((base[0] * k).clamp(0.0, 1.0), (base[1] * k).clamp(0.0, 1.0), (base[2] * k).clamp(0.0, 1.0))
}

/// Sim coordinates (x, y, up) to Bevy.
pub fn bv(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, z, -y)
}

pub fn rot2(yaw: f32, x: f32, y: f32) -> (f32, f32) {
    let (s, c) = yaw.sin_cos();
    (c * x - s * y, s * x + c * y)
}

/// A bevelled box given in sim axes: centre, yaw and half extents (along local x, local y, up).
pub fn sbox(
    b: &mut MeshBuilder,
    c: (f32, f32, f32),
    yaw: f32,
    half: (f32, f32, f32),
    bevel: f32,
    scale: f32,
    color: [f32; 4],
) {
    b.bevel_box(
        Place::new(bv(c.0, c.1, c.2), yaw),
        Vec3::new(half.0, half.2, half.1),
        bevel,
        scale,
        color,
    );
}

/// A wooden pallet 1.2 x 1.0 m (x by y) with its bottom at `z0`. Height 0.145 m.
pub fn pallet(p: &mut Parts, rng: &mut Rng, x: f32, y: f32, z0: f32, yaw: f32) {
    let tone = [0.80, 0.70, 0.55];
    let put = |p: &mut Parts, rng: &mut Rng, lx: f32, ly: f32, lz: f32, half: (f32, f32, f32)| {
        let (dx, dy) = rot2(yaw, lx, ly);
        let color = vary(rng, tone, 0.18);
        sbox(&mut p.wood, (x + dx, y + dy, z0 + lz), yaw, half, 0.0, 0.8, color);
    };
    // Three bearers along y.
    for lx in [-0.55, 0.0, 0.55] {
        put(p, rng, lx, 0.0, 0.0685, (0.045, 0.5, 0.0485));
    }
    // Bottom boards along x.
    for ly in [-0.43, 0.0, 0.43] {
        put(p, rng, 0.0, ly, 0.011, (0.6, 0.05, 0.011));
    }
    // Top boards along x.
    for k in 0..7 {
        let ly = -0.465 + k as f32 * 0.155;
        put(p, rng, 0.0, ly, 0.134, (0.6, 0.055, 0.011));
    }
}

pub const PALLET_H: f32 = 0.145;

/// Cardboard boxes in layers up to `max_h`. Returns the top of the load above `z0`.
pub fn box_load(
    p: &mut Parts,
    rng: &mut Rng,
    x: f32,
    y: f32,
    z0: f32,
    yaw: f32,
    max_h: f32,
) -> f32 {
    let sizes = [
        (0.40, 0.30, 0.30),
        (0.60, 0.40, 0.25),
        (0.50, 0.50, 0.40),
        (0.40, 0.40, 0.20),
        (0.30, 0.30, 0.30),
        (0.60, 0.50, 0.35),
        (0.60, 0.33, 0.33),
    ];
    let mut z = z0 + PALLET_H;
    let limit = z0 + max_h;
    let base = [1.0, 0.97, 0.93];
    let mut layer = 0;
    let (mut lo_x, mut lo_y, mut hi_x, mut hi_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    loop {
        let (w, d, h) = sizes[(rng.unit() * sizes.len() as f32) as usize % sizes.len()];
        // Alternate the orientation of the boxes from layer to layer.
        let (w, d) = if layer % 2 == 0 { (w, d) } else { (d, w) };
        if z + h > limit {
            break;
        }
        let nx = ((1.18 / w) as usize).max(1);
        let ny = ((0.98 / d) as usize).max(1);
        // Layers sometimes stop short (a partly built pallet).
        let full = layer == 0 || rng.unit() < 0.85;
        let gap_x = (1.2 - nx as f32 * w) / (nx as f32 + 1.0);
        let gap_y = (1.0 - ny as f32 * d) / (ny as f32 + 1.0);
        let tint = vary(rng, base, 0.07);
        for i in 0..nx {
            for j in 0..ny {
                if !full && rng.unit() < 0.4 {
                    continue;
                }
                let lx = -0.6
                    + gap_x * (i as f32 + 1.0)
                    + w * (i as f32 + 0.5)
                    + rng.range(-0.012, 0.012);
                let ly = -0.5
                    + gap_y * (j as f32 + 1.0)
                    + d * (j as f32 + 0.5)
                    + rng.range(-0.012, 0.012);
                let local_yaw = rng.range(-0.025, 0.025);
                let (dx, dy) = rot2(yaw, lx, ly);
                let k = 1.0 + rng.range(-0.05, 0.05);
                let color = [tint[0] * k, tint[1] * k, tint[2] * k, 1.0];
                let centre = (x + dx, y + dy, z + h / 2.0);
                sbox(
                    &mut p.cardboard,
                    centre,
                    yaw + local_yaw,
                    (w / 2.0, d / 2.0, h / 2.0),
                    0.012,
                    0.5,
                    color,
                );
                // Tape along the top seam, and sometimes a white label on a side.
                let tape = col(0.80, 0.68, 0.46);
                sbox(
                    &mut p.paint,
                    (centre.0, centre.1, z + h + 0.0012),
                    yaw + local_yaw,
                    (0.025, d / 2.0 - 0.004, 0.0012),
                    0.0,
                    1.0,
                    tape,
                );
                if rng.unit() < 0.45 {
                    let (ox, oy) = rot2(yaw + local_yaw, w / 2.0 + 0.0015, rng.range(-0.1, 0.1));
                    sbox(
                        &mut p.label,
                        (centre.0 + ox, centre.1 + oy, z + h * 0.55),
                        yaw + local_yaw,
                        (0.0015, 0.07, 0.05),
                        0.0,
                        1.0,
                        col(0.9, 0.9, 0.88),
                    );
                }
                lo_x = lo_x.min(lx - w / 2.0);
                hi_x = hi_x.max(lx + w / 2.0);
                lo_y = lo_y.min(ly - d / 2.0);
                hi_y = hi_y.max(ly + d / 2.0);
            }
        }
        z += h;
        layer += 1;
        if layer >= 5 {
            break;
        }
    }
    // Shrink wrap on about half of the loads: a faint glossy shell over the stack.
    if layer > 0 && rng.unit() < 0.35 {
        let (cx, cy) = ((lo_x + hi_x) / 2.0, (lo_y + hi_y) / 2.0);
        let (dx, dy) = rot2(yaw, cx, cy);
        let height = z - (z0 + PALLET_H);
        sbox(
            &mut p.wrap,
            (x + dx, y + dy, z0 + PALLET_H + height / 2.0),
            yaw,
            ((hi_x - lo_x) / 2.0 + 0.012, (hi_y - lo_y) / 2.0 + 0.012, height / 2.0 + 0.006),
            0.03,
            1.0,
            col(1.0, 1.0, 1.0),
        );
    }
    z - z0
}

/// Plastic crates, two columns of stacks.
pub fn crate_load(
    p: &mut Parts,
    rng: &mut Rng,
    x: f32,
    y: f32,
    z0: f32,
    yaw: f32,
    max_h: f32,
) -> f32 {
    let palette: [[f32; 3]; 5] = [
        [0.10, 0.28, 0.55],
        [0.55, 0.12, 0.10],
        [0.25, 0.28, 0.30],
        [0.12, 0.40, 0.18],
        [0.80, 0.55, 0.08],
    ];
    let tone = palette[(rng.unit() * 5.0) as usize % 5];
    let (w, d, h) = (0.6, 0.4, 0.28);
    let mut top = PALLET_H;
    for i in 0..2 {
        for j in 0..2 {
            let lx = -0.3 + 0.6 * i as f32;
            let ly = -0.2 + 0.4 * j as f32;
            let mut z = z0 + PALLET_H;
            let count = ((max_h - PALLET_H) / h).floor().max(1.0) as usize;
            let count = (1 + (rng.unit() * count as f32) as usize).min(count);
            for _ in 0..count {
                let (dx, dy) = rot2(yaw, lx, ly);
                let jitter = rng.range(-0.01, 0.01);
                let color = vary(rng, tone, 0.06);
                let c = (x + dx + jitter, y + dy, z + h / 2.0);
                sbox(
                    &mut p.plastic,
                    c,
                    yaw,
                    (w / 2.0 - 0.004, d / 2.0 - 0.004, h / 2.0),
                    0.02,
                    0.5,
                    color,
                );
                // Handle openings on both long sides.
                for side in [-1.0f32, 1.0] {
                    let (ox, oy) = rot2(yaw, 0.0, side * (d / 2.0 - 0.004 + 0.0012));
                    sbox(
                        &mut p.rubber,
                        (c.0 + ox, c.1 + oy, z + h * 0.7),
                        yaw,
                        (0.09, 0.0012, 0.018),
                        0.0,
                        1.0,
                        col(0.03, 0.03, 0.03),
                    );
                }
                z += h;
            }
            top = top.max(z - z0);
        }
    }
    top
}

/// Four 200 litre drums.
pub fn drum_load(p: &mut Parts, rng: &mut Rng, x: f32, y: f32, z0: f32, yaw: f32) -> f32 {
    let palette: [[f32; 3]; 4] =
        [[0.08, 0.22, 0.52], [0.10, 0.10, 0.11], [0.60, 0.10, 0.08], [0.75, 0.72, 0.65]];
    let tone = palette[(rng.unit() * 4.0) as usize % 4];
    for (lx, ly) in [(-0.3, -0.25), (0.3, -0.25), (-0.3, 0.25), (0.3, 0.25)] {
        let (dx, dy) = rot2(yaw, lx, ly);
        let (cx, cy) = (x + dx, y + dy);
        let color = vary(rng, tone, 0.08);
        let base = z0 + PALLET_H;
        p.paint.cylinder(bv(cx, cy, base + 0.44), Vec3::Y, 0.29, 0.88, 20, 1.0, color);
        for rib in [0.2, 0.44, 0.68] {
            p.paint.cylinder(bv(cx, cy, base + rib), Vec3::Y, 0.296, 0.03, 20, 1.0, color);
        }
        p.steel.cylinder(
            bv(cx, cy, base + 0.885),
            Vec3::Y,
            0.26,
            0.012,
            16,
            1.0,
            col(0.35, 0.35, 0.36),
        );
    }
    PALLET_H + 0.9
}

/// A pallet with a load, as one object on the floor or on a beam.
#[allow(clippy::too_many_arguments)] // same flat placement list as the other pallet helpers
pub fn loaded_pallet(
    p: &mut Parts,
    rng: &mut Rng,
    kind: crate::layout::PropKind,
    x: f32,
    y: f32,
    z0: f32,
    yaw: f32,
    max_h: f32,
) {
    use crate::layout::PropKind;
    pallet(p, rng, x, y, z0, yaw);
    match kind {
        PropKind::CratePallet => {
            crate_load(p, rng, x, y, z0, yaw, max_h);
        }
        PropKind::DrumPallet => {
            drum_load(p, rng, x, y, z0, yaw);
        }
        _ => {
            box_load(p, rng, x, y, z0, yaw, max_h);
        }
    }
}

/// One row of racking with its pallets.
pub fn rack_row(p: &mut Parts, row: &RackRow) {
    let mut rng = Rng::new(row.seed);
    let (x0, y0, y1) = (row.rect.x0, row.rect.y0, row.rect.y1);
    let yc = (y0 + y1) / 2.0;
    let blue = col(0.05, 0.18, 0.55);
    let orange = col(0.92, 0.40, 0.05);
    let yellow = col(0.95, 0.75, 0.05);
    let post_y = [y0 + 0.05, y1 - 0.05];
    let bay_w = (row.rect.x1 - row.rect.x0 - 0.09) / row.bays as f32;
    // Frames: two posts joined by horizontal and diagonal braces, at every bay boundary.
    for k in 0..=row.bays {
        let x = x0 + 0.045 + k as f32 * bay_w;
        for py in post_y {
            sbox(
                &mut p.upright,
                (x, py, RACK_HEIGHT / 2.0),
                0.0,
                (0.045, 0.035, RACK_HEIGHT / 2.0),
                0.0,
                1.0,
                blue,
            );
            // Yellow guard at the bottom of the post.
            sbox(&mut p.paint, (x, py, 0.2), 0.0, (0.055, 0.045, 0.2), 0.008, 1.0, yellow);
            sbox(
                &mut p.rubber,
                (x, py, 0.28),
                0.0,
                (0.0565, 0.0465, 0.05),
                0.0,
                1.0,
                col(0.03, 0.03, 0.03),
            );
        }
        // Braces in the plane of the frame (the y-z plane at this x).
        let (ya, yb) = (post_y[0], post_y[1]);
        let mut z = 0.35;
        let mut flip = false;
        while z + 0.8 < RACK_HEIGHT {
            sbox(&mut p.upright, (x, yc, z), 0.0, (0.015, (yb - ya) / 2.0, 0.015), 0.0, 1.0, blue);
            let (from, to) = if flip { (ya, yb) } else { (yb, ya) };
            let a = bv(x, from, z);
            let b = bv(x, to, z + 0.8);
            p.upright.cylinder(
                (a + b) / 2.0,
                (b - a).normalize(),
                0.012,
                (b - a).length(),
                6,
                1.0,
                blue,
            );
            flip = !flip;
            z += 0.8;
        }
    }
    for bay in 0..row.bays {
        let bx0 = x0 + 0.09 + bay as f32 * bay_w;
        let bc = bx0 + bay_w / 2.0 - 0.045;
        for (li, &level) in BEAM_LEVELS.iter().enumerate() {
            let _ = li;
            for by in [y0 + 0.1, y1 - 0.1] {
                sbox(
                    &mut p.beam,
                    (bc, by, level - 0.075),
                    0.0,
                    (bay_w / 2.0 - 0.02, 0.025, 0.075),
                    0.004,
                    1.0,
                    orange,
                );
            }
            // Rack location label on the front beam.
            let front_y = if row.front > 0.0 { y1 - 0.1 } else { y0 + 0.1 };
            let side = if row.front > 0.0 { 1.0 } else { -1.0 };
            sbox(
                &mut p.label,
                (bc, front_y + side * 0.026, level - 0.075),
                0.0,
                (0.1, 0.0008, 0.035),
                0.0,
                1.0,
                col(0.95, 0.95, 0.95),
            );
        }
        // Pallets: two per bay and level, ground level and both beam levels.
        let levels = [0.0, BEAM_LEVELS[0], BEAM_LEVELS[1]];
        for (li, &z0) in levels.iter().enumerate() {
            for slot in 0..2 {
                if rng.unit() > 0.82 {
                    continue;
                }
                let lx = bc + (slot as f32 - 0.5) * 1.3 + rng.range(-0.04, 0.04);
                let ly = yc + rng.range(-0.04, 0.04) + 0.0;
                let max_h = if li == 0 { 1.4 } else { 1.30 };
                let yaw = rng.range(-0.03, 0.03);
                let roll = rng.unit();
                let kind = if roll < 0.62 {
                    crate::layout::PropKind::BoxPallet
                } else if roll < 0.88 || li > 0 {
                    crate::layout::PropKind::CratePallet
                } else {
                    crate::layout::PropKind::DrumPallet
                };
                let z_base = if li == 0 { 0.0 } else { z0 };
                loaded_pallet(p, &mut rng, kind, lx, ly, z_base, yaw, max_h);
            }
        }
    }
}
