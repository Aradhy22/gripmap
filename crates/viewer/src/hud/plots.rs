//! The drawn parts: wheel view, history graphs and hall map.

use bevy::prelude::*;

use super::canvas::*;
use super::data::*;
use crate::layout::{HALL, Layout};
use crate::robot_model::Status;
use crate::sim::{FLASH_SECONDS, SKID, SLIP_MARK_SECONDS, Sim};

/// Wheel colour from slip speed: green below half the skid limit, amber at it, red at twice.
pub fn slip_color(slip: f32) -> Rgba {
    let green = rgb(0.30, 0.78, 0.46);
    let amber = rgb(1.0, 0.76, 0.22);
    let red = rgb(1.0, 0.30, 0.26);
    let t = slip / SKID;
    if t < 1.0 { mix(green, amber, (t - 0.5) * 2.0) } else { mix(amber, red, t - 1.0) }
}

/// Top view of the robot: wheels coloured by slip, arrows for tyre force. Front is up.
pub fn wheels(canvas: &mut Canvas, size: Vec2, snap: &Snap) {
    let c = size / 2.0;
    canvas.obox(c, Vec2::new(27.0, 55.0), 0.0, 9.0, [1.0, 1.0, 1.0, 0.30]);
    canvas.obox(c, Vec2::new(26.0, 54.0), 0.0, 8.0, rgb(0.14, 0.16, 0.20));
    // Front marker.
    let front = Vec2::new(c.x, c.y - 44.0);
    canvas.convex(
        &[front, front + Vec2::new(-9.0, 11.0), front + Vec2::new(9.0, 11.0)],
        [1.0, 1.0, 1.0, 0.35],
    );
    let spots = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)];
    for (i, (sx, sy)) in spots.into_iter().enumerate() {
        let w = &snap.wheels[i];
        let at = c + Vec2::new(sx * 38.0, sy * 38.0);
        canvas.obox(at, Vec2::new(8.0, 16.0), 0.0, 3.0, [0.0, 0.0, 0.0, 0.6]);
        canvas.obox(at, Vec2::new(7.0, 15.0), 0.0, 3.0, slip_color(w.slip));
        // Force on the robot: forward is up, left is screen left.
        let mut v = Vec2::new(-w.force.y, -w.force.x) * 1.0;
        if v.length() > 32.0 {
            v = v.normalize() * 32.0;
        }
        let room = Vec2::new(
            if v.x < 0.0 { at.x - 4.0 } else { size.x - 4.0 - at.x },
            if v.y < 0.0 { at.y - 4.0 } else { size.y - 4.0 - at.y },
        );
        if v.x.abs() > room.x {
            v *= room.x / v.x.abs();
        }
        if v.y.abs() > room.y {
            v *= room.y / v.y.abs();
        }
        canvas.arrow(at, at + v, 4.0, 9.0, [0.0, 0.0, 0.0, 0.55]);
        canvas.arrow(at, at + v, 2.0, 7.0, rgb(0.96, 0.97, 1.0));
    }
}

/// A time series over the last 10 s, with one dashed limit line.
pub fn graph(canvas: &mut Canvas, size: Vec2, series: &[f32], top: f32, limit: f32, line: Rgba) {
    canvas.rrect(Vec2::ZERO, size, 4.0, [1.0, 1.0, 1.0, 0.06]);
    let y_of = |v: f32| size.y - 3.0 - (v / top).clamp(0.0, 1.0) * (size.y - 6.0);
    let step = size.x / (SAMPLES - 1) as f32;
    let first = SAMPLES - series.len();
    let points: Vec<Vec2> = series
        .iter()
        .enumerate()
        .map(|(i, v)| Vec2::new((first + i) as f32 * step, y_of(*v)))
        .collect();
    for p in &points {
        canvas.rect(
            Vec2::new(p.x - step / 2.0, p.y),
            Vec2::new(step, size.y - p.y),
            with_alpha(line, 0.18),
        );
    }
    let y = y_of(limit);
    canvas.dashed(Vec2::new(0.0, y), Vec2::new(size.x, y), 1.0, 3.0, [1.0, 1.0, 1.0, 0.5]);
    canvas.polyline(&points, 1.6, line);
}

const RAMP: [(f32, [f32; 3]); 5] = [
    (0.0, [0.10, 0.06, 0.22]),
    (0.3, [0.45, 0.13, 0.42]),
    (0.55, [0.85, 0.32, 0.30]),
    (0.8, [0.98, 0.65, 0.35]),
    (1.0, [0.99, 0.92, 0.62]),
];

/// Grip colour: dark purple (slippery) to pale yellow (grippy).
pub fn grip_color(mu: f32) -> Rgba {
    let mu = mu.clamp(0.0, 1.0);
    for pair in RAMP.windows(2) {
        let ((a, ca), (b, cb)) = (pair[0], pair[1]);
        if mu <= b {
            return mix(rgb(ca[0], ca[1], ca[2]), rgb(cb[0], cb[1], cb[2]), (mu - a) / (b - a));
        }
    }
    rgb(0.99, 0.92, 0.62)
}

pub fn ramp(canvas: &mut Canvas, size: Vec2) {
    for k in 0..size.x as i32 {
        canvas.rect(
            Vec2::new(k as f32, 0.0),
            Vec2::new(1.0, size.y),
            grip_color(k as f32 / (size.x - 1.0)),
        );
    }
}

/// The map's background, redrawn once a second.
#[derive(Resource, Default)]
pub struct MapCache {
    background: Option<Canvas>,
    key: (u32, u32, u32, u32, usize),
}

/// World metres to canvas pixels: a margin of 4 px, +x right, +y up.
struct View {
    scale: f32,
    centre: Vec2,
}

impl View {
    fn new(size: Vec2) -> Self {
        let scale = ((size.x - 8.0) / HALL.0).min((size.y - 8.0) / HALL.1);
        Self { scale, centre: size / 2.0 }
    }

    fn at(&self, x: f32, y: f32) -> Vec2 {
        self.centre + Vec2::new(x, -y) * self.scale
    }
}

/// Layer 1: grip as the selected robot's tyres find it on the true floor, in 2 px blocks.
///
/// This is the layer that the shared grip map of phase 5 replaces or overlays: a function
/// of (canvas, view) that paints the estimated grip per place. Everything drawn after it
/// (hall structure, marks, robots) stays as it is.
fn grip_layer(canvas: &mut Canvas, view: &View, sim: &Sim) {
    let s = canvas.scale;
    let (w, h) = (canvas.width as i32, canvas.height as i32);
    let tyre = &sim.robot().params.tyre;
    let top_left = view.at(-HALL.0 / 2.0, HALL.1 / 2.0) * s;
    let bottom_right = view.at(HALL.0 / 2.0, -HALL.1 / 2.0) * s;
    let block = 2;
    let mut y = top_left.y.floor() as i32;
    while y < bottom_right.y.ceil() as i32 {
        let mut x = top_left.x.floor() as i32;
        while x < bottom_right.x.ceil() as i32 {
            let world_x = ((x as f32 + 1.0) / s - view.centre.x) / view.scale;
            let world_y = -((y as f32 + 1.0) / s - view.centre.y) / view.scale;
            let contact = sim.floor().contact(world_x, world_y, sim.floor_time());
            let c = mix(grip_color(tyre.grip(&contact)), rgb(0.05, 0.06, 0.08), 0.4);
            for dy in 0..block {
                for dx in 0..block {
                    let (px, py) = (x + dx, y + dy);
                    if px >= 0 && py >= 0 && px < w && py < h {
                        let i = ((py * w + px) * 4) as usize;
                        for k in 0..3 {
                            canvas.data[i + k] = (c[k] * 255.0 + 0.5) as u8;
                        }
                        canvas.data[i + 3] = 255;
                    }
                }
            }
            x += block;
        }
        y += block;
    }
}

/// Layer 2: racks, solids and the outline of the hall.
fn hall_layer(canvas: &mut Canvas, view: &View, layout: &Layout) {
    let rect = |canvas: &mut Canvas, r: &crate::layout::Rect, color: Rgba| {
        let (a, b) = (view.at(r.x0, r.y1), view.at(r.x1, r.y0));
        canvas.rect(a, b - a, color);
    };
    for row in &layout.racks {
        rect(canvas, &row.rect, rgb(0.16, 0.24, 0.40));
    }
    for solid in &layout.solids {
        rect(canvas, &solid.rect, rgb(0.20, 0.22, 0.27));
    }
    let (a, b) = (view.at(-HALL.0 / 2.0, HALL.1 / 2.0), view.at(HALL.0 / 2.0, -HALL.1 / 2.0));
    for (p, q) in [
        (a, Vec2::new(b.x, a.y)),
        (Vec2::new(b.x, a.y), b),
        (b, Vec2::new(a.x, b.y)),
        (Vec2::new(a.x, b.y), a),
    ] {
        canvas.line(p, q, 1.5, [1.0, 1.0, 1.0, 0.7]);
    }
}

fn trail(
    canvas: &mut Canvas,
    view: &View,
    path: &std::collections::VecDeque<Vec3>,
    width: f32,
    color: Rgba,
) {
    let every = path.len().div_ceil(300).max(1);
    let points: Vec<Vec2> = path.iter().step_by(every).map(|p| view.at(p.x, -p.z)).collect();
    canvas.polyline(&points, width, color);
}

fn circle(canvas: &mut Canvas, at: Vec2, radius: f32, width: f32, color: Rgba) {
    let points: Vec<Vec2> = (0..=20)
        .map(|k| {
            let a = k as f32 / 20.0 * std::f32::consts::TAU;
            at + Vec2::new(a.cos(), a.sin()) * radius
        })
        .collect();
    canvas.polyline(&points, width, color);
}

/// The marker colour of a robot by what it is doing. Slipping and overload are the colours
/// that matter; the rest stays quiet.
fn status_color(status: Status) -> Rgba {
    match status {
        Status::Slipping => rgb(1.0, 0.76, 0.22),
        Status::Overload => rgb(1.0, 0.30, 0.26),
        Status::Driving => rgb(0.86, 0.92, 1.0),
        Status::Idle => rgb(0.52, 0.58, 0.68),
    }
}

/// The map: cached grip and hall layers, then (in this order) where robots slipped, the
/// selected robot's route, every robot, and contact flashes.
pub fn map(canvas: &mut Canvas, size: Vec2, sim: &Sim, layout: &Layout, cache: &mut MapCache) {
    let key = (canvas.width, canvas.height, sim.epoch, sim.floor_time() as u32, sim.selected);
    if cache.key != key || cache.background.is_none() {
        let mut bg = Canvas::new(size, canvas.scale);
        let view = View::new(size);
        grip_layer(&mut bg, &view, sim);
        hall_layer(&mut bg, &view, layout);
        cache.background = Some(bg);
        cache.key = key;
    }
    if let Some(bg) = &cache.background {
        canvas.data.copy_from_slice(&bg.data);
    }
    let view = View::new(size);
    let fleet = sim.is_fleet();

    if fleet {
        // Where robots slipped: dots that fade over SLIP_MARK_SECONDS, a ring where it began.
        for m in &sim.slip_marks {
            let age = sim.time - m.time;
            if age > SLIP_MARK_SECONDS {
                continue;
            }
            let fade = 1.0 - age / SLIP_MARK_SECONDS;
            let at = view.at(m.x, m.y);
            canvas.rect(at - Vec2::splat(1.6), Vec2::splat(3.2), [0.0, 0.0, 0.0, 0.5 * fade]);
            canvas.rect(
                at - Vec2::splat(1.2),
                Vec2::splat(2.4),
                with_alpha(rgb(1.0, 0.76, 0.22), 0.25 + 0.75 * fade),
            );
            if m.start {
                circle(canvas, at, 4.5, 1.2, with_alpha(rgb(1.0, 0.76, 0.22), 0.3 + 0.7 * fade));
            }
        }
        if let Some(traffic) = &sim.traffic {
            let route = traffic.route(sim.selected);
            let points: Vec<Vec2> = route.iter().map(|p| view.at(p.0, p.1)).collect();
            canvas.polyline(&points, 1.2, [1.0, 0.55, 0.12, 0.8]);
            let g = view.at(traffic.goal(sim.selected).0, traffic.goal(sim.selected).1);
            circle(canvas, g, 4.0, 1.4, rgb(1.0, 0.55, 0.12));
            canvas.rect(g - Vec2::splat(1.0), Vec2::splat(2.0), rgb(1.0, 0.55, 0.12));
        }
    } else {
        trail(canvas, &view, &sim.ghost_path, 1.4, [1.0, 1.0, 1.0, 0.75]);
        trail(canvas, &view, &sim.path, 2.0, rgb(1.0, 0.55, 0.12));
    }

    let marker =
        |canvas: &mut Canvas, robot: &gripmap_sim::Robot, fill: Rgba, ring: bool, big: f32| {
            let at = view.at(robot.x, robot.y);
            let half = (Vec2::new(0.38, 0.30) * view.scale * big).max(Vec2::new(3.6, 2.8));
            let half = if fleet { half } else { half.max(Vec2::new(6.0, 4.5)) };
            let yaw = -robot.yaw;
            if ring {
                canvas.obox(at, half + Vec2::splat(1.5), yaw, 2.5, fill);
                canvas.obox(at, half - Vec2::splat(0.5), yaw, 1.5, rgb(0.05, 0.06, 0.08));
            } else {
                canvas.obox(at, half + Vec2::splat(1.0), yaw, 2.5, [0.0, 0.0, 0.0, 0.7]);
                canvas.obox(at, half, yaw, 2.0, fill);
            }
            let dir = Vec2::new(robot.yaw.cos(), -robot.yaw.sin());
            let tip = at + dir * (half.x + 3.0);
            let base = at + dir * (half.x - 1.0);
            canvas.convex(&[tip, base + dir.perp() * 2.8, base - dir.perp() * 2.8], fill);
        };
    if let Some(ghost) = &sim.ghost
        && sim.ghost_gap() > 0.1
    {
        marker(canvas, &ghost.robot, [1.0, 1.0, 1.0, 1.0], true, 1.0);
    }
    if fleet {
        for i in 0..sim.robot_count() {
            if i != sim.selected {
                marker(canvas, sim.world.robot(i), status_color(sim.status(i)), false, 1.2);
            }
        }
        let r = sim.robot();
        let at = view.at(r.x, r.y);
        circle(canvas, at, 8.5, 1.6, rgb(1.0, 0.55, 0.12));
        marker(canvas, r, status_color(sim.status(sim.selected)), false, 1.2);
        // Contacts of the last seconds: a short flash that grows and fades.
        for e in &sim.hit_events {
            let age = sim.time - e.time;
            if !(0.0..FLASH_SECONDS).contains(&age) {
                continue;
            }
            let t = age / FLASH_SECONDS;
            let at = view.at(e.x, e.y);
            let colour = with_alpha(rgb(1.0, 0.30, 0.26), 1.0 - t);
            circle(canvas, at, 4.0 + 9.0 * t.sqrt(), 2.0, colour);
            canvas.rect(at - Vec2::splat(1.5), Vec2::splat(3.0), colour);
        }
    } else {
        marker(canvas, sim.robot(), rgb(1.0, 0.55, 0.12), false, 1.0);
    }
    let _ = SKID;
}
