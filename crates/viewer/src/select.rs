//! Selecting a robot: click, the ring on the floor and the route with its goal.

use std::f32::consts::FRAC_PI_2;

use bevy::{light::NotShadowCaster, prelude::*, window::PrimaryWindow};

use crate::look::MainCamera;
use crate::robots::Body;
use crate::sim::{Sim, on_floor};

/// A click that moves less than this many logical pixels, and is shorter than this many
/// seconds, selects. Anything else is a drag of the orbit camera.
const CLICK_MOVE: f32 = 6.0;
const CLICK_TIME: f32 = 0.6;

pub struct SelectPlugin {
    /// Mouse and keys select only in interactive runs.
    pub interactive: bool,
}

impl Plugin for SelectPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, spawn_ring).add_systems(Update, (move_ring, draw_route));
        if self.interactive {
            app.add_systems(Update, pick_robot.before(crate::robots::place_robots));
        }
    }
}

#[derive(Component)]
struct SelectRing;

fn spawn_ring(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        SelectRing,
        Mesh3d(meshes.add(Annulus::new(0.74, 0.77).mesh().resolution(64))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgba(1.0, 0.62, 0.2, 0.95),
            emissive: LinearRgba::rgb(1.0, 0.45, 0.08) * 30.0,
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..default()
        })),
        Transform::default(),
        Visibility::Hidden,
        NotShadowCaster,
    ));
}

fn move_ring(
    sim: Res<Sim>,
    fixed: Res<Time<Fixed>>,
    mut ring: Single<(&mut Transform, &mut Visibility), With<SelectRing>>,
) {
    let (transform, visibility) = &mut *ring;
    let show = sim.is_fleet();
    visibility.set_if_neq(if show { Visibility::Inherited } else { Visibility::Hidden });
    if !show {
        return;
    }
    let at = sim.transform(sim.selected, fixed.overstep_fraction());
    transform.translation = at.translation + Vec3::Y * 0.015;
    transform.rotation = at.rotation * Quat::from_rotation_x(-FRAC_PI_2);
}

/// The selected robot's route as a faint line, from where it is, with a marker at the goal.
fn draw_route(sim: Res<Sim>, mut gizmos: Gizmos) {
    let Some(traffic) = &sim.traffic else { return };
    let i = sim.selected;
    let route = traffic.route(i);
    let robot = sim.robot();
    let line = Color::srgba(1.0, 0.7, 0.35, 0.45);
    if route.len() >= 2 {
        let nearest = route
            .iter()
            .enumerate()
            .min_by(|a, b| {
                let d = |p: &(f32, f32)| (p.0 - robot.x).hypot(p.1 - robot.y);
                d(a.1).total_cmp(&d(b.1))
            })
            .map_or(0, |(k, _)| k);
        let ahead = route[nearest..].iter().map(|p| on_floor(p.0, p.1, 0.02));
        gizmos.linestrip(std::iter::once(on_floor(robot.x, robot.y, 0.02)).chain(ahead), line);
    }
    let (gx, gy) = traffic.goal(i);
    let goal = on_floor(gx, gy, 0.02);
    let flat = Isometry3d::new(goal, Quat::from_rotation_x(FRAC_PI_2));
    let marker = Color::srgba(1.0, 0.6, 0.2, 0.9);
    gizmos.circle(flat, 0.32, marker);
    gizmos.circle(flat, 0.12, marker);
    for (dx, dz) in [(0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5)] {
        gizmos.line(
            goal + Vec3::new(dx * 0.7, 0.0, dz * 0.7),
            goal + Vec3::new(dx, 0.0, dz),
            marker,
        );
    }
}

/// Click on a robot to select it. A press and release at nearly the same place, within a
/// short time, is a click; a drag belongs to the orbit camera.
fn pick_robot(
    mouse: Res<ButtonInput<MouseButton>>,
    time: Res<Time<Real>>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<MainCamera>>,
    bodies: Query<(&Body, &Transform)>,
    mut sim: ResMut<Sim>,
    mut press: Local<Option<(Vec2, f32)>>,
) {
    let Some(cursor) = window.cursor_position() else { return };
    let now = time.elapsed_secs();
    if mouse.just_pressed(MouseButton::Left) {
        *press = Some((cursor, now));
    }
    if !mouse.just_released(MouseButton::Left) {
        return;
    }
    let Some((at, when)) = press.take() else { return };
    if at.distance(cursor) > CLICK_MOVE || now - when > CLICK_TIME || !sim.is_fleet() {
        return;
    }
    let (camera, gt) = *camera;
    let right = gt.right().as_vec3();
    let mut best: Option<(f32, usize)> = None;
    for (body, t) in &bodies {
        let Body::Real(i) = body else { continue };
        let centre = t.translation + Vec3::Y * 0.25;
        let (Ok(p), Ok(edge)) = (
            camera.world_to_viewport(gt, centre),
            camera.world_to_viewport(gt, centre + right * 0.5),
        ) else {
            continue;
        };
        let radius = p.distance(edge).max(14.0);
        let d = p.distance(cursor);
        if d < radius && best.is_none_or(|(b, _)| d < b) {
            best = Some((d, *i));
        }
    }
    if let Some((_, i)) = best {
        sim.select(i);
    }
}
