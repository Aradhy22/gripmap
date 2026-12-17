//! Puts the FR-1 models into the scene: every robot of the world, and the ghost in single
//! mode. Each model has its own tyres, payload, light strip and turning wheels; meshes and
//! materials are shared by all robots with the same tyre and payload class.
//!
//! A robot that slips also gets an amber (or, overloaded, red) halo on the floor, so that
//! sliding reads at a glance from any camera.

use bevy::{light::NotShadowCaster, prelude::*};
use gripmap_sim::TyreType;

use crate::robot_model::{Look, RobotPose, Status, spawn_robot};
use crate::sim::Sim;

/// The ghost stays hidden while it overlaps the robot: gap in metres and in radians.
const GHOST_GAP: f32 = 0.10;
const GHOST_TURN: f32 = 0.10;
/// How long the light strip keeps showing a warning, so that it does not flicker.
const HOLD_SECONDS: f32 = 0.4;

pub struct RobotsPlugin;

impl Plugin for RobotsPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, make_halo_assets)
            .add_systems(Update, (spawn_models, place_robots, show_ghost, show_halos).chain());
    }
}

#[derive(Component, Clone, Copy, PartialEq)]
pub enum Body {
    /// The robot with this index in the world.
    Real(usize),
    Ghost,
}

/// Floor halo of a slipping robot.
#[derive(Component)]
struct Halo;

#[derive(Resource)]
struct HaloAssets {
    mesh: Handle<Mesh>,
    amber: Handle<StandardMaterial>,
    red: Handle<StandardMaterial>,
}

fn make_halo_assets(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let glow = |r: f32, g: f32, b: f32| StandardMaterial {
        base_color: Color::srgba(r, g, b, 0.55),
        emissive: LinearRgba::rgb(r, g, b) * 40.0,
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        ..default()
    };
    commands.insert_resource(HaloAssets {
        mesh: meshes.add(Annulus::new(0.52, 0.64).mesh().resolution(48)),
        amber: materials.add(glow(1.0, 0.80, 0.10)),
        red: materials.add(glow(1.0, 0.16, 0.10)),
    });
}

/// Tyre and payload of every robot, and whether there is a ghost.
type ModelKey = (Vec<(TyreType, f32)>, bool);

/// Spawn all models, and again whenever the robots change (tyre or payload keys, a rebuilt world).
#[allow(clippy::too_many_arguments)] // a Bevy system: every argument is a resource
fn spawn_models(
    mut commands: Commands,
    sim: Res<Sim>,
    old: Query<Entity, With<Body>>,
    halo: Res<HaloAssets>,
    mut shown: Local<Option<ModelKey>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let key: Vec<(TyreType, f32)> =
        sim.world.robots().iter().map(|r| (r.params.tyre.kind, r.params.payload.mass)).collect();
    let want = (key, sim.ghost.is_some());
    if shown.as_ref() == Some(&want) {
        return;
    }
    for entity in &old {
        commands.entity(entity).despawn();
    }
    for (i, robot) in sim.world.robots().iter().enumerate() {
        let root = spawn_robot(
            &mut commands,
            &mut meshes,
            &mut materials,
            &mut images,
            &robot.params,
            Look::Real,
        );
        commands.entity(root).insert(Body::Real(i));
        commands.spawn((
            Halo,
            Mesh3d(halo.mesh.clone()),
            MeshMaterial3d(halo.amber.clone()),
            Transform::from_xyz(0.0, 0.012, 0.0)
                .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
            Visibility::Hidden,
            NotShadowCaster,
            ChildOf(root),
        ));
    }
    if let Some(ghost) = &sim.ghost {
        let root = spawn_robot(
            &mut commands,
            &mut meshes,
            &mut materials,
            &mut images,
            &ghost.robot.params,
            Look::Ghost,
        );
        commands.entity(root).insert(Body::Ghost);
    }
    *shown = Some(want);
}

pub fn place_robots(
    sim: Res<Sim>,
    fixed: Res<Time<Fixed>>,
    mut warning: Local<Vec<(f32, Status)>>,
    mut bodies: Query<(&Body, &mut Transform, &mut RobotPose)>,
) {
    let alpha = fixed.overstep_fraction();
    if warning.len() != sim.robot_count() {
        *warning = vec![(-10.0, Status::Idle); sim.robot_count()];
    }
    for (body, mut transform, mut pose) in &mut bodies {
        match body {
            Body::Real(i) => {
                let now = sim.status(*i);
                if matches!(now, Status::Overload | Status::Slipping) {
                    warning[*i] = (sim.time, now);
                }
                let (at, shown) = warning[*i];
                let held = (0.0..HOLD_SECONDS).contains(&(sim.time - at));
                *transform = sim.transform(*i, alpha);
                pose.wheel_angle = sim.wheel_angle[*i];
                pose.status = if held { shown } else { now };
            }
            Body::Ghost => {
                let Some(ghost) = &sim.ghost else { continue };
                *transform = ghost.transform(alpha);
                pose.wheel_angle = ghost.wheel_angle;
                pose.status = Status::Idle;
            }
        }
    }
}

fn show_ghost(sim: Res<Sim>, mut bodies: Query<(&Body, &mut Visibility)>) {
    let turn = sim
        .ghost
        .as_ref()
        .map_or(0.0, |g| gripmap_sim::robot::wrap_angle(sim.robot().yaw - g.robot.yaw).abs());
    let apart = sim.ghost_gap() > GHOST_GAP || turn > GHOST_TURN;
    for (body, mut visibility) in &mut bodies {
        if *body == Body::Ghost {
            let wanted = if apart { Visibility::Inherited } else { Visibility::Hidden };
            visibility.set_if_neq(wanted);
        }
    }
}

/// Film mode without panels: the slip ring on the floor is a graphic and stays out of the picture.
#[derive(Resource)]
pub struct HideHalos;

fn show_halos(
    hide: Option<Res<HideHalos>>,
    assets: Res<HaloAssets>,
    poses: Query<&RobotPose>,
    mut halos: Query<
        (&ChildOf, &mut Visibility, &mut MeshMaterial3d<StandardMaterial>),
        With<Halo>,
    >,
) {
    for (parent, mut visibility, mut material) in &mut halos {
        let status = poses.get(parent.parent()).map_or(Status::Idle, |p| p.status);
        let (show, handle) = match status {
            _ if hide.is_some() => (false, &assets.amber),
            Status::Slipping => (true, &assets.amber),
            Status::Overload => (true, &assets.red),
            _ => (false, &assets.amber),
        };
        visibility.set_if_neq(if show { Visibility::Inherited } else { Visibility::Hidden });
        if show && material.0 != *handle {
            material.0 = handle.clone();
        }
    }
}
