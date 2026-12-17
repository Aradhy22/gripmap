//! The FR-1 robot as a detailed model built from code.
//!
//! Self-contained: needs only Bevy and `gripmap_sim`. Build the geometry once per
//! (detail, tyre, payload) and share it between robots; spawn with [`spawn_robot`].
//!
//! Frame: the root sits at the robot centre on the floor, Bevy axes, forward = +X,
//! up = +Y, left = -Z. Inside, a child turns the whole model about X so that the
//! geometry could be written in the robot's own frame (x forward, y left, z up).

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;
use std::sync::Mutex;

use bevy::{light::NotShadowCaster, prelude::*};
use gripmap_sim::{RobotParams, TyreType};

mod body;
mod details;
mod mats;
mod mesh;
mod parts;
mod tex;
mod wheel;

use parts::{Mat, Parts};
pub use wheel::Detail;

pub struct RobotModelPlugin;

impl Plugin for RobotModelPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, (spin_wheels, spin_lidar, light_strip));
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Look {
    Real,
    Ghost,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Status {
    #[default]
    Idle,
    Driving,
    Slipping,
    Overload,
}

/// Written by the viewer every frame on the robot's root entity.
#[derive(Component, Clone, Debug, Default)]
pub struct RobotPose {
    /// Rotation of each wheel in radians, order FL, FR, RL, RR; positive rolls forward.
    pub wheel_angle: [f32; 4],
    pub status: Status,
}

#[derive(Component)]
struct Wheel {
    root: Entity,
    index: usize,
}

#[derive(Component)]
struct LidarHead;

#[derive(Component)]
struct Strip {
    root: Entity,
    material: Handle<StandardMaterial>,
    shown: Status,
}

struct MeshSet {
    statics: Vec<(Mat, Handle<Mesh>)>,
    wheel: Vec<(Mat, Handle<Mesh>)>,
    head: Vec<(Mat, Handle<Mesh>)>,
}

type MaterialSet = std::sync::Arc<HashMap<Mat, Handle<StandardMaterial>>>;

#[derive(Default)]
struct Cache {
    meshes: HashMap<(bool, u8, u8), std::sync::Arc<MeshSet>>,
    materials: HashMap<(bool, u8), MaterialSet>,
    ghost: Option<Handle<StandardMaterial>>,
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

fn tyre_id(k: TyreType) -> u8 {
    TyreType::ALL.iter().position(|t| *t == k).unwrap_or(0) as u8
}

fn payload_class(mass: f32) -> u8 {
    match mass {
        m if m <= 0.0 => 0,
        m if m < 30.0 => 1,
        _ => 2,
    }
}

/// Where the payload sits: the sim's offset, pushed back so that it clears the mast.
fn payload_centre(params: &RobotParams) -> (f32, f32) {
    (params.payload.x.min(-0.07), params.payload.y)
}

/// All geometry of one variant, by material.
struct Built {
    statics: Parts,
    wheel: Parts,
    head: Parts,
}

fn build(detail: Detail, tyre: TyreType, payload_mass: f32, payload_at: (f32, f32)) -> Built {
    let mut statics = Parts::default();
    body::build(&mut statics, detail);
    body::deck(&mut statics, detail);
    let (white, glass) = body::lidar(&mut statics, detail);
    body::camera(&mut statics, detail);
    details::details(&mut statics, detail);
    details::payload(&mut statics, payload_mass, payload_at.0, payload_at.1);
    let w = wheel::wheel(tyre, detail);
    let mut wheel = Parts::default();
    for (m, g) in [
        (Mat::Tread, w.tread),
        (Mat::Side, w.side),
        (Mat::Rim, w.rim),
        (Mat::Inner, w.dark),
        (Mat::Orange, w.mark),
    ] {
        wheel.put(m, &g, Mat4::IDENTITY);
    }
    let mut head = Parts::default();
    head.put(Mat::White, &white, Mat4::IDENTITY);
    head.put(Mat::Glass, &glass, Mat4::IDENTITY);
    Built { statics, wheel, head }
}

fn mesh_set(
    meshes: &mut Assets<Mesh>,
    detail: Detail,
    params: &RobotParams,
) -> std::sync::Arc<MeshSet> {
    let key =
        (detail == Detail::Low, tyre_id(params.tyre.kind), payload_class(params.payload.mass));
    let mut guard = CACHE.lock().unwrap();
    let cache = guard.get_or_insert_with(Cache::default);
    if let Some(set) = cache.meshes.get(&key)
        && set.statics.iter().all(|(_, h)| meshes.contains(h))
    {
        return set.clone();
    }
    let mass = [0.0, 20.0, 40.0][key.2 as usize];
    let built = build(detail, params.tyre.kind, mass, payload_centre(params));
    let add = |parts: Parts, meshes: &mut Assets<Mesh>| -> Vec<(Mat, Handle<Mesh>)> {
        parts
            .map
            .iter()
            .filter(|(_, g)| !g.is_empty())
            .map(|(m, g)| (*m, meshes.add(g.mesh())))
            .collect()
    };
    let set = std::sync::Arc::new(MeshSet {
        statics: add(built.statics, meshes),
        wheel: add(built.wheel, meshes),
        head: add(built.head, meshes),
    });
    cache.meshes.insert(key, set.clone());
    set
}

fn material_set(
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    tyre: TyreType,
) -> std::sync::Arc<HashMap<Mat, Handle<StandardMaterial>>> {
    let key = (false, tyre_id(tyre));
    let mut guard = CACHE.lock().unwrap();
    let cache = guard.get_or_insert_with(Cache::default);
    if let Some(set) = cache.materials.get(&key)
        && set.values().all(|h| materials.contains(h))
    {
        return set.clone();
    }
    let set = std::sync::Arc::new(mats::real(images, materials, tyre));
    cache.materials.insert(key, set.clone());
    set
}

fn ghost_handle(materials: &mut Assets<StandardMaterial>) -> Handle<StandardMaterial> {
    let mut guard = CACHE.lock().unwrap();
    let cache = guard.get_or_insert_with(Cache::default);
    if let Some(h) = &cache.ghost
        && materials.contains(h)
    {
        return h.clone();
    }
    let h = materials.add(mats::ghost_material());
    cache.ghost = Some(h.clone());
    h
}

/// Spawn one robot at full detail.
pub fn spawn_robot(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
    params: &RobotParams,
    look: Look,
) -> Entity {
    spawn_robot_lod(commands, meshes, materials, images, params, look, Detail::High)
}

/// Spawn one robot at the given level of detail (`Detail::Low` is below 8k triangles).
pub fn spawn_robot_lod(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
    params: &RobotParams,
    look: Look,
    detail: Detail,
) -> Entity {
    let set = mesh_set(meshes, detail, params);
    let ghost = look == Look::Ghost;
    let real = (!ghost).then(|| material_set(images, materials, params.tyre.kind));
    let ghost_mat = ghost.then(|| ghost_handle(materials));
    let pick = |m: Mat| -> Option<Handle<StandardMaterial>> {
        if ghost {
            m.in_ghost().then(|| ghost_mat.clone().unwrap())
        } else {
            let r = real.as_ref().unwrap();
            r.get(&m).cloned()
        }
    };
    let root =
        commands.spawn((Transform::default(), Visibility::default(), RobotPose::default())).id();
    let frame = commands
        .spawn((
            Transform::from_rotation(Quat::from_rotation_x(-FRAC_PI_2)),
            Visibility::default(),
            ChildOf(root),
        ))
        .id();
    let part = |commands: &mut Commands, parent: Entity, m: Mat, h: &Handle<Mesh>, t: Transform| {
        let Some(mat) = pick(m) else { return };
        let mut e = commands.spawn((Mesh3d(h.clone()), MeshMaterial3d(mat), t, ChildOf(parent)));
        if ghost {
            e.insert(NotShadowCaster);
        }
    };
    for (m, h) in &set.statics {
        if *m == Mat::Strip && !ghost {
            // Own material, so that the light strip can change colour per robot.
            let material = materials.add(mats::strip_material(Status::Idle));
            commands.spawn((
                Mesh3d(h.clone()),
                MeshMaterial3d(material.clone()),
                Transform::default(),
                Strip { root, material, shown: Status::Idle },
                ChildOf(frame),
            ));
        } else {
            part(commands, frame, *m, h, Transform::default());
        }
    }
    let head = commands
        .spawn((
            LidarHead,
            Transform::from_xyz(body::MAST_X, 0.0, 0.0),
            Visibility::default(),
            ChildOf(frame),
        ))
        .id();
    for (m, h) in &set.head {
        part(commands, head, *m, h, Transform::default());
    }
    let s = params.wheel_radius / 0.10;
    for i in 0..4 {
        let sx = if i < 2 { 1.0 } else { -1.0 };
        let left = i % 2 == 0;
        let sy = if left { 1.0 } else { -1.0 };
        let wheel = commands
            .spawn((
                Wheel { root, index: i },
                Transform::from_xyz(
                    sx * params.half_wheelbase,
                    sy * params.half_track,
                    params.wheel_radius,
                ),
                Visibility::default(),
                ChildOf(frame),
            ))
            .id();
        // The wheel geometry points its outer face along +z; turn it outwards.
        let turn = Quat::from_rotation_x(if left { -FRAC_PI_2 } else { FRAC_PI_2 });
        for (m, h) in &set.wheel {
            part(commands, wheel, *m, h, Transform::from_rotation(turn).with_scale(Vec3::splat(s)));
        }
    }
    root
}

fn spin_wheels(poses: Query<&RobotPose>, mut wheels: Query<(&Wheel, &mut Transform)>) {
    for (w, mut t) in &mut wheels {
        if let Ok(pose) = poses.get(w.root) {
            t.rotation = Quat::from_rotation_y(pose.wheel_angle[w.index]);
        }
    }
}

fn spin_lidar(time: Res<Time>, mut heads: Query<(Entity, &mut Transform), With<LidarHead>>) {
    for (entity, mut t) in &mut heads {
        // Every head starts at its own angle, so that a fleet does not turn in step.
        let phase = (entity.index_u32() % 97) as f32 * 0.37;
        t.rotation =
            Quat::from_rotation_z(time.elapsed_secs() * 6.0 * std::f32::consts::PI + phase);
    }
}

fn light_strip(
    poses: Query<&RobotPose>,
    mut strips: Query<&mut Strip>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for mut s in &mut strips {
        let Ok(pose) = poses.get(s.root) else { continue };
        if pose.status != s.shown {
            s.shown = pose.status;
            if let Some(mut m) = materials.get_mut(&s.material) {
                *m = mats::strip_material(pose.status);
            }
        }
    }
}
