//! Soft contact shadows for the robot and the person: a dark gradient just above the floor,
//! so that nothing floats (the lamps are point lights without shadows).

use bevy::{
    asset::RenderAssetUsages,
    light::NotShadowCaster,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

use crate::robots::Body;

/// Handles of a gradient quad.
#[derive(Clone)]
pub struct Blob {
    pub mesh: Handle<Mesh>,
    pub material: Handle<StandardMaterial>,
}

/// A rounded dark patch of half sizes `hx`, `hz` (m); `power` 2 is an ellipse, higher is
/// squarer; `strength` the darkest alpha.
pub fn make(
    images: &mut Assets<Image>,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    (hx, hz): (f32, f32),
    power: f32,
    strength: f32,
) -> Blob {
    const N: u32 = 64;
    let mut data = Vec::with_capacity((N * N * 4) as usize);
    for j in 0..N {
        for i in 0..N {
            let x = 2.0 * (i as f32 + 0.5) / N as f32 - 1.0;
            let y = 2.0 * (j as f32 + 0.5) / N as f32 - 1.0;
            let r = (x.abs().powf(power) + y.abs().powf(power)).powf(1.0 / power);
            let t = ((r - 0.25) / 0.75).clamp(0.0, 1.0);
            let falloff = 1.0 - t * t * (3.0 - 2.0 * t);
            data.extend_from_slice(&[0, 0, 0, (255.0 * strength * falloff) as u8]);
        }
    }
    let image = Image::new(
        Extent3d { width: N, height: N, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    Blob {
        mesh: meshes.add(Plane3d::new(Vec3::Y, Vec2::new(hx, hz))),
        material: materials.add(StandardMaterial {
            base_color: Color::BLACK,
            base_color_texture: Some(images.add(image)),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..default()
        }),
    }
}

pub fn spawn(commands: &mut Commands, blob: &Blob, parent: Entity) {
    commands.spawn((
        Mesh3d(blob.mesh.clone()),
        MeshMaterial3d(blob.material.clone()),
        Transform::from_xyz(0.0, 0.007, 0.0),
        NotShadowCaster,
        ChildOf(parent),
    ));
}

/// Put a shadow under every robot as it appears.
pub fn robot_shadows(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    bodies: Query<(Entity, &Body), Added<Body>>,
    mut blob: Local<Option<Blob>>,
) {
    for (entity, body) in &bodies {
        if matches!(body, Body::Ghost) {
            continue;
        }
        let b = blob.get_or_insert_with(|| {
            make(&mut images, &mut meshes, &mut materials, (0.72, 0.52), 3.0, 0.62)
        });
        spawn(&mut commands, b, entity);
    }
}
