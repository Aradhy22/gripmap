//! The shared floor map as a layer on the floor (key L): per 0.25 m cell the colour is what the
//! driver's map believes (blue: dry, amber to red: slippery) and the opacity how much is known,
//! so places nobody has reported are clear and fading reports fade out. It reads the driver's
//! own map ([`gripmap_task::shared_map`]), which is made from reports only, and never the true floor.

use bevy::{
    asset::RenderAssetUsages,
    light::NotShadowCaster,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use gripmap_task::shared_map::CELL;

use crate::sim::Sim;

/// Height above the floor, m (above the rubber marks and the markings).
const LEVEL: f32 = 0.017;
/// How often the picture is made again, simulated seconds.
const EVERY: f32 = 0.1;
/// Darkest alpha of a fully known cell.
const OPACITY: f32 = 0.62;

pub struct MapLayerPlugin {
    /// Key L switches the layer.
    pub interactive: bool,
    /// Whether it is on at the start.
    pub on: bool,
}

/// Whether the layer is shown.
#[derive(Resource)]
pub struct MapLayer {
    pub on: bool,
}

#[derive(Component)]
struct MapPlane {
    image: Handle<Image>,
    size: (i32, i32),
}

impl Plugin for MapLayerPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(MapLayer { on: self.on }).add_systems(Update, update_layer);
        if self.interactive {
            app.add_systems(Update, toggle.before(update_layer));
        }
    }
}

fn toggle(keys: Res<ButtonInput<KeyCode>>, mut layer: ResMut<MapLayer>) {
    if keys.just_pressed(KeyCode::KeyL) {
        layer.on = !layer.on;
    }
}

/// Colour of a belief: probability of slippery floor and how much is known.
fn colour(p: f32, known: f32) -> [u8; 4] {
    let dry = [0.12, 0.55, 0.85];
    let wet = [1.0, 0.42, 0.06];
    let t = p.clamp(0.0, 1.0);
    let c: Vec<u8> = (0..3).map(|k| (255.0 * (dry[k] + (wet[k] - dry[k]) * t)) as u8).collect();
    let a = (255.0 * OPACITY * known.clamp(0.0, 1.0).powf(0.8)) as u8;
    [c[0], c[1], c[2], a]
}

#[allow(clippy::too_many_arguments)]
fn update_layer(
    mut commands: Commands,
    layer: Res<MapLayer>,
    sim: Res<Sim>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut plane: Query<(&MapPlane, &mut Visibility)>,
    mut last: Local<f32>,
) {
    let Some(feed) = sim.film.as_ref() else { return };
    let Some(group) = feed.run.map_group_size() else { return };
    let _ = group;
    let Some((nx, ny)) = feed.run.map_dims() else { return };
    let Ok((p, mut visibility)) = plane.single_mut() else {
        // Made when the map first exists.
        let image = Image::new(
            Extent3d { width: nx as u32, height: ny as u32, depth_or_array_layers: 1 },
            TextureDimension::D2,
            vec![0; (nx * ny * 4) as usize],
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        );
        let handle = images.add(image);
        let (hw, hh) = (nx as f32 * CELL / 2.0, ny as f32 * CELL / 2.0);
        let (ox, oy) = (-crate::layout::HALL.0 / 2.0, -crate::layout::HALL.1 / 2.0);
        commands.spawn((
            MapPlane { image: handle.clone(), size: (nx, ny) },
            Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::new(hw, hh)))),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: Color::WHITE,
                base_color_texture: Some(handle.clone()),
                emissive: LinearRgba::rgb(14.0, 14.0, 14.0),
                emissive_texture: Some(handle),
                alpha_mode: AlphaMode::Blend,
                unlit: true,
                ..default()
            })),
            Transform::from_xyz(ox + hw, LEVEL, -(oy + hh)),
            Visibility::Hidden,
            NotShadowCaster,
        ));
        return;
    };
    let want = if layer.on { Visibility::Inherited } else { Visibility::Hidden };
    visibility.set_if_neq(want);
    if !layer.on || sim.time - *last < EVERY - 1e-4 && sim.time >= *last {
        return;
    }
    *last = sim.time;
    let (ox, oy) = (-crate::layout::HALL.0 / 2.0, -crate::layout::HALL.1 / 2.0);
    let Some(mut image) = images.get_mut(&p.image) else { return };
    let Some(data) = image.data.as_mut() else { return };
    let (nx, ny) = p.size;
    for cy in 0..ny {
        for cx in 0..nx {
            let (x, y) = (ox + (cx as f32 + 0.5) * CELL, oy + (cy as f32 + 0.5) * CELL);
            let (pr, known) = feed.run.map_belief(sim.selected, x, y).unwrap_or((0.0, 0.0));
            // Texture rows run from the far (+y) edge to the near one.
            let row = (ny - 1 - cy) as usize;
            let at = (row * nx as usize + cx as usize) * 4;
            data[at..at + 4].copy_from_slice(&colour(pr, known));
        }
    }
}
