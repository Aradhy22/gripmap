//! The building: walls, roof, lamps, racks, props, signs.
//!
//! The static hall is built into about twenty meshes (one per material) with texture
//! coordinates in metres; a few close-up objects are scanned models.

use std::f32::consts::{FRAC_PI_2, PI};

use bevy::{
    camera::visibility::RenderLayers,
    light::{CascadeShadowConfigBuilder, NotShadowCaster, NotShadowReceiver},
    prelude::*,
};
use fleet_sim::rng::Rng;

use crate::geometry::{MeshBuilder, Place};
use crate::layout::{self, HALL, HEIGHT, Layout, Prop, PropKind};
use crate::sim::Loading;
use crate::stock::{self, Parts, bv, col, sbox, vary};
use crate::textures::{self, MapSet};

/// Light of one lamp, in lumens, and its emissive surface in cd/m2 (before exposure).
pub const LAMP_LUMENS: f32 = 14000.0;
pub const LAMP_EMISSIVE: f32 = 9000.0;
pub const LAMP_Y: f32 = 4.9;

/// Render layer of the roof, trusses and lamps.
pub const ROOF_LAYER: usize = 3;

/// Marks the roof, trusses, pipes and lamps, which the plan camera hides.
#[derive(Component)]
pub struct Roof;

pub struct EnvironmentPlugin;

impl Plugin for EnvironmentPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, build_hall);
    }
}

fn textured(maps: &MapSet, tint: Color, roughness: f32) -> StandardMaterial {
    StandardMaterial {
        base_color: tint,
        base_color_texture: Some(maps.color.clone()),
        normal_map_texture: Some(maps.normal.clone()),
        occlusion_texture: Some(maps.arm.clone()),
        metallic_roughness_texture: Some(maps.arm.clone()),
        perceptual_roughness: roughness,
        metallic: 1.0,
        reflectance: 0.35,
        ..default()
    }
}

fn plain(color: [f32; 3], roughness: f32, metallic: f32) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::srgb(color[0], color[1], color[2]),
        perceptual_roughness: roughness,
        metallic,
        reflectance: 0.4,
        ..default()
    }
}

/// A small perforated pattern for rack uprights: blue with slotted holes every 5 cm.
fn upright_texture() -> Image {
    let n = 64u32;
    let mut data = Vec::new();
    for y in 0..n {
        for x in 0..n {
            let (fx, fy) = (x as f32 / n as f32 - 0.5, y as f32 / n as f32 - 0.5);
            let hole = fx.abs() < 0.22 && fy.abs() < 0.16;
            let edge = fx.abs() < 0.26 && fy.abs() < 0.2;
            let v = if hole {
                [12u8, 14, 18, 255]
            } else if edge {
                [20, 50, 120, 255]
            } else {
                [28, 70, 170, 255]
            };
            data.extend_from_slice(&v);
        }
    }
    textures::from_rgba(n, n, data, true, textures::repeat_sampler())
}

/// Plain kraft board: pale matt brown, fine fibre noise and faint corrugation lines.
fn cardboard_texture() -> Image {
    let n = 256u32;
    let mut rng = layout::rng(91);
    let mut data = Vec::new();
    for y in 0..n {
        let line = if y % 6 == 0 { 0.965 } else { 1.0 };
        for x in 0..n {
            let fibre = 1.0 + 0.035 * (rng.unit() - 0.5) * 2.0 + 0.02 * ((x as f32 * 0.21).sin());
            let k = line * fibre;
            data.extend_from_slice(&[
                (196.0 * k).min(255.0) as u8,
                (160.0 * k).min(255.0) as u8,
                (118.0 * k).min(255.0) as u8,
                255,
            ]);
        }
    }
    textures::from_rgba(n, n, data, true, textures::repeat_sampler())
}

/// Barcode-like label texture.
fn label_texture() -> Image {
    let (w, h) = (64u32, 24u32);
    let mut rng = layout::rng(77);
    let mut data = Vec::new();
    let mut bars = vec![false; w as usize];
    for b in bars.iter_mut().skip(22) {
        *b = rng.unit() < 0.5;
    }
    for y in 0..h {
        for x in 0..w {
            let ink = (x < 18 && y > 4 && y < 19 && (x / 3 + y / 3) % 2 == 0 && x > 2)
                || ((22..60).contains(&x) && y > 5 && bars[x as usize]);
            let v = if ink { 25 } else { 238 };
            data.extend_from_slice(&[v, v, v, 255]);
        }
    }
    textures::from_rgba(w, h, data, true, textures::clamp_sampler())
}

fn wall(b: &mut MeshBuilder, side: usize, h0: f32, h1: f32, scale: f32, color: [f32; 4]) {
    let (hx, hz) = (HALL.0 / 2.0, HALL.1 / 2.0);
    let (corner, du) = match side {
        0 => (Vec3::new(-hx, h0, -hz), Vec3::new(2.0 * hx, 0.0, 0.0)),
        1 => (Vec3::new(hx, h0, hz), Vec3::new(-2.0 * hx, 0.0, 0.0)),
        2 => (Vec3::new(hx, h0, -hz), Vec3::new(0.0, 0.0, 2.0 * hz)),
        _ => (Vec3::new(-hx, h0, hz), Vec3::new(0.0, 0.0, -2.0 * hz)),
    };
    let dv = Vec3::new(0.0, h1 - h0, 0.0);
    let offset = Vec2::new(side as f32 * 0.31, 0.0);
    if side < 2 {
        b.rect(corner, du, dv, scale, offset, color);
    } else {
        // Facing -x or +x: du x dv must point into the hall.
        b.rect(corner, du, dv, scale, offset, color);
    }
}

fn build_hall(
    mut commands: Commands,
    layout: Res<Layout>,
    asset_server: Res<AssetServer>,
    mut loading: ResMut<Loading>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let mut p = Parts::default();
    let mut rng = layout::rng(5);

    // Walls: painted band below, corrugated sheets above, a dark rail between.
    for side in 0..4 {
        wall(&mut p.plaster, side, 0.0, 2.4, 2.0, col(0.80, 0.82, 0.78));
        wall(&mut p.corrugated, side, 2.4, HEIGHT, 1.6, col(0.78, 0.80, 0.82));
    }
    let (hx, hz) = (HALL.0 / 2.0, HALL.1 / 2.0);
    // Skirting and rail, set 3 cm out of the wall.
    for (c, half) in [
        (Vec3::new(0.0, 0.08, -hz + 0.015), Vec3::new(hx, 0.08, 0.015)),
        (Vec3::new(0.0, 0.08, hz - 0.015), Vec3::new(hx, 0.08, 0.015)),
        (Vec3::new(hx - 0.015, 0.08, 0.0), Vec3::new(0.015, 0.08, hz)),
        (Vec3::new(-hx + 0.015, 0.08, 0.0), Vec3::new(0.015, 0.08, hz)),
        (Vec3::new(0.0, 2.4, -hz + 0.02), Vec3::new(hx, 0.04, 0.02)),
        (Vec3::new(0.0, 2.4, hz - 0.02), Vec3::new(hx, 0.04, 0.02)),
        (Vec3::new(hx - 0.02, 2.4, 0.0), Vec3::new(0.02, 0.04, hz)),
        (Vec3::new(-hx + 0.02, 2.4, 0.0), Vec3::new(0.02, 0.04, hz)),
    ] {
        p.steel.cuboid(Place::new(c, 0.0), half, 1.0, col(0.16, 0.17, 0.19));
    }
    // Roof deck.
    p.ceiling.rect(
        Vec3::new(-hx, HEIGHT, -hz),
        Vec3::new(2.0 * hx, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 2.0 * hz),
        1.0,
        Vec2::ZERO,
        col(0.20, 0.21, 0.23),
    );
    // Trusses across the hall, with chords and zig-zag webs.
    let steel = col(0.15, 0.16, 0.18);
    for &x in &layout.trusses {
        for y in [5.2, 5.85] {
            p.ceiling.cylinder(Vec3::new(x, y, 0.0), Vec3::Z, 0.055, 2.0 * hz, 10, 1.0, steel);
        }
        let step = 1.0;
        let mut z = -hz + 0.1;
        let mut up = false;
        while z + step < hz {
            let (a, b) = if up {
                (Vec3::new(x, 5.85, z), Vec3::new(x, 5.2, z + step))
            } else {
                (Vec3::new(x, 5.2, z), Vec3::new(x, 5.85, z + step))
            };
            p.ceiling.cylinder(
                (a + b) / 2.0,
                (b - a).normalize(),
                0.025,
                (b - a).length(),
                6,
                1.0,
                steel,
            );
            up = !up;
            z += step;
        }
    }
    // Purlins along x, a duct, a cable tray and sprinkler lines.
    for z in [-6.0, -2.0, 2.0, 6.0] {
        p.ceiling.cuboid(
            Place::new(Vec3::new(0.0, 5.92, z), 0.0),
            Vec3::new(hx, 0.06, 0.04),
            1.0,
            steel,
        );
    }
    p.ceiling.cylinder(
        Vec3::new(0.0, 5.45, -7.1),
        Vec3::X,
        0.22,
        2.0 * hx,
        20,
        2.0,
        col(0.62, 0.65, 0.68),
    );
    p.ceiling.cuboid(
        Place::new(Vec3::new(0.0, 5.05, 7.0), 0.0),
        Vec3::new(hx, 0.025, 0.2),
        1.0,
        col(0.45, 0.46, 0.48),
    );
    for z in [-3.7, 3.7] {
        p.ceiling.cylinder(
            Vec3::new(0.0, 5.55, z),
            Vec3::X,
            0.04,
            2.0 * hx,
            10,
            1.0,
            col(0.7, 0.05, 0.04),
        );
    }

    // Lamps: housing, tube panel, two rods up to the truss.
    for &(x, y) in &layout.lamps {
        let c = bv(x, y, LAMP_Y);
        p.ceiling.cuboid(
            Place::new(c + Vec3::Y * 0.045, 0.0),
            Vec3::new(0.62, 0.04, 0.13),
            1.0,
            col(0.12, 0.12, 0.13),
        );
        p.lamp.cuboid(Place::new(c, 0.0), Vec3::new(0.58, 0.012, 0.11), 1.0, col(1.0, 1.0, 1.0));
        for dx in [-0.4, 0.4] {
            p.ceiling.cylinder(c + Vec3::new(dx, 0.2, 0.0), Vec3::Y, 0.006, 0.4, 5, 1.0, steel);
        }
    }

    // Steel columns, with a yellow guard band at the foot.
    for &(x, y) in &layout.columns {
        let half = (0.15, 0.15);
        sbox(
            &mut p.steel,
            (x, y, HEIGHT / 2.0),
            0.0,
            (half.0, half.1, HEIGHT / 2.0),
            0.01,
            1.0,
            col(0.30, 0.33, 0.38),
        );
        sbox(
            &mut p.paint,
            (x, y, 0.45),
            0.0,
            (half.0 + 0.012, half.1 + 0.012, 0.45),
            0.01,
            1.0,
            col(0.90, 0.72, 0.05),
        );
        sbox(
            &mut p.rubber,
            (x, y, 0.62),
            0.0,
            (half.0 + 0.0135, half.1 + 0.0135, 0.1),
            0.0,
            1.0,
            col(0.03, 0.03, 0.03),
        );
    }

    // Dock shutters on the east wall, with frames and a green exit sign above the first.
    for dock in &layout.docks {
        let (w, h) = (dock.width, 3.6);
        let z0 = -(dock.y + w / 2.0);
        p.shutter.rect(
            Vec3::new(hx - 0.04, 0.0, z0),
            Vec3::new(0.0, 0.0, w),
            Vec3::new(0.0, h, 0.0),
            1.2,
            Vec2::ZERO,
            col(0.60, 0.62, 0.64),
        );
        let zc = -dock.y;
        for dz in [-w / 2.0 - 0.1, w / 2.0 + 0.1] {
            p.steel.cuboid(
                Place::new(Vec3::new(hx - 0.06, h / 2.0, zc + dz), 0.0),
                Vec3::new(0.06, h / 2.0 + 0.1, 0.1),
                1.0,
                col(0.20, 0.22, 0.25),
            );
        }
        p.steel.cuboid(
            Place::new(Vec3::new(hx - 0.06, h + 0.1, zc), 0.0),
            Vec3::new(0.06, 0.2, w / 2.0 + 0.2),
            1.0,
            col(0.20, 0.22, 0.25),
        );
        // Door-seal strip.
        p.rubber.cuboid(
            Place::new(Vec3::new(hx - 0.05, 0.03, zc), 0.0),
            Vec3::new(0.02, 0.03, w / 2.0),
            1.0,
            col(0.03, 0.03, 0.03),
        );
    }
    // Signs: running exit sign over the main dock, a yellow hazard plate by each dock.
    let exit_z = -layout.docks[0].y;
    p.sign.rect_unit(
        Vec3::new(hx - 0.035, 4.1, exit_z + 0.4),
        Vec3::new(0.0, 0.0, -0.8),
        Vec3::new(0.0, 0.28, 0.0),
        col(0.05, 0.62, 0.20),
    );

    // Racks.
    for row in &layout.racks {
        stock::rack_row(&mut p, row);
    }

    // Props that are built in code, and the list of scanned ones.
    let mut scanned: Vec<(Prop, &str, f32)> = Vec::new();
    for prop in &layout.props {
        let mut r = layout::rng(prop.seed + 1000);
        match prop.kind {
            PropKind::BoxPallet | PropKind::CratePallet | PropKind::DrumPallet => {
                stock::loaded_pallet(&mut p, &mut r, prop.kind, prop.x, prop.y, 0.0, prop.yaw, 1.7);
            }
            PropKind::Table => table(&mut p, &mut r, prop),
            PropKind::Desk => desk(&mut p, &mut r, prop),
            PropKind::Shelf => shelf(&mut p, &mut r, prop),
            PropKind::Bollard => {
                let c = bv(prop.x, prop.y, 0.5);
                p.paint.cylinder(c, Vec3::Y, 0.1, 1.0, 16, 1.0, col(0.95, 0.75, 0.05));
                for z in [0.35, 0.7] {
                    p.rubber.cylinder(
                        bv(prop.x, prop.y, z),
                        Vec3::Y,
                        0.102,
                        0.12,
                        16,
                        1.0,
                        col(0.03, 0.03, 0.03),
                    );
                }
                p.steel.cylinder(
                    bv(prop.x, prop.y, 0.01),
                    Vec3::Y,
                    0.17,
                    0.02,
                    16,
                    1.0,
                    col(0.2, 0.2, 0.22),
                );
            }
            PropKind::Barrel => scanned.push((*prop, "Barrel_01", 0.0)),
            PropKind::Barrel03 => scanned.push((*prop, "barrel_03", 0.0)),
            PropKind::ToolCart => scanned.push((*prop, "tool_cart", 0.0)),
            PropKind::ToolChest => scanned.push((*prop, "metal_tool_chest", 0.19)),
            PropKind::Ladder => scanned.push((*prop, "ladder_sectioned_01", 0.0)),
            PropKind::HandTruck => scanned.push((*prop, "hand_truck", 0.0)),
            PropKind::WoodenCrate => scanned.push((*prop, "wooden_crate_01", 0.0)),
            PropKind::PlasticContainer => scanned.push((*prop, "industrial_pastic_container", 0.0)),
            PropKind::Extinguisher => scanned.push((*prop, "korean_fire_extinguisher_01", 0.0)),
        }
    }
    let _ = &mut rng;

    // Office partition: low painted wall with glass above, and a door gap.
    let office_wall = |p: &mut Parts, c: (f32, f32), half: (f32, f32)| {
        sbox(
            &mut p.plaster,
            (c.0, c.1, 0.5),
            0.0,
            (half.0, half.1, 0.5),
            0.0,
            2.0,
            col(0.85, 0.86, 0.84),
        );
        sbox(
            &mut p.steel,
            (c.0, c.1, 1.03),
            0.0,
            (half.0 + 0.01, half.1 + 0.01, 0.03),
            0.0,
            1.0,
            col(0.55, 0.57, 0.6),
        );
        sbox(
            &mut p.glass,
            (c.0, c.1, 1.75),
            0.0,
            (half.0 * 0.5, half.1 * 0.5, 0.7),
            0.0,
            1.0,
            col(0.9, 0.95, 1.0),
        );
        sbox(
            &mut p.steel,
            (c.0, c.1, 2.5),
            0.0,
            (half.0 + 0.01, half.1 + 0.01, 0.05),
            0.0,
            1.0,
            col(0.55, 0.57, 0.6),
        );
    };
    office_wall(&mut p, (-8.0, 6.85), (0.07, 1.15));
    office_wall(&mut p, (-8.0, 3.9), (0.07, 0.4));
    office_wall(&mut p, (-10.0, 3.5), (2.0, 0.07));
    // Glass mullions.
    for (x, y) in [(-8.0, 5.7), (-8.0, 4.3), (-8.0, 6.5), (-8.0, 7.3), (-9.3, 3.5), (-10.7, 3.5)] {
        sbox(&mut p.steel, (x, y, 1.75), 0.0, (0.045, 0.045, 0.7), 0.0, 1.0, col(0.55, 0.57, 0.6));
    }

    // Spawn the built meshes.
    let upright_tex = images.add(upright_texture());
    let label_tex = images.add(label_texture());
    let plaster = textures::load_set(&mut images, "painted_plaster_wall");
    let corrugated = textures::load_set(&mut images, "corrugated_iron_02");
    let shutter = textures::load_set(&mut images, "painted_metal_shutter");
    let wood = textures::load_set(&mut images, "wood_planks_grey");
    let metal = textures::load_set(&mut images, "metal_plate_02");
    let card_color = images.add(cardboard_texture());

    let mut add =
        |builder: MeshBuilder, material: StandardMaterial, roof: bool, no_shadow: bool| {
            if builder.triangles() == 0 {
                return;
            }
            let mut e = commands.spawn((
                Mesh3d(meshes.add(builder.build())),
                MeshMaterial3d(materials.add(material)),
                Transform::default(),
            ));
            if roof {
                // Own layer: the plan and overview cameras leave it out, the reflection
                // camera always sees it, so that wet floor still mirrors the lamps.
                e.insert((Roof, RenderLayers::layer(ROOF_LAYER)));
            }
            if no_shadow {
                e.insert(NotShadowCaster);
            }
        };
    add(p.plaster, textured(&plaster, Color::WHITE, 1.0), false, false);
    add(p.corrugated, textured(&corrugated, Color::WHITE, 1.0), false, false);
    add(p.steel, textured(&metal, Color::WHITE, 0.8), false, false);
    add(p.ceiling, plain([0.5, 0.5, 0.5], 0.7, 0.3), true, true);
    add(
        p.upright,
        StandardMaterial {
            base_color_texture: Some(upright_tex),
            ..plain([1.0, 1.0, 1.0], 0.45, 0.6)
        },
        false,
        false,
    );
    add(p.beam, plain([1.0, 1.0, 1.0], 0.45, 0.5), false, false);
    add(
        p.wood,
        textured(&wood, Color::LinearRgba(LinearRgba::rgb(2.6, 2.4, 2.1)), 0.95),
        false,
        false,
    );
    add(
        p.cardboard,
        StandardMaterial {
            base_color_texture: Some(card_color),
            perceptual_roughness: 0.85,
            reflectance: 0.25,
            ..default()
        },
        false,
        false,
    );
    add(p.plastic, plain([1.0, 1.0, 1.0], 0.38, 0.0), false, false);
    add(p.paint, plain([1.0, 1.0, 1.0], 0.5, 0.0), false, false);
    add(p.rubber, plain([1.0, 1.0, 1.0], 0.8, 0.0), false, false);
    add(
        p.wrap,
        StandardMaterial {
            base_color: Color::srgba(0.97, 0.98, 1.0, 0.045),
            alpha_mode: AlphaMode::Blend,
            perceptual_roughness: 0.12,
            reflectance: 0.9,
            ..default()
        },
        false,
        true,
    );
    add(
        p.glass,
        StandardMaterial {
            base_color: Color::srgba(0.85, 0.93, 1.0, 0.10),
            alpha_mode: AlphaMode::Blend,
            perceptual_roughness: 0.04,
            reflectance: 0.6,
            ..default()
        },
        false,
        true,
    );
    add(
        p.lamp,
        StandardMaterial {
            base_color: Color::BLACK,
            emissive: LinearRgba::rgb(1.0, 0.96, 0.88) * LAMP_EMISSIVE,
            ..default()
        },
        true,
        true,
    );
    add(p.shutter, textured(&shutter, Color::WHITE, 1.0), false, false);
    add(
        p.sign,
        StandardMaterial {
            base_color: Color::srgb(0.05, 0.5, 0.2),
            emissive: LinearRgba::rgb(0.05, 0.9, 0.25) * 400.0,
            ..default()
        },
        false,
        true,
    );
    add(
        p.label,
        StandardMaterial {
            base_color_texture: Some(label_tex),
            perceptual_roughness: 0.6,
            ..default()
        },
        false,
        true,
    );

    // Scanned models.
    for (prop, name, lift) in scanned {
        let handle = asset_server
            .load(GltfAssetLabel::Scene(0).from_asset(format!("models/{name}/{name}.gltf")));
        loading.0.push(handle.clone().untyped());
        commands.spawn((
            WorldAssetRoot(handle),
            Transform::from_translation(bv(prop.x, prop.y, lift))
                .with_rotation(Quat::from_rotation_y(prop.yaw)),
        ));
    }
    spawn_scanned_extras(&mut commands, &asset_server, &mut loading, &layout);

    // Lights: rect lamps over the aisles, one soft shadow caster from above, and a
    // little ambient fill.
    // Point lights per lamp: rect lights cost far too much per pixel on a 3240 x 1803 frame. The
    // lamps' shape shows in the floor through the planar reflection instead.
    let step: usize = std::env::var("LSTEP").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    for &(x, y) in layout.lamps.iter().step_by(step) {
        commands.spawn((
            PointLight {
                color: Color::srgb(1.0, 0.96, 0.9),
                intensity: LAMP_LUMENS * step as f32,
                range: std::env::var("RANGE").ok().and_then(|v| v.parse().ok()).unwrap_or(8.0),
                radius: 0.4,
                shadow_maps_enabled: false,
                ..default()
            },
            Transform::from_translation(bv(x, y, LAMP_Y - 0.15)),
        ));
    }
    commands.spawn((
        DirectionalLight {
            illuminance: 300.0,
            color: Color::srgb(1.0, 0.97, 0.92),
            shadow_maps_enabled: std::env::var("NOSHADOW").is_err(),
            ..default()
        },
        // Only the main camera sees this light (layer 2): the reflection camera would otherwise
        // render a second set of shadow cascades.
        RenderLayers::layer(2),
        CascadeShadowConfigBuilder {
            num_cascades: std::env::var("CASC").ok().and_then(|v| v.parse().ok()).unwrap_or(3),
            minimum_distance: 0.1,
            maximum_distance: 22.0,
            first_cascade_far_bound: 4.0,
            overlap_proportion: 0.25,
        }
        .build(),
        Transform::from_xyz(-4.0, 10.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.85, 0.9, 1.0),
        brightness: 5.0,
        ..default()
    });
    let _ = (PI, NotShadowReceiver, vary, &mut rng);
}

/// Models that are not in the prop list: wall fixtures and the wet-floor sign.
fn spawn_scanned_extras(
    commands: &mut Commands,
    assets: &AssetServer,
    loading: &mut Loading,
    layout: &Layout,
) {
    let mut put = |name: &str, at: Vec3, yaw: f32| {
        let handle =
            assets.load(GltfAssetLabel::Scene(0).from_asset(format!("models/{name}/{name}.gltf")));
        loading.0.push(handle.clone().untyped());
        commands.spawn((
            WorldAssetRoot(handle),
            Transform::from_translation(at).with_rotation(Quat::from_rotation_y(yaw)),
        ));
    };
    let (sx, sy, syaw) = layout::SIGN_AT;
    put("WetFloorSign_01", bv(sx, sy, 0.0), syaw);
    // Distribution box and security cameras high on the walls.
    put("power_box_01", Vec3::new(-11.97, 1.5, 6.5), FRAC_PI_2 * 3.0);
    put("security_camera_01", Vec3::new(11.8, 4.7, 7.8), PI * 0.75);
    put("security_camera_01", Vec3::new(-11.8, 4.7, -7.8), -PI * 0.25);
    // A few cardboard boxes close to the camera on the packing tables.
    for (i, p) in layout.props.iter().filter(|p| p.kind == PropKind::Table).enumerate() {
        put("cardboard_box_01", bv(p.x - 0.4 + 0.8 * i as f32, p.y + 0.1, 0.92), 0.3 * i as f32);
    }
}

fn table(p: &mut Parts, rng: &mut Rng, prop: &Prop) {
    let (x, y, yaw) = (prop.x, prop.y, prop.yaw);
    let at = |lx: f32, ly: f32| {
        let (dx, dy) = stock::rot2(yaw, lx, ly);
        (x + dx, y + dy)
    };
    let steel = col(0.55, 0.57, 0.6);
    for (lx, ly) in [(-1.05, -0.4), (1.05, -0.4), (-1.05, 0.4), (1.05, 0.4)] {
        let c = at(lx, ly);
        sbox(&mut p.steel, (c.0, c.1, 0.45), yaw, (0.025, 0.025, 0.45), 0.0, 1.0, steel);
    }
    sbox(&mut p.steel, (x, y, 0.25), yaw, (1.05, 0.38, 0.012), 0.0, 1.0, steel);
    sbox(&mut p.wood, (x, y, 0.91), yaw, (1.1, 0.45, 0.025), 0.004, 0.8, col(0.75, 0.62, 0.45));
    // Tape rolls, small boxes.
    for k in 0..3 {
        let c = at(-0.7 + 0.5 * k as f32 + rng.range(-0.1, 0.1), rng.range(-0.15, 0.15));
        let (w, d, h) = (rng.range(0.2, 0.35), rng.range(0.2, 0.3), rng.range(0.1, 0.25));
        sbox(
            &mut p.cardboard,
            (c.0, c.1, 0.935 + h / 2.0),
            yaw + rng.range(-0.3, 0.3),
            (w / 2.0, d / 2.0, h / 2.0),
            0.01,
            0.5,
            vary(rng, [1.0, 0.97, 0.93], 0.1),
        );
    }
    let c = at(0.75, 0.15);
    p.paint.cylinder(bv(c.0, c.1, 0.96), Vec3::Y, 0.045, 0.05, 14, 1.0, col(0.85, 0.7, 0.4));
}

fn desk(p: &mut Parts, rng: &mut Rng, prop: &Prop) {
    let (x, y, yaw) = (prop.x, prop.y, prop.yaw);
    let at = |lx: f32, ly: f32| {
        let (dx, dy) = stock::rot2(yaw, lx, ly);
        (x + dx, y + dy)
    };
    sbox(&mut p.wood, (x, y, 0.73), yaw, (0.8, 0.38, 0.018), 0.004, 0.8, col(0.82, 0.78, 0.7));
    for (lx, ly) in [(-0.75, -0.33), (0.75, -0.33), (-0.75, 0.33), (0.75, 0.33)] {
        let c = at(lx, ly);
        sbox(
            &mut p.steel,
            (c.0, c.1, 0.36),
            yaw,
            (0.02, 0.02, 0.36),
            0.0,
            1.0,
            col(0.2, 0.2, 0.22),
        );
    }
    // Monitor, keyboard, chair.
    let m = at(0.0, 0.2);
    sbox(
        &mut p.rubber,
        (m.0, m.1, 1.0),
        yaw,
        (0.28, 0.012, 0.17),
        0.003,
        1.0,
        col(0.02, 0.02, 0.025),
    );
    sbox(&mut p.rubber, (m.0, m.1, 0.8), yaw, (0.03, 0.04, 0.06), 0.0, 1.0, col(0.02, 0.02, 0.025));
    let k = at(0.0, -0.05);
    sbox(
        &mut p.rubber,
        (k.0, k.1, 0.745),
        yaw,
        (0.2, 0.07, 0.008),
        0.003,
        1.0,
        col(0.05, 0.05, 0.06),
    );
    let c = at(rng.range(-0.1, 0.1), -0.75);
    p.rubber.cylinder(bv(c.0, c.1, 0.25), Vec3::Y, 0.025, 0.4, 8, 1.0, col(0.1, 0.1, 0.1));
    sbox(
        &mut p.rubber,
        (c.0, c.1, 0.47),
        yaw + rng.range(-0.4, 0.4),
        (0.24, 0.24, 0.04),
        0.02,
        1.0,
        col(0.08, 0.1, 0.16),
    );
}

fn shelf(p: &mut Parts, rng: &mut Rng, prop: &Prop) {
    let (x, y, yaw) = (prop.x, prop.y, prop.yaw);
    let at = |lx: f32, ly: f32| {
        let (dx, dy) = stock::rot2(yaw, lx, ly);
        (x + dx, y + dy)
    };
    let blue = col(0.05, 0.18, 0.55);
    for (lx, ly) in [(-0.2, -0.85), (0.2, -0.85), (-0.2, 0.85), (0.2, 0.85)] {
        let c = at(lx, ly);
        sbox(&mut p.upright, (c.0, c.1, 1.0), yaw, (0.02, 0.02, 1.0), 0.0, 1.0, blue);
    }
    for k in 0..5 {
        let z = 0.15 + 0.45 * k as f32;
        sbox(&mut p.beam, (x, y, z), yaw, (0.22, 0.88, 0.01), 0.0, 1.0, col(0.7, 0.72, 0.74));
        let mut ly = -0.8;
        while ly < 0.7 {
            let w = rng.range(0.25, 0.4);
            let h = rng.range(0.18, 0.34);
            let c = at(rng.range(-0.05, 0.05), ly + w / 2.0);
            sbox(
                &mut p.cardboard,
                (c.0, c.1, z + 0.01 + h / 2.0),
                yaw,
                (0.17, w / 2.0, h / 2.0),
                0.008,
                0.5,
                vary(rng, [1.0, 0.97, 0.93], 0.12),
            );
            ly += w + rng.range(0.02, 0.1);
        }
    }
}
