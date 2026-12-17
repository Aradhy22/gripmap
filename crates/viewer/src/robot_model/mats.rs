//! Materials of the model.

use std::collections::HashMap;

use bevy::{math::Affine2, prelude::*};
use gripmap_sim::TyreType;

use super::Status;
use super::parts::Mat;
use super::tex;

fn tiled(scale: Vec2) -> Affine2 {
    Affine2::from_scale(scale)
}

pub fn status_colour(s: Status) -> LinearRgba {
    match s {
        Status::Idle => LinearRgba::new(0.75, 0.88, 1.0, 1.0),
        Status::Driving => LinearRgba::new(0.08, 1.0, 0.2, 1.0),
        Status::Slipping => LinearRgba::new(1.0, 0.55, 0.03, 1.0),
        // Dimmer: tone mapping turns a very bright red into orange.
        Status::Overload => LinearRgba::new(0.45, 0.0, 0.004, 1.0),
    }
}

pub fn strip_material(s: Status) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::srgb(0.03, 0.03, 0.035),
        emissive: status_colour(s) * 5.0,
        perceptual_roughness: 0.2,
        ..default()
    }
}

pub fn ghost_material() -> StandardMaterial {
    StandardMaterial {
        base_color: Color::srgba(0.35, 0.65, 1.0, 0.22),
        emissive: LinearRgba::new(0.04, 0.18, 0.45, 1.0),
        perceptual_roughness: 0.5,
        alpha_mode: AlphaMode::Add,
        cull_mode: Some(bevy::render::render_resource::Face::Back),
        ..default()
    }
}

/// All materials of a real robot with the given tyre.
pub fn real(
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    tyre: TyreType,
) -> HashMap<Mat, Handle<StandardMaterial>> {
    let mut img = |i: Image| images.add(i);
    let rough = img(tex::rough_noise(1, 0.72));
    let rough_dark = img(tex::rough_noise(7, 0.6));
    let brushed = img(tex::brushed(3, 0.55));
    let tint = img(tex::paint_tint(5, 0.07));
    let tint_dark = img(tex::paint_tint(9, 0.2));
    let deck = img(tex::deck());
    let kraft = img(tex::kraft());
    let tread_n = img(tex::rubber_tread());
    let logo = img(tex::logo(tex::rgba(246, 98, 20, 1.0)));
    let warn = img(tex::warning_label());
    let plate = img(tex::rating_plate());
    let vents = img(tex::vents());
    let label = img(tex::shipping_label());

    let paint = |c: Color, r: f32, t: &Handle<Image>, m: &Handle<Image>| StandardMaterial {
        base_color: c,
        base_color_texture: Some(t.clone()),
        metallic_roughness_texture: Some(m.clone()),
        perceptual_roughness: r,
        uv_transform: tiled(Vec2::splat(4.0)),
        reflectance: 0.5,
        ..default()
    };
    let metal = |c: Color, r: f32, scale: f32| StandardMaterial {
        base_color: c,
        metallic: 1.0,
        perceptual_roughness: r,
        metallic_roughness_texture: Some(brushed.clone()),
        uv_transform: tiled(Vec2::splat(scale)),
        ..default()
    };
    let decal = |t: &Handle<Image>| StandardMaterial {
        base_color_texture: Some(t.clone()),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.55,
        ..default()
    };
    let (tread, side) = match tyre {
        TyreType::SoftRubber => {
            let side = paint(Color::srgb(0.045, 0.045, 0.048), 0.85, &tint_dark, &rough_dark);
            let tr = StandardMaterial { normal_map_texture: Some(tread_n.clone()), ..side.clone() };
            (tr, side)
        }
        TyreType::Polyurethane75A => {
            let m = StandardMaterial {
                base_color: Color::srgb(0.30, 0.145, 0.04),
                perceptual_roughness: 0.42,
                clearcoat: 0.5,
                clearcoat_perceptual_roughness: 0.35,
                metallic_roughness_texture: Some(rough.clone()),
                uv_transform: tiled(Vec2::splat(6.0)),
                ..default()
            };
            (m.clone(), m)
        }
        TyreType::Polyurethane92A => {
            let m = StandardMaterial {
                base_color: Color::srgb(0.42, 0.04, 0.03),
                perceptual_roughness: 0.38,
                clearcoat: 0.3,
                clearcoat_perceptual_roughness: 0.4,
                metallic_roughness_texture: Some(rough.clone()),
                uv_transform: tiled(Vec2::splat(6.0)),
                ..default()
            };
            (m.clone(), m)
        }
        TyreType::Pneumatic => {
            let m = paint(Color::srgb(0.04, 0.04, 0.043), 0.88, &tint_dark, &rough_dark);
            (m.clone(), m)
        }
    };
    let aluminium = metal(Color::srgb(0.85, 0.86, 0.87), 0.36, 6.0);
    let mut out: HashMap<Mat, StandardMaterial> = HashMap::new();
    out.insert(Mat::White, paint(Color::srgb(0.86, 0.86, 0.84), 0.52, &tint, &rough));
    out.insert(Mat::Graphite, paint(Color::srgb(0.12, 0.125, 0.135), 0.50, &tint_dark, &rough));
    out.insert(
        Mat::Inner,
        StandardMaterial {
            base_color: Color::srgb(0.05, 0.05, 0.055),
            perceptual_roughness: 0.8,
            ..default()
        },
    );
    out.insert(Mat::Orange, paint(Color::srgb(0.96, 0.38, 0.06), 0.42, &tint, &rough));
    out.insert(Mat::Rubber, paint(Color::srgb(0.035, 0.035, 0.038), 0.82, &tint_dark, &rough_dark));
    out.insert(
        Mat::Deck,
        StandardMaterial {
            base_color: Color::srgb(0.86, 0.87, 0.88),
            base_color_texture: Some(deck.clone()),
            metallic: 1.0,
            perceptual_roughness: 0.40,
            metallic_roughness_texture: Some(brushed.clone()),
            uv_transform: Affine2::from_scale_angle_translation(
                Vec2::new(1.0 / 0.612, 1.0 / 0.452),
                0.0,
                Vec2::new(0.5, 0.5),
            ),
            ..default()
        },
    );
    out.insert(Mat::Aluminium, aluminium.clone());
    out.insert(Mat::Rim, metal(Color::srgb(0.72, 0.73, 0.75), 0.30, 6.0));
    out.insert(
        Mat::Steel,
        StandardMaterial {
            base_color: Color::srgb(0.62, 0.63, 0.65),
            metallic: 1.0,
            perceptual_roughness: 0.28,
            ..default()
        },
    );
    out.insert(
        Mat::Glass,
        StandardMaterial {
            base_color: Color::srgb(0.008, 0.009, 0.012),
            perceptual_roughness: 0.07,
            reflectance: 0.9,
            clearcoat: 1.0,
            clearcoat_perceptual_roughness: 0.04,
            ..default()
        },
    );
    out.insert(
        Mat::Red,
        StandardMaterial {
            base_color: Color::srgb(0.80, 0.03, 0.03),
            perceptual_roughness: 0.28,
            clearcoat: 0.5,
            ..default()
        },
    );
    out.insert(
        Mat::Yellow,
        StandardMaterial {
            base_color: Color::srgb(0.95, 0.72, 0.04),
            perceptual_roughness: 0.5,
            ..default()
        },
    );
    out.insert(
        Mat::Brass,
        StandardMaterial {
            base_color: Color::srgb(0.86, 0.62, 0.22),
            metallic: 1.0,
            perceptual_roughness: 0.32,
            ..default()
        },
    );
    out.insert(Mat::Strip, strip_material(Status::Idle));
    out.insert(Mat::Logo, decal(&logo));
    out.insert(Mat::Warning, decal(&warn));
    out.insert(Mat::Plate, decal(&plate));
    out.insert(Mat::Vents, decal(&vents));
    out.insert(Mat::Label, decal(&label));
    out.insert(
        Mat::Tape,
        StandardMaterial {
            base_color: Color::srgba(0.86, 0.80, 0.66, 0.55),
            alpha_mode: AlphaMode::Blend,
            perceptual_roughness: 0.2,
            ..default()
        },
    );
    out.insert(
        Mat::Carton,
        StandardMaterial {
            base_color: Color::WHITE,
            base_color_texture: Some(kraft.clone()),
            perceptual_roughness: 0.85,
            uv_transform: tiled(Vec2::splat(3.0)),
            ..default()
        },
    );
    out.insert(
        Mat::Strap,
        StandardMaterial {
            base_color: Color::srgb(0.90, 0.33, 0.05),
            perceptual_roughness: 0.75,
            ..default()
        },
    );
    out.insert(Mat::Tread, tread);
    out.insert(Mat::Side, side);
    out.into_iter().map(|(k, v)| (k, materials.add(v))).collect()
}
