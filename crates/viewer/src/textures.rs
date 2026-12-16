//! Loading photographic textures at start-up: right colour space, repeat addressing, mipmaps.
//!
//! Bevy does not build mipmaps for loaded images, so a tiled floor would shimmer; this module
//! decodes the files itself and builds the chain with a box filter.

use std::path::{Path, PathBuf};

use bevy::{
    asset::RenderAssetUsages,
    image::{
        CompressedImageFormats, ImageAddressMode, ImageFilterMode, ImageSampler,
        ImageSamplerDescriptor, ImageType,
    },
    prelude::*,
    render::render_resource::{
        Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
    },
};

/// The folder holding `textures/`, `models/`, `hdri/` and `shaders/`: `./assets` when the viewer
/// is started from the workspace root, otherwise the one next to the sources.
pub fn asset_root() -> PathBuf {
    let here = PathBuf::from("assets");
    if here.join("hdri").is_dir() {
        return std::fs::canonicalize(here).unwrap_or_else(|_| PathBuf::from("assets"));
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets")
}

pub fn repeat_sampler() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        address_mode_w: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..default()
    })
}

pub fn clamp_sampler() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 8,
        ..default()
    })
}

/// Build the full mip chain of an 8-bit RGBA image in place.
pub fn add_mipmaps(image: &mut Image) {
    let (mut w, mut h) = (image.width() as usize, image.height() as usize);
    let Some(data) = image.data.as_mut() else { return };
    let mut levels = 1;
    let mut start = 0;
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                let (x0, x1) = ((2 * x).min(w - 1), (2 * x + 1).min(w - 1));
                let (y0, y1) = ((2 * y).min(h - 1), (2 * y + 1).min(h - 1));
                for c in 0..4 {
                    let at = |xx: usize, yy: usize| data[start + (yy * w + xx) * 4 + c] as u32;
                    let sum = at(x0, y0) + at(x1, y0) + at(x0, y1) + at(x1, y1);
                    next[(y * nw + x) * 4 + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        start = data.len();
        data.extend_from_slice(&next);
        w = nw;
        h = nh;
        levels += 1;
    }
    image.texture_descriptor.mip_level_count = levels;
}

/// Decode `textures/<name>/<map>.jpg`. `srgb` is true for colour maps only: normal and
/// arm (ambient occlusion, roughness, metalness) maps hold data and must stay linear.
pub fn load_map(name: &str, map: &str, srgb: bool) -> Image {
    load_path(&asset_root().join("textures").join(name).join(format!("{map}.jpg")), srgb)
}

/// Decode any jpg file with repeat addressing and mipmaps.
pub fn load_path(path: &Path, srgb: bool) -> Image {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path:?}: {e}"));
    let mut image = Image::from_buffer(
        &bytes,
        ImageType::Extension("jpg"),
        CompressedImageFormats::NONE,
        srgb,
        repeat_sampler(),
        RenderAssetUsages::RENDER_WORLD,
    )
    .unwrap_or_else(|e| panic!("cannot decode {path:?}: {e}"));
    add_mipmaps(&mut image);
    image
}

/// The three maps of one photographic material.
pub struct MapSet {
    pub color: Handle<Image>,
    pub normal: Handle<Image>,
    pub arm: Handle<Image>,
}

pub fn load_set(images: &mut Assets<Image>, name: &str) -> MapSet {
    MapSet {
        color: images.add(load_map(name, "color", true)),
        normal: images.add(load_map(name, "normal", false)),
        arm: images.add(load_map(name, "arm", false)),
    }
}

/// An 8-bit RGBA image made in code, with mipmaps.
pub fn from_rgba(
    width: u32,
    height: u32,
    data: Vec<u8>,
    srgb: bool,
    sampler: ImageSampler,
) -> Image {
    let mut image = Image::new(
        Extent3d { width, height, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        if srgb { TextureFormat::Rgba8UnormSrgb } else { TextureFormat::Rgba8Unorm },
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = sampler;
    add_mipmaps(&mut image);
    image
}

fn to_f16(value: f32) -> u16 {
    let bits = value.clamp(0.0, 65000.0).to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x7f_ffff;
    if exp < -14 {
        // Subnormal or zero in half precision: flush to a tiny value.
        let shift = -14 - exp;
        if shift > 10 {
            return 0;
        }
        return (((mant | 0x80_0000) >> (13 + shift)) & 0x3ff) as u16;
    }
    (((exp + 15) as u32) << 10 | (mant >> 13)) as u16
}

/// Convert an equirectangular `.hdr` to a cubemap of `size` pixels, in half floats.
/// Brightest value kept in the sky cube. Film mode clamps it: the few very bright lamps of the
/// HDRI make the filtered ambient light grainy on curved surfaces.
pub static FILM_SKY_CLAMP: std::sync::OnceLock<f32> = std::sync::OnceLock::new();

fn clamp_value() -> f32 {
    FILM_SKY_CLAMP
        .get()
        .copied()
        .or_else(|| std::env::var("HDRCLAMP").ok().and_then(|v| v.parse().ok()))
        .unwrap_or(f32::MAX)
}

pub fn hdr_to_cubemap(file: &str, size: u32) -> Image {
    let path = asset_root().join("hdri").join(file);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path:?}: {e}"));
    let source = Image::from_buffer(
        &bytes,
        ImageType::Extension("hdr"),
        CompressedImageFormats::NONE,
        false,
        ImageSampler::Default,
        RenderAssetUsages::RENDER_WORLD,
    )
    .unwrap_or_else(|e| panic!("cannot decode {path:?}: {e}"));
    let (sw, sh) = (source.width() as usize, source.height() as usize);
    let raw = source.data.as_ref().expect("hdr data");
    let texel = |x: usize, y: usize| -> [f32; 3] {
        let at = (y.min(sh - 1) * sw + x % sw) * 16;
        let f = |i: usize| f32::from_le_bytes(raw[at + 4 * i..at + 4 * i + 4].try_into().unwrap());
        [f(0), f(1), f(2)]
    };
    let mut data = Vec::with_capacity((6 * size * size * 8) as usize);
    for face in 0..6 {
        for j in 0..size {
            for i in 0..size {
                let u = 2.0 * (i as f32 + 0.5) / size as f32 - 1.0;
                let v = 2.0 * (j as f32 + 0.5) / size as f32 - 1.0;
                let d = match face {
                    0 => Vec3::new(1.0, -v, -u),
                    1 => Vec3::new(-1.0, -v, u),
                    2 => Vec3::new(u, 1.0, v),
                    3 => Vec3::new(u, -1.0, -v),
                    4 => Vec3::new(u, -v, 1.0),
                    _ => Vec3::new(-u, -v, -1.0),
                }
                .normalize();
                let lon = d.x.atan2(-d.z) / std::f32::consts::TAU + 0.5;
                let lat = 0.5 - d.y.asin() / std::f32::consts::PI;
                // Bilinear lookup in the equirectangular image.
                let (fx, fy) = (lon * sw as f32 - 0.5, lat * sh as f32 - 0.5);
                let (x0, y0) = (fx.floor(), fy.floor());
                let (tx, ty) = (fx - x0, fy - y0);
                let (x0, y0) = (x0.rem_euclid(sw as f32) as usize, y0.max(0.0) as usize);
                let mut rgb = [0.0f32; 3];
                for (dx, dy, w) in [
                    (0, 0, (1.0 - tx) * (1.0 - ty)),
                    (1, 0, tx * (1.0 - ty)),
                    (0, 1, (1.0 - tx) * ty),
                    (1, 1, tx * ty),
                ] {
                    let t = texel(x0 + dx, y0 + dy);
                    for c in 0..3 {
                        rgb[c] += w * t[c];
                    }
                }
                let cap = clamp_value();
                for value in [rgb[0].min(cap), rgb[1].min(cap), rgb[2].min(cap), 1.0] {
                    data.extend_from_slice(&to_f16(value).to_le_bytes());
                }
            }
        }
    }
    Image {
        texture_view_descriptor: Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::Cube),
            ..default()
        }),
        ..Image::new(
            Extent3d { width: size, height: size, depth_or_array_layers: 6 },
            TextureDimension::D2,
            data,
            TextureFormat::Rgba16Float,
            RenderAssetUsages::RENDER_WORLD,
        )
    }
}
