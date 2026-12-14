//! Generated textures: roughness noise, brushed metal, decals, tread normal maps.
//! Everything is tileable or drawn at a fixed size, with a full mip chain.

use std::f32::consts::TAU;

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

/// Build an image from RGBA8 pixels with a box-filtered mip chain and repeat sampling.
pub fn make_image(w: usize, h: usize, px: Vec<u8>, srgb: bool, repeat: bool) -> Image {
    let mut data = px.clone();
    let (mut cw, mut ch, mut cur) = (w, h, px);
    let mut levels = 1;
    while cw > 1 || ch > 1 {
        let (nw, nh) = ((cw / 2).max(1), (ch / 2).max(1));
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let mut sum = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (sx, sy) = ((x * 2 + dx).min(cw - 1), (y * 2 + dy).min(ch - 1));
                        sum += cur[(sy * cw + sx) * 4 + c] as u32;
                    }
                    next[(y * nw + x) * 4 + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        data.extend_from_slice(&next);
        cur = next;
        (cw, ch) = (nw, nh);
        levels += 1;
    }
    let format = if srgb { TextureFormat::Rgba8UnormSrgb } else { TextureFormat::Rgba8Unorm };
    let mut img = Image::new(
        Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        vec![0; w * h * 4],
        format,
        RenderAssetUsages::default(),
    );
    img.texture_descriptor.mip_level_count = levels;
    img.data = Some(data);
    let mode = if repeat { ImageAddressMode::Repeat } else { ImageAddressMode::ClampToEdge };
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: mode,
        address_mode_v: mode,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..default()
    });
    img
}

fn hash(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1)
        ^ (y as u32).wrapping_mul(0x85EB_CA77)
        ^ seed.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h & 0xFFFF) as f32 / 65535.0
}

/// Tileable value noise with `px` x `py` lattice cells over the unit square.
fn vnoise(u: f32, v: f32, px: i32, py: i32, seed: u32) -> f32 {
    let (x, y) = (u * px as f32, v * py as f32);
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - xi as f32, y - yi as f32);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let at = |dx: i32, dy: i32| hash((xi + dx).rem_euclid(px), (yi + dy).rem_euclid(py), seed);
    let a = at(0, 0) + (at(1, 0) - at(0, 0)) * sx;
    let b = at(0, 1) + (at(1, 1) - at(0, 1)) * sx;
    a + (b - a) * sy
}

fn fbm(u: f32, v: f32, px: i32, py: i32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    for o in 0..octaves {
        let f = 1 << o;
        sum += amp * vnoise(u, v, px * f, py * f, seed + o);
        norm += amp;
        amp *= 0.5;
    }
    sum / norm
}

fn bytes(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Metallic-roughness texture (green = roughness factor, blue = metallic factor) with
/// soft blotches and fine grain; `lo` is the darkest roughness factor.
pub fn rough_noise(seed: u32, lo: f32) -> Image {
    let n = 256;
    let mut px = Vec::with_capacity(n * n * 4);
    for y in 0..n {
        for x in 0..n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            let blot = fbm(u, v, 3, 3, 4, seed);
            let grain = vnoise(u, v, 128, 128, seed + 9);
            let r = lo + (1.0 - lo) * (0.7 * blot + 0.3 * grain);
            px.extend([255, bytes(r), 255, 255]);
        }
    }
    make_image(n, n, px, false, true)
}

/// Brushed metal: roughness streaks along u (stretched noise).
pub fn brushed(seed: u32, lo: f32) -> Image {
    let n = 256;
    let mut px = Vec::with_capacity(n * n * 4);
    for y in 0..n {
        for x in 0..n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            let streak = 0.6 * vnoise(u, v, 2, 128, seed) + 0.4 * vnoise(u, v, 8, 64, seed + 1);
            let blot = fbm(u, v, 3, 3, 3, seed + 4);
            let r = lo + (1.0 - lo) * (0.7 * streak + 0.3 * blot);
            px.extend([255, bytes(r), 255, 255]);
        }
    }
    make_image(n, n, px, false, true)
}

/// Faint tint and a few scratches for painted covers (multiplies the base colour).
pub fn paint_tint(seed: u32, amount: f32) -> Image {
    let n = 256;
    let mut v = vec![0.0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let (a, b) = (x as f32 / n as f32, y as f32 / n as f32);
            v[y * n + x] = 1.0
                - amount * (0.6 * fbm(a, b, 2, 2, 4, seed) + 0.4 * hash(x as i32, y as i32, seed));
        }
    }
    // Light wear: thin short scratches.
    for k in 0..9 {
        let h = |i: u32| hash(k, i as i32, seed + 77);
        let (mut x, mut y) = (h(0) * n as f32, h(1) * n as f32);
        let ang = h(2) * TAU;
        let len = 6.0 + h(3) * 30.0;
        for _ in 0..len as usize {
            let (ix, iy) = ((x as usize) % n, (y as usize) % n);
            v[iy * n + ix] = (v[iy * n + ix] + 0.015 + 0.02 * h(4)).min(1.0);
            x += ang.cos();
            y += ang.sin();
        }
    }
    let mut px = Vec::with_capacity(n * n * 4);
    for c in v {
        px.extend([bytes(c), bytes(c), bytes(c), 255]);
    }
    make_image(n, n, px, true, true)
}

/// Tangent-space normal map from a height function over the unit square (tileable if
/// the function is).
pub fn normal_from_height(n: usize, strength: f32, h: &dyn Fn(f32, f32) -> f32) -> Image {
    let mut hm = vec![0.0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            hm[y * n + x] = h(x as f32 / n as f32, y as f32 / n as f32);
        }
    }
    let at = |x: i32, y: i32| {
        hm[(y.rem_euclid(n as i32) as usize) * n + x.rem_euclid(n as i32) as usize]
    };
    let mut px = Vec::with_capacity(n * n * 4);
    for y in 0..n as i32 {
        for x in 0..n as i32 {
            let dx = (at(x + 1, y) - at(x - 1, y)) * strength;
            let dy = (at(x, y + 1) - at(x, y - 1)) * strength;
            let nrm = Vec3::new(-dx, -dy, 1.0).normalize();
            px.extend([
                bytes(nrm.x * 0.5 + 0.5),
                bytes(nrm.y * 0.5 + 0.5),
                bytes(nrm.z * 0.5 + 0.5),
                255,
            ]);
        }
    }
    make_image(n, n, px, false, true)
}

/// Fine herringbone tread with sipes for the soft rubber tyre (u across the tread).
pub fn rubber_tread() -> Image {
    normal_from_height(256, 2.2, &|u, v| {
        // Chevrons: ridges along a V shape, repeated 6 times along v, 2 across u.
        let w = (u * 2.0 - 1.0).abs();
        let ph = ((v * 6.0 + w * 0.5).fract() - 0.5).abs() * 2.0;
        let ridge = (1.0 - (ph * 3.0 - 1.0).clamp(0.0, 1.0)).powi(2);
        let fine = vnoise(u, v, 64, 64, 5) * 0.12;
        ridge * 0.35 + fine
    })
}

/// Kraft cardboard colour with faint corrugation and blotches.
pub fn kraft() -> Image {
    let n = 256;
    let mut px = Vec::with_capacity(n * n * 4);
    for y in 0..n {
        for x in 0..n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            let t =
                0.88 + 0.12 * fbm(u, v, 3, 3, 4, 31) - 0.04 * ((v * 40.0 * TAU).sin() * 0.5 + 0.5);
            px.extend([bytes(0.78 * t), bytes(0.60 * t), bytes(0.40 * t), 255]);
        }
    }
    make_image(n, n, px, true, true)
}

// ---------------------------------------------------------------- canvas drawing

pub struct Canvas {
    pub w: usize,
    pub h: usize,
    px: Vec<Vec4>,
}

impl Canvas {
    pub fn new(w: usize, h: usize, bg: Vec4) -> Self {
        Canvas { w, h, px: vec![bg; w * h] }
    }

    fn blend(&mut self, x: usize, y: usize, c: Vec4, cov: f32) {
        let a = c.w * cov;
        if a <= 0.0 {
            return;
        }
        let d = &mut self.px[y * self.w + x];
        let out_a = a + d.w * (1.0 - a);
        let rgb = (c.truncate() * a + d.truncate() * d.w * (1.0 - a)) / out_a;
        *d = rgb.extend(out_a);
    }

    /// Fill where the signed distance `f` (pixels, negative inside) says so.
    fn shape(&mut self, c: Vec4, lo: Vec2, hi: Vec2, f: &dyn Fn(Vec2) -> f32) {
        let (x0, y0) = (lo.x.floor().max(0.0) as usize, lo.y.floor().max(0.0) as usize);
        let (x1, y1) = ((hi.x.ceil() as usize).min(self.w), (hi.y.ceil() as usize).min(self.h));
        for y in y0..y1 {
            for x in x0..x1 {
                let d = f(Vec2::new(x as f32 + 0.5, y as f32 + 0.5));
                self.blend(x, y, c, (0.5 - d).clamp(0.0, 1.0));
            }
        }
    }

    /// Rounded rectangle from corner `a` to corner `b`.
    pub fn rrect(&mut self, a: Vec2, b: Vec2, r: f32, c: Vec4) {
        let (cen, half) = ((a + b) / 2.0, (b - a).abs() / 2.0);
        self.shape(c, a.min(b) - 2.0, a.max(b) + 2.0, &|p| {
            let q = (p - cen).abs() - (half - Vec2::splat(r));
            q.max(Vec2::ZERO).length() + q.max_element().min(0.0) - r
        });
    }

    pub fn circle(&mut self, cen: Vec2, r: f32, c: Vec4) {
        self.shape(c, cen - r - 2.0, cen + r + 2.0, &|p| p.distance(cen) - r);
    }

    /// Thick line with round caps.
    pub fn line(&mut self, a: Vec2, b: Vec2, width: f32, c: Vec4) {
        self.shape(c, a.min(b) - width - 2.0, a.max(b) + width + 2.0, &|p| {
            let ab = b - a;
            let t = ((p - a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
            p.distance(a + ab * t) - width / 2.0
        });
    }

    pub fn polyline(&mut self, pts: &[Vec2], width: f32, c: Vec4) {
        for w in pts.windows(2) {
            self.line(w[0], w[1], width, c);
        }
    }

    pub fn polygon(&mut self, pts: &[Vec2], c: Vec4) {
        let lo = pts.iter().fold(Vec2::MAX, |m, p| m.min(*p));
        let hi = pts.iter().fold(Vec2::MIN, |m, p| m.max(*p));
        self.shape(c, lo - 2.0, hi + 2.0, &|p| {
            let mut inside = false;
            let mut dmin = f32::MAX;
            for k in 0..pts.len() {
                let (a, b) = (pts[k], pts[(k + 1) % pts.len()]);
                if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x
                {
                    inside = !inside;
                }
                let ab = b - a;
                let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
                dmin = dmin.min(p.distance(a + ab * t));
            }
            if inside { -dmin } else { dmin }
        });
    }

    /// Dot-matrix style text, `px` is the height of one glyph in pixels.
    pub fn text(&mut self, s: &str, at: Vec2, px: f32, c: Vec4) -> f32 {
        let cell = px / 7.0;
        let mut x = at.x;
        for ch in s.chars() {
            if let Some(g) = glyph(ch) {
                for (row, bits) in g.iter().enumerate() {
                    for col in 0..5 {
                        if bits & (0x10 >> col) != 0 {
                            let p0 = Vec2::new(x + col as f32 * cell, at.y + row as f32 * cell);
                            self.rrect(p0, p0 + Vec2::splat(cell * 0.96), cell * 0.18, c);
                        }
                    }
                }
            }
            x += 6.0 * cell;
        }
        x - at.x
    }

    pub fn to_image(&self, srgb: bool) -> Image {
        let mut px = Vec::with_capacity(self.w * self.h * 4);
        for p in &self.px {
            px.extend([bytes(p.x), bytes(p.y), bytes(p.z), bytes(p.w)]);
        }
        make_image(self.w, self.h, px, srgb, false)
    }
}

pub fn rgba(r: u8, g: u8, b: u8, a: f32) -> Vec4 {
    Vec4::new(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a)
}

/// 5 x 7 glyphs, one byte per row (bit 4 = left column).
fn glyph(c: char) -> Option<[u8; 7]> {
    let rows: [&str; 7] = match c.to_ascii_uppercase() {
        'A' => [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
        'B' => ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
        'C' => [".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."],
        'D' => ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
        'E' => ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
        'F' => ["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
        'G' => [".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."],
        'H' => ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
        'I' => [".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."],
        'J' => ["..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."],
        'K' => ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"],
        'L' => ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
        'M' => ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
        'N' => ["#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"],
        'O' => [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
        'P' => ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
        'Q' => [".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"],
        'R' => ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
        'S' => [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
        'T' => ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
        'U' => ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
        'V' => ["#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."],
        'W' => ["#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"],
        'X' => ["#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"],
        'Y' => ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
        'Z' => ["#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"],
        '0' => [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
        '1' => ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
        '2' => [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
        '3' => ["####.", "....#", "....#", ".###.", "....#", "....#", "####."],
        '4' => ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
        '5' => ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
        '6' => [".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."],
        '7' => ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
        '8' => [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
        '9' => [".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."],
        '.' => [".....", ".....", ".....", ".....", ".....", ".##..", ".##.."],
        '-' => [".....", ".....", ".....", "#####", ".....", ".....", "....."],
        '/' => ["....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."],
        ':' => [".....", ".##..", ".##..", ".....", ".##..", ".##..", "....."],
        '!' => ["..#..", "..#..", "..#..", "..#..", "..#..", ".....", "..#.."],
        _ => return None,
    };
    let mut out = [0u8; 7];
    for (o, r) in out.iter_mut().zip(rows) {
        *o = r.chars().fold(0, |acc, ch| (acc << 1) | (ch == '#') as u8);
    }
    Some(out)
}

/// The "FR-1" wordmark drawn with strokes; 512 x 160, colour on transparent.
pub fn logo(c: Vec4) -> Image {
    let mut cv = Canvas::new(512, 160, c.truncate().extend(0.0));
    let (h, wd) = (112.0, 22.0);
    let base = Vec2::new(36.0, 24.0);
    let p = |x: f32, y: f32| base + Vec2::new(x * h, (1.0 - y) * h);
    // F
    cv.polyline(&[p(0.0, 0.0), p(0.0, 1.0), p(0.62, 1.0)], wd, c);
    cv.line(p(0.0, 0.52), p(0.5, 0.52), wd, c);
    // R
    let o = 0.95;
    cv.polyline(&[p(o, 0.0), p(o, 1.0), p(o + 0.4, 1.0)], wd, c);
    let bowl: Vec<Vec2> = (0..=16)
        .map(|k| {
            let a = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * k as f32 / 16.0;
            p(o + 0.4 + 0.25 * a.cos(), 0.76 + 0.24 * a.sin())
        })
        .collect();
    cv.polyline(&bowl, wd, c);
    cv.line(p(o, 0.52), p(o + 0.4, 0.52), wd, c);
    cv.line(p(o + 0.33, 0.52), p(o + 0.66, 0.0), wd, c);
    // dash and 1
    cv.line(p(1.85, 0.5), p(2.25, 0.5), wd, c);
    cv.polyline(&[p(2.7, 0.0), p(2.7, 1.0), p(2.42, 0.8)], wd, c);
    cv.to_image(true)
}

/// Yellow warning label, 384 x 256.
pub fn warning_label() -> Image {
    let ink = rgba(18, 18, 20, 1.0);
    let mut cv = Canvas::new(384, 256, rgba(0, 0, 0, 0.0));
    cv.rrect(Vec2::new(2.0, 2.0), Vec2::new(382.0, 254.0), 14.0, ink);
    cv.rrect(Vec2::new(10.0, 10.0), Vec2::new(374.0, 246.0), 8.0, rgba(245, 196, 20, 1.0));
    let t = [Vec2::new(86.0, 40.0), Vec2::new(150.0, 160.0), Vec2::new(22.0, 160.0)];
    cv.polygon(&t, ink);
    let inner = [Vec2::new(86.0, 62.0), Vec2::new(131.0, 148.0), Vec2::new(41.0, 148.0)];
    cv.polygon(&inner, rgba(245, 196, 20, 1.0));
    cv.line(Vec2::new(86.0, 84.0), Vec2::new(86.0, 116.0), 10.0, ink);
    cv.circle(Vec2::new(86.0, 134.0), 6.0, ink);
    cv.text("CAUTION", Vec2::new(168.0, 34.0), 31.0, ink);
    cv.text("AUTONOMOUS", Vec2::new(168.0, 84.0), 18.0, ink);
    cv.text("MOBILE ROBOT", Vec2::new(168.0, 114.0), 18.0, ink);
    cv.text("KEEP CLEAR", Vec2::new(30.0, 188.0), 28.0, ink);
    cv.text("DO NOT CLIMB", Vec2::new(30.0, 220.0), 20.0, ink);
    cv.to_image(true)
}

/// Rating plate, 384 x 192: brushed silver with dark print.
pub fn rating_plate() -> Image {
    let ink = rgba(25, 25, 28, 1.0);
    let mut cv = Canvas::new(384, 192, rgba(0, 0, 0, 0.0));
    cv.rrect(Vec2::new(2.0, 2.0), Vec2::new(382.0, 190.0), 10.0, rgba(60, 60, 64, 1.0));
    cv.rrect(Vec2::new(5.0, 5.0), Vec2::new(379.0, 187.0), 8.0, rgba(190, 192, 195, 1.0));
    cv.text("FR-1", Vec2::new(20.0, 18.0), 40.0, ink);
    cv.text("AMR 4WD", Vec2::new(200.0, 26.0), 24.0, ink);
    cv.text("24 V    20 AH", Vec2::new(20.0, 76.0), 22.0, ink);
    cv.text("38.5 KG", Vec2::new(20.0, 108.0), 22.0, ink);
    cv.text("SN 000142", Vec2::new(20.0, 140.0), 22.0, ink);
    // A little data-matrix-looking square.
    for y in 0..8 {
        for x in 0..8 {
            if hash(x, y, 3) > 0.5 || x == 0 || y == 7 {
                let p0 = Vec2::new(270.0 + x as f32 * 11.0, 80.0 + y as f32 * 11.0);
                cv.rrect(p0, p0 + Vec2::splat(11.0), 0.0, ink);
            }
        }
    }
    cv.to_image(true)
}

/// Ventilation slots, 512 x 128: dark slots with a lit lower lip.
pub fn vents() -> Image {
    let mut cv = Canvas::new(512, 128, rgba(0, 0, 0, 0.0));
    for k in 0..9 {
        let x = 22.0 + k as f32 * 54.0;
        cv.rrect(Vec2::new(x, 20.0), Vec2::new(x + 30.0, 108.0), 15.0, rgba(70, 70, 74, 1.0));
        cv.rrect(Vec2::new(x + 2.0, 18.0), Vec2::new(x + 28.0, 100.0), 13.0, rgba(8, 8, 10, 1.0));
    }
    cv.to_image(true)
}

/// Shipping label for the cartons, 256 x 192.
pub fn shipping_label() -> Image {
    let ink = rgba(20, 20, 22, 1.0);
    let mut cv = Canvas::new(256, 192, rgba(0, 0, 0, 0.0));
    cv.rrect(Vec2::new(1.0, 1.0), Vec2::new(255.0, 191.0), 4.0, rgba(238, 238, 234, 1.0));
    cv.text("FROM: DC-04", Vec2::new(12.0, 12.0), 16.0, ink);
    cv.text("TO: PACK-12", Vec2::new(12.0, 36.0), 16.0, ink);
    for k in 0..46 {
        let w = 1.0 + (hash(k, 1, 8) * 3.0).floor();
        let x = 14.0 + k as f32 * 5.0;
        cv.rrect(Vec2::new(x, 78.0), Vec2::new(x + w, 150.0), 0.0, ink);
    }
    cv.text("00 4417 2290", Vec2::new(30.0, 160.0), 16.0, ink);
    cv.to_image(true)
}

/// Aluminium deck plate 0.62 x 0.46 m: 4 pixels per... drawn at 1024 x 768 with a
/// grid of M5 holes, 40 mm pitch.
pub fn deck() -> Image {
    let (w, h) = (1024usize, 768usize);
    let mut cv = Canvas::new(w, h, rgba(255, 255, 255, 1.0));
    let ppm = w as f32 / 0.62;
    for iy in -5..=5 {
        for ix in -7..=7 {
            let c = Vec2::new(
                w as f32 / 2.0 + ix as f32 * 0.04 * ppm,
                h as f32 / 2.0 + iy as f32 * 0.04 * ppm,
            );
            if c.x > 30.0 && c.x < w as f32 - 30.0 && c.y > 30.0 && c.y < h as f32 - 30.0 {
                cv.circle(c, 0.0042 * ppm, rgba(235, 235, 235, 1.0));
                cv.circle(c, 0.0030 * ppm, rgba(20, 20, 22, 1.0));
            }
        }
    }
    cv.to_image(true)
}
