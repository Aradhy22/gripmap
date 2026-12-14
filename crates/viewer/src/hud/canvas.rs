//! A small anti-aliased software canvas. Drawing is in logical (UI) pixels; the buffer has
//! `scale` device pixels per logical pixel, so shapes stay crisp at any display scale.

use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

pub type Rgba = [f32; 4];

pub fn rgb(r: f32, g: f32, b: f32) -> Rgba {
    [r, g, b, 1.0]
}

pub fn with_alpha(c: Rgba, a: f32) -> Rgba {
    [c[0], c[1], c[2], c[3] * a]
}

pub fn mix(a: Rgba, b: Rgba, t: f32) -> Rgba {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

#[derive(Clone)]
pub struct Canvas {
    pub width: u32,
    pub height: u32,
    pub scale: f32,
    pub data: Vec<u8>,
}

impl Canvas {
    /// A transparent canvas for a node of `logical` size.
    pub fn new(logical: Vec2, scale: f32) -> Self {
        let width = (logical.x * scale).round().max(1.0) as u32;
        let height = (logical.y * scale).round().max(1.0) as u32;
        Self { width, height, scale, data: vec![0; (width * height * 4) as usize] }
    }

    pub fn image(&self) -> Image {
        Image::new(
            Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
            TextureDimension::D2,
            self.data.clone(),
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        )
    }

    /// Replace the pixels of an existing image (same size) or make it the right size.
    pub fn store(&self, image: &mut Image) {
        let same = image.width() == self.width && image.height() == self.height;
        match (&mut image.data, same) {
            (Some(data), true) => data.copy_from_slice(&self.data),
            _ => *image = self.image(),
        }
    }

    /// Blend `color` over pixel `(x, y)` with extra coverage `cov` (0..1).
    fn put(&mut self, x: i32, y: i32, color: Rgba, cov: f32) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let a = color[3] * cov.clamp(0.0, 1.0);
        if a <= 0.0 {
            return;
        }
        let i = ((y as u32 * self.width + x as u32) * 4) as usize;
        let px = &mut self.data[i..i + 4];
        let dst_a = px[3] as f32 / 255.0;
        let out_a = a + dst_a * (1.0 - a);
        for c in 0..3 {
            let dst = px[c] as f32 / 255.0;
            let out = (color[c] * a + dst * dst_a * (1.0 - a)) / out_a;
            px[c] = (out * 255.0 + 0.5) as u8;
        }
        px[3] = (out_a * 255.0 + 0.5) as u8;
    }

    /// Fill every pixel whose signed distance (device pixels, negative inside) is below zero,
    /// within a logical bounding box.
    fn fill_sdf(&mut self, min: Vec2, max: Vec2, color: Rgba, sdf: impl Fn(Vec2) -> f32) {
        let s = self.scale;
        let (x0, y0) =
            (((min.x * s).floor() as i32 - 1).max(0), ((min.y * s).floor() as i32 - 1).max(0));
        let x1 = ((max.x * s).ceil() as i32 + 1).min(self.width as i32);
        let y1 = ((max.y * s).ceil() as i32 + 1).min(self.height as i32);
        for y in y0..y1 {
            for x in x0..x1 {
                let d = sdf(Vec2::new(x as f32 + 0.5, y as f32 + 0.5));
                self.put(x, y, color, 0.5 - d);
            }
        }
    }

    /// Rounded rectangle, top-left corner and size in logical pixels.
    pub fn rrect(&mut self, pos: Vec2, size: Vec2, radius: f32, color: Rgba) {
        let s = self.scale;
        let (c, h, r) = ((pos + size / 2.0) * s, size * s / 2.0, radius * s);
        self.fill_sdf(pos, pos + size, color, move |p| {
            let q = (p - c).abs() - h + Vec2::splat(r);
            q.max(Vec2::ZERO).length() + q.max_element().min(0.0) - r
        });
    }

    pub fn rect(&mut self, pos: Vec2, size: Vec2, color: Rgba) {
        self.rrect(pos, size, 0.0, color);
    }

    /// A line with round ends.
    pub fn line(&mut self, a: Vec2, b: Vec2, width: f32, color: Rgba) {
        let s = self.scale;
        let (pa, pb, r) = (a * s, b * s, width * s / 2.0);
        let pad = Vec2::splat(width);
        self.fill_sdf(a.min(b) - pad, a.max(b) + pad, color, move |p| {
            let ab = pb - pa;
            let t = ((p - pa).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            (p - (pa + ab * t)).length() - r
        });
    }

    pub fn dashed(&mut self, a: Vec2, b: Vec2, width: f32, dash: f32, color: Rgba) {
        let length = (b - a).length();
        let n = (length / (2.0 * dash)).ceil() as i32;
        let dir = (b - a) / length.max(1e-6);
        for k in 0..n {
            let from = a + dir * (2.0 * dash * k as f32);
            let to = a + dir * (2.0 * dash * k as f32 + dash).min(length);
            self.line(from, to, width, color);
        }
    }

    pub fn polyline(&mut self, points: &[Vec2], width: f32, color: Rgba) {
        for pair in points.windows(2) {
            self.line(pair[0], pair[1], width, color);
        }
    }

    /// A filled convex polygon (points in either winding).
    pub fn convex(&mut self, points: &[Vec2], color: Rgba) {
        let s = self.scale;
        let pts: Vec<Vec2> = points.iter().map(|p| *p * s).collect();
        let area: f32 =
            (0..pts.len()).map(|i| pts[i].perp_dot(pts[(i + 1) % pts.len()])).sum::<f32>();
        let sign = if area >= 0.0 { 1.0 } else { -1.0 };
        let min = points.iter().fold(Vec2::MAX, |m, p| m.min(*p));
        let max = points.iter().fold(Vec2::MIN, |m, p| m.max(*p));
        self.fill_sdf(min, max, color, move |p| {
            let mut d = f32::MIN;
            for i in 0..pts.len() {
                let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
                let edge = (b - a).normalize_or_zero();
                d = d.max(-(sign * edge.perp_dot(p - a)));
            }
            d
        });
    }

    /// An arrow from `from` to `to` with a head of `head` logical pixels.
    pub fn arrow(&mut self, from: Vec2, to: Vec2, width: f32, head: f32, color: Rgba) {
        let v = to - from;
        let length = v.length();
        if length < 1.0 {
            return;
        }
        let dir = v / length;
        let head = head.min(length);
        let base = to - dir * head;
        self.line(from, base + dir * 0.5, width, color);
        let side = dir.perp() * head * 0.5;
        self.convex(&[to, base + side, base - side], color);
    }

    /// A box of half-size `half` centred on `centre`, turned by `angle` (radians, counter-clockwise
    /// on the screen), with rounded corners.
    pub fn obox(&mut self, centre: Vec2, half: Vec2, angle: f32, radius: f32, color: Rgba) {
        let s = self.scale;
        let (c, h, r) = (centre * s, half * s, radius * s);
        let (sin, cos) = angle.sin_cos();
        let reach = Vec2::splat(half.length() + 1.0);
        self.fill_sdf(centre - reach, centre + reach, color, move |p| {
            let d = p - c;
            let local = Vec2::new(cos * d.x + sin * d.y, -sin * d.x + cos * d.y);
            let q = local.abs() - h + Vec2::splat(r);
            q.max(Vec2::ZERO).length() + q.max_element().min(0.0) - r
        });
    }
}
