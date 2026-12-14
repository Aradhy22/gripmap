//! A small mesh builder for the static hall: bevelled boxes, cylinders and rectangles with
//! texture coordinates in metres, so that thousands of objects share one mesh and one material.

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

#[derive(Default)]
pub struct MeshBuilder {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

/// Placement of a box in the hall.
#[derive(Clone, Copy)]
pub struct Place {
    pub centre: Vec3,
    pub yaw: f32,
}

impl Place {
    pub fn new(centre: Vec3, yaw: f32) -> Self {
        Self { centre, yaw }
    }
}

impl MeshBuilder {
    pub fn triangles(&self) -> usize {
        self.indices.len() / 3
    }

    fn vertex(&mut self, p: Vec3, n: Vec3, uv: Vec2, color: [f32; 4]) -> u32 {
        self.positions.push(p.to_array());
        self.normals.push(n.to_array());
        self.uvs.push(uv.to_array());
        self.colors.push(color);
        (self.positions.len() - 1) as u32
    }

    /// A planar polygon (3 or 4 corners), wound to face `normal`.
    fn poly(&mut self, pts: &[Vec3], normal: Vec3, uv: &dyn Fn(Vec3) -> Vec2, color: [f32; 4]) {
        let mut order: Vec<usize> = (0..pts.len()).collect();
        let facing = (pts[1] - pts[0]).cross(pts[2] - pts[0]).dot(normal);
        if facing < 0.0 {
            order.reverse();
        }
        let ids: Vec<u32> =
            order.iter().map(|&i| self.vertex(pts[i], normal, uv(pts[i]), color)).collect();
        for k in 1..ids.len() - 1 {
            self.indices.extend_from_slice(&[ids[0], ids[k], ids[k + 1]]);
        }
    }

    /// A rectangle from `corner` along `du` then `dv`, facing `du x dv`. Texture coordinates
    /// are metres along each side divided by `scale`, shifted by `offset`.
    pub fn rect(
        &mut self,
        corner: Vec3,
        du: Vec3,
        dv: Vec3,
        scale: f32,
        offset: Vec2,
        color: [f32; 4],
    ) {
        let n = du.cross(dv).normalize();
        let (lu, lv) = (du.length(), dv.length());
        let (eu, ev) = (du / lu, dv / lv);
        let pts = [corner, corner + du, corner + du + dv, corner + dv];
        let uv =
            move |p: Vec3| Vec2::new((p - corner).dot(eu), (p - corner).dot(ev)) / scale + offset;
        self.poly(&pts, n, &uv, color);
    }

    /// Like `rect`, but the texture coordinates are set to the unit square (for labels, signs).
    pub fn rect_unit(&mut self, corner: Vec3, du: Vec3, dv: Vec3, color: [f32; 4]) {
        let n = du.cross(dv).normalize();
        let (lu, lv) = (du.length(), dv.length());
        let (eu, ev) = (du / lu, dv / lv);
        let pts = [corner, corner + du, corner + du + dv, corner + dv];
        let uv =
            move |p: Vec3| Vec2::new((p - corner).dot(eu) / lu, 1.0 - (p - corner).dot(ev) / lv);
        self.poly(&pts, n, &uv, color);
    }

    /// A box with chamfered edges. `half` are half extents in the box's own frame (x, y up, z);
    /// `bevel` is the chamfer width. Texture coordinates are box-projected, in metres / `scale`.
    pub fn bevel_box(&mut self, at: Place, half: Vec3, bevel: f32, scale: f32, color: [f32; 4]) {
        let rot = Quat::from_rotation_y(at.yaw);
        let b = bevel.min(half.min_element() * 0.9);
        let offset = Vec3::new(at.centre.x * 0.37, at.centre.y * 0.53, at.centre.z * 0.71);
        let axes = [Vec3::X, Vec3::Y, Vec3::Z];
        let h = half.to_array();
        // Box-projected texture coordinates from the local position.
        let make_uv = |local: Vec3, n: Vec3| -> Vec2 {
            let a = n.abs();
            let p = local + offset;
            let uv = if a.x >= a.y && a.x >= a.z {
                Vec2::new(p.z, p.y)
            } else if a.y >= a.z {
                Vec2::new(p.x, p.z)
            } else {
                Vec2::new(p.x, p.y)
            };
            uv / scale
        };
        let emit = |this: &mut Self, pts: &[Vec3], n: Vec3| {
            let world: Vec<Vec3> = pts.iter().map(|&p| at.centre + rot * p).collect();
            let wn = rot * n;
            let locals: Vec<Vec3> = pts.to_vec();
            // Texture coordinates use the local position, looked up through the world position.
            let uv = |wp: Vec3| {
                let local = rot.inverse() * (wp - at.centre);
                make_uv(local, n)
            };
            let _ = &locals;
            this.poly(&world, wn, &uv, color);
        };
        // Faces.
        for a in 0..3 {
            let (u, v) = ((a + 1) % 3, (a + 2) % 3);
            for s in [-1.0f32, 1.0] {
                let c = axes[a] * (s * h[a]);
                let (eu, ev) = (axes[u] * (h[u] - b), axes[v] * (h[v] - b));
                emit(self, &[c - eu - ev, c + eu - ev, c + eu + ev, c - eu + ev], axes[a] * s);
            }
        }
        if b > 0.0 {
            // Edges.
            for a in 0..3 {
                let bb = (a + 1) % 3;
                let c = (a + 2) % 3;
                for sa in [-1.0f32, 1.0] {
                    for sb in [-1.0f32, 1.0] {
                        let p1 = axes[a] * (sa * h[a]) + axes[bb] * (sb * (h[bb] - b));
                        let p2 = axes[a] * (sa * (h[a] - b)) + axes[bb] * (sb * h[bb]);
                        let e = axes[c] * (h[c] - b);
                        let n = (axes[a] * sa + axes[bb] * sb).normalize();
                        emit(self, &[p1 - e, p1 + e, p2 + e, p2 - e], n);
                    }
                }
            }
            // Corners.
            for sx in [-1.0f32, 1.0] {
                for sy in [-1.0f32, 1.0] {
                    for sz in [-1.0f32, 1.0] {
                        let (hx, hy, hz) = (h[0], h[1], h[2]);
                        let p = [
                            Vec3::new(sx * hx, sy * (hy - b), sz * (hz - b)),
                            Vec3::new(sx * (hx - b), sy * hy, sz * (hz - b)),
                            Vec3::new(sx * (hx - b), sy * (hy - b), sz * hz),
                        ];
                        emit(self, &p, Vec3::new(sx, sy, sz).normalize());
                    }
                }
            }
        }
    }

    /// A plain box (no bevel).
    pub fn cuboid(&mut self, at: Place, half: Vec3, scale: f32, color: [f32; 4]) {
        self.bevel_box(at, half, 0.0, scale, color);
    }

    /// A cylinder along `axis` (unit vector) with caps and smooth sides.
    #[allow(clippy::too_many_arguments)] // a cylinder is one flat list of numbers
    pub fn cylinder(
        &mut self,
        centre: Vec3,
        axis: Vec3,
        radius: f32,
        length: f32,
        segments: u32,
        scale: f32,
        color: [f32; 4],
    ) {
        let rot = Quat::from_rotation_arc(Vec3::Y, axis);
        let half = length / 2.0;
        let ring = |this: &mut Self, y: f32, normal: Option<Vec3>| -> Vec<u32> {
            (0..=segments)
                .map(|i| {
                    let a = std::f32::consts::TAU * i as f32 / segments as f32;
                    let dir = Vec3::new(a.cos(), 0.0, a.sin());
                    let p = centre + rot * (dir * radius + Vec3::Y * y);
                    let n = normal.map_or(rot * dir, |n| rot * n);
                    let uv = Vec2::new(a * radius, y) / scale;
                    this.vertex(p, n, uv, color)
                })
                .collect()
        };
        let top = ring(self, half, None);
        let bottom = ring(self, -half, None);
        for i in 0..segments as usize {
            let (a, b, c, d) = (top[i], top[i + 1], bottom[i + 1], bottom[i]);
            self.indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
        for (y, n) in [(half, Vec3::Y), (-half, Vec3::NEG_Y)] {
            let ids = ring(self, y, Some(n));
            let mid = self.vertex(centre + rot * Vec3::Y * y, rot * n, Vec2::ZERO, color);
            for i in 0..segments as usize {
                if y > 0.0 {
                    self.indices.extend_from_slice(&[mid, ids[i + 1], ids[i]]);
                } else {
                    self.indices.extend_from_slice(&[mid, ids[i], ids[i + 1]]);
                }
            }
        }
    }

    pub fn build(self) -> Mesh {
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD);
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs);
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, self.colors);
        mesh.insert_indices(Indices::U32(self.indices));
        // Tangents for normal maps.
        let _ = mesh.generate_tangents();
        mesh
    }
}
