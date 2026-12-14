//! Procedural geometry: rounded boxes, lathed and swept profiles, parametric grids.
//!
//! Everything is built in the robot frame (x forward, y left, z up) and turned into
//! Bevy's frame once, by the root of the model. Triangles wind counter-clockwise seen
//! from outside, normals are smooth and exact where the surface is analytic.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, TAU};

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

/// Positions, normals, tangents, UVs and indices of one or more surfaces.
#[derive(Clone, Default)]
pub struct Geo {
    pub p: Vec<Vec3>,
    pub n: Vec<Vec3>,
    pub t: Vec<Vec4>,
    pub uv: Vec<Vec2>,
    pub i: Vec<u32>,
}

#[allow(clippy::chunks_exact_to_as_chunks)]
impl Geo {
    pub fn is_empty(&self) -> bool {
        self.i.is_empty()
    }

    /// Append `other`, transformed by `m` (rotation, translation, uniform scale).
    pub fn add(&mut self, other: &Geo, m: Mat4) {
        let base = self.p.len() as u32;
        let normal = Mat3::from_mat4(m).inverse().transpose();
        let lin = Mat3::from_mat4(m);
        self.p.extend(other.p.iter().map(|&p| m.transform_point3(p)));
        self.n.extend(other.n.iter().map(|&n| (normal * n).normalize_or(Vec3::Z)));
        self.t.extend(other.t.iter().map(|t| {
            let v = (lin * t.truncate()).normalize_or(Vec3::X);
            v.extend(t.w)
        }));
        self.uv.extend_from_slice(&other.uv);
        self.i.extend(other.i.iter().map(|i| i + base));
    }

    /// Mirror across the xz plane (y -> -y), keeping outside faces outside.
    pub fn mirror_y(&self) -> Geo {
        let f = |v: Vec3| Vec3::new(v.x, -v.y, v.z);
        let mut g = self.clone();
        g.p.iter_mut().for_each(|v| *v = f(*v));
        g.n.iter_mut().for_each(|v| *v = f(*v));
        g.t.iter_mut().for_each(|t| {
            t.y = -t.y;
            t.w = -t.w;
        });
        g.i.chunks_exact_mut(3).for_each(|c| c.swap(1, 2));
        g
    }

    /// Keep only the triangles for which `keep(first vertex index)` holds; drop unused vertices.
    pub fn subset(&self, keep: &dyn Fn(usize) -> bool) -> Geo {
        let mut map = vec![u32::MAX; self.p.len()];
        let mut g = Geo::default();
        for tri in self.i.chunks_exact(3) {
            if !keep(tri[0] as usize) {
                continue;
            }
            for &v in tri {
                let v = v as usize;
                if map[v] == u32::MAX {
                    map[v] = g.p.len() as u32;
                    g.p.push(self.p[v]);
                    g.n.push(self.n[v]);
                    g.t.push(self.t[v]);
                    g.uv.push(self.uv[v]);
                }
                g.i.push(map[v]);
            }
        }
        g
    }

    pub fn transformed(&self, m: Mat4) -> Geo {
        let mut g = Geo::default();
        g.add(self, m);
        g
    }

    pub fn mesh(&self) -> Mesh {
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.p.clone());
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.n.clone());
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, self.uv.clone());
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, self.t.clone());
        mesh.insert_indices(Indices::U32(self.i.clone()));
        mesh
    }
}

/// A surface from a grid of points. Rows follow the profile, columns follow `wrap`.
/// The normal is `d(col) x d(row)`, so list the points counter-clockwise around the solid.
/// `normals` overrides the computed smooth normals; `uv` overrides arc-length UVs.
pub fn grid(
    rows: &[Vec<Vec3>],
    wrap: bool,
    normals: Option<&[Vec<Vec3>]>,
    uv: Option<&dyn Fn(usize, usize, usize) -> Vec2>,
) -> Geo {
    let nr = rows.len();
    let nc = rows[0].len();
    let cols = if wrap { nc + 1 } else { nc };
    let mut g = Geo::default();
    // Arc length along each column, for v.
    let mut vlen = vec![vec![0.0f32; nc]; nr];
    for i in 1..nr {
        for j in 0..nc {
            vlen[i][j] = vlen[i - 1][j] + rows[i][j].distance(rows[i - 1][j]);
        }
    }
    for i in 0..nr {
        let mut u = 0.0;
        for j in 0..cols {
            let jj = j % nc;
            if j > 0 {
                u += rows[i][jj].distance(rows[i][(j - 1) % nc]);
            }
            let at = |ii: usize, jx: isize| -> Vec3 {
                let jx = if wrap {
                    jx.rem_euclid(nc as isize) as usize
                } else {
                    jx.clamp(0, nc as isize - 1) as usize
                };
                rows[ii][jx]
            };
            let (ip, in_) = (i.saturating_sub(1), (i + 1).min(nr - 1));
            let jc = jj as isize;
            let du_c = at(i, jc + 1) - at(i, jc - 1);
            let dv_c = rows[in_][jj] - rows[ip][jj];
            let du_f = at(i, jc + 1) - at(i, jc);
            let du_b = at(i, jc) - at(i, jc - 1);
            let dv_f = rows[in_][jj] - rows[i][jj];
            let dv_b = rows[i][jj] - rows[ip][jj];
            let mut n = du_c.cross(dv_c);
            for (a, b) in [(du_f, dv_f), (du_b, dv_b), (du_f, dv_b), (du_b, dv_f)] {
                if n.length_squared() > 1e-16 {
                    break;
                }
                n = a.cross(b);
            }
            let n = match normals {
                Some(nn) => nn[i][jj],
                None => n.normalize_or(Vec3::Z),
            };
            let tangent = [du_c, du_f, du_b].into_iter().find(|d| d.length_squared() > 1e-16);
            let t = tangent.map_or(Vec3::X, |d| d.normalize());
            g.p.push(rows[i][jj]);
            g.n.push(n);
            g.t.push(t.extend(1.0));
            g.uv.push(match uv {
                Some(f) => f(i, j, jj),
                None => Vec2::new(u, vlen[i][jj]),
            });
        }
    }
    for i in 0..nr - 1 {
        for j in 0..cols - 1 {
            let at = |ii: usize, jx: usize| (ii * cols + jx) as u32;
            let (a, b, c, d) = (at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j));
            let (pa, pb, pc, pd) =
                (g.p[a as usize], g.p[b as usize], g.p[c as usize], g.p[d as usize]);
            if (pb - pa).cross(pc - pa).length_squared() > 1e-14 {
                g.i.extend([a, b, c]);
            }
            if (pc - pa).cross(pd - pa).length_squared() > 1e-14 {
                g.i.extend([a, c, d]);
            }
        }
    }
    g
}

/// A point on an arc: `(cx, cy)` centre, angle in radians.
pub fn arc(c: Vec2, r: f32, a0: f32, a1: f32, n: usize) -> Vec<Vec2> {
    (0..=n)
        .map(|k| {
            let a = a0 + (a1 - a0) * k as f32 / n as f32;
            c + Vec2::new(a.cos(), a.sin()) * r
        })
        .collect()
}

/// Surface of revolution about +z. Each strip is a polyline `(radius, z)` listed
/// counter-clockwise around the solid (outer wall upwards, top inwards). Strips are
/// separate surfaces, so a corner between two strips stays sharp.
pub fn lathe(strips: &[Vec<Vec2>], segs: usize) -> Geo {
    let mut out = Geo::default();
    for s in strips {
        let m = s.len();
        let rows: Vec<Vec<Vec3>> = s
            .iter()
            .map(|q| {
                (0..segs)
                    .map(|k| {
                        let a = TAU * k as f32 / segs as f32;
                        Vec3::new(q.x * a.cos(), q.x * a.sin(), q.y)
                    })
                    .collect()
            })
            .collect();
        let normals: Vec<Vec<Vec3>> = (0..m)
            .map(|i| {
                let t = s[(i + 1).min(m - 1)] - s[i.saturating_sub(1)];
                let nr = Vec2::new(t.y, -t.x).normalize_or_zero();
                (0..segs)
                    .map(|k| {
                        let a = TAU * k as f32 / segs as f32;
                        Vec3::new(nr.x * a.cos(), nr.x * a.sin(), nr.y)
                    })
                    .collect()
            })
            .collect();
        let uvs = |i: usize, j: usize, _: usize| {
            let v: f32 = (1..=i).map(|k| s[k].distance(s[k - 1])).sum();
            Vec2::new(TAU * s[i].x.max(0.01) * j as f32 / segs as f32, v)
        };
        out.add(&grid(&rows, true, Some(&normals), Some(&uvs)), Mat4::IDENTITY);
    }
    out
}

/// Solid cylinder about z from `z0` to `z1` with an optional rounded edge `e`.
pub fn cylinder(r: f32, z0: f32, z1: f32, e: f32, segs: usize) -> Geo {
    let mut wall = Vec::new();
    if e > 0.0 {
        wall.extend(arc(Vec2::new(r - e, z0 + e), e, -FRAC_PI_2, 0.0, 3));
        wall.extend(arc(Vec2::new(r - e, z1 - e), e, 0.0, FRAC_PI_2, 3));
    } else {
        wall.extend([Vec2::new(r, z0), Vec2::new(r, z1)]);
    }
    let bottom = vec![Vec2::new(0.0, z0), Vec2::new(r - e, z0)];
    let top = vec![Vec2::new(r - e, z1), Vec2::new(0.0, z1)];
    lathe(&[bottom, wall, top], segs)
}

/// A flat convex polygon with normal `+z` (`up`) or `-z`, as a fan around its centroid.
pub fn cap(points: &[Vec2], z: f32, up: bool) -> Geo {
    let c = points.iter().sum::<Vec2>() / points.len() as f32;
    let area: f32 =
        (0..points.len()).map(|k| points[k].perp_dot(points[(k + 1) % points.len()])).sum();
    let mut g = Geo::default();
    let nz = if up { Vec3::Z } else { -Vec3::Z };
    g.p.push(c.extend(z));
    g.uv.push(c);
    for q in points {
        g.p.push(q.extend(z));
        g.uv.push(*q);
    }
    g.n = vec![nz; g.p.len()];
    g.t = vec![Vec4::new(1.0, 0.0, 0.0, 1.0); g.p.len()];
    let m = points.len() as u32;
    for k in 0..m {
        let (a, b) = (1 + k, 1 + (k + 1) % m);
        if (area > 0.0) == up {
            g.i.extend([0, a, b]);
        } else {
            g.i.extend([0, b, a]);
        }
    }
    g
}

/// Rounded box centred at the origin. `r` is the edge radius, `s` the number of steps
/// per corner arc. Normals are exact, UVs are in metres per face.
pub fn rounded_box(size: Vec3, r: f32, s: usize) -> Geo {
    let h = size / 2.0;
    let r = r.min(h.min_element());
    let axis_samples = |h: f32| -> Vec<f32> {
        let inner = h - r;
        let mut v = Vec::new();
        for k in (0..=s).rev() {
            v.push(-inner - r * (FRAC_PI_4 * k as f32 / s as f32).tan());
        }
        for k in 0..=s {
            v.push(inner + r * (FRAC_PI_4 * k as f32 / s as f32).tan());
        }
        if inner < 1e-6 {
            v.remove(s + 1);
        }
        v
    };
    let mut g = Geo::default();
    for a in 0..3 {
        for sign in [1.0f32, -1.0] {
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            let (vb, vc) = (axis_samples(h[b]), axis_samples(h[c]));
            let mut rows = Vec::new();
            let mut nrm = Vec::new();
            for &pc in &vc {
                let (mut rp, mut rn) = (Vec::new(), Vec::new());
                for &pb in &vb {
                    let mut p = Vec3::ZERO;
                    p[a] = sign * h[a];
                    p[b] = pb;
                    p[c] = pc;
                    let inner = (h - Vec3::splat(r)).max(Vec3::ZERO);
                    let ci = p.clamp(-inner, inner);
                    let n = (p - ci).normalize_or(Vec3::ZERO);
                    rp.push(ci + n * r);
                    rn.push(n);
                }
                rows.push(rp);
                nrm.push(rn);
            }
            // Columns run along b, rows along c; b x c = +a for a, b, c cyclic.
            if sign < 0.0 {
                rows.reverse();
                nrm.reverse();
            }
            let uv = |i: usize, j: usize, _: usize| {
                let p = rows[i][j.min(rows[0].len() - 1)];
                Vec2::new(p[b], p[c])
            };
            g.add(&grid(&rows, false, Some(&nrm), Some(&uv)), Mat4::IDENTITY);
        }
    }
    g
}

/// Axis-aligned flat quad in the xy plane, facing +z, `w` along x and `h` along y.
pub fn quad(w: f32, h: f32) -> Geo {
    let (a, b) = (w / 2.0, h / 2.0);
    let rows = vec![
        vec![Vec3::new(-a, -b, 0.0), Vec3::new(a, -b, 0.0)],
        vec![Vec3::new(-a, b, 0.0), Vec3::new(a, b, 0.0)],
    ];
    let nrm = vec![vec![Vec3::Z; 2]; 2];
    let uv = |i: usize, j: usize, _: usize| Vec2::new(j as f32, 1.0 - i as f32);
    grid(&rows, false, Some(&nrm), Some(&uv))
}

/// A rounded rectangle outline, counter-clockwise, as base points with outward normals.
/// Straight sides are cut into steps of about `step` so that cut-outs can follow them.
pub struct Outline {
    pub pts: Vec<(Vec2, Vec2)>,
}

impl Outline {
    pub fn rounded_rect(hx: f32, hy: f32, rc: f32, corner_steps: usize, step: f32) -> Outline {
        let corners = [
            (Vec2::new(hx - rc, -(hy - rc)), -FRAC_PI_2),
            (Vec2::new(hx - rc, hy - rc), 0.0),
            (Vec2::new(-(hx - rc), hy - rc), FRAC_PI_2),
            (Vec2::new(-(hx - rc), -(hy - rc)), 2.0 * FRAC_PI_2),
        ];
        let arcs: Vec<Vec<(Vec2, Vec2)>> = corners
            .iter()
            .map(|(c, a0)| {
                (0..=corner_steps)
                    .map(|q| {
                        let a = a0 + FRAC_PI_2 * q as f32 / corner_steps as f32;
                        let n = Vec2::new(a.cos(), a.sin());
                        (*c + n * rc, n)
                    })
                    .collect()
            })
            .collect();
        let mut out = Vec::new();
        for k in 0..4 {
            out.extend_from_slice(&arcs[k]);
            let (p0, n0) = *arcs[k].last().unwrap();
            let (p1, _) = arcs[(k + 1) % 4][0];
            let m = (p0.distance(p1) / step).ceil() as usize;
            for q in 1..m {
                out.push((p0.lerp(p1, q as f32 / m as f32), n0));
            }
        }
        Outline { pts: out }
    }

    /// Add points just either side of the given x positions, so that a cut-out whose edge
    /// is there gets a clean vertical face.
    pub fn with_breaks(self, xs: &[f32]) -> Outline {
        let mut out = Vec::new();
        let n = self.pts.len();
        for k in 0..n {
            let (a, b) = (self.pts[k], self.pts[(k + 1) % n]);
            out.push(a);
            for &x in xs {
                let (lo, hi) = (a.0.x.min(b.0.x), a.0.x.max(b.0.x));
                if (b.0.x - a.0.x).abs() > 1e-6 && lo < x && x < hi {
                    let t = (x - a.0.x) / (b.0.x - a.0.x);
                    let dt = 1e-4 / (b.0.x - a.0.x).abs();
                    for t in [t - dt, t + dt] {
                        let t = t.clamp(0.0, 1.0);
                        out.push((a.0.lerp(b.0, t), a.1.lerp(b.1, t).normalize_or_zero()));
                    }
                }
            }
        }
        Outline { pts: out }
    }

    pub fn at_inset(&self, d: f32) -> Vec<Vec2> {
        self.pts.iter().map(|(p, n)| *p - *n * d).collect()
    }
}

/// One row of a swept profile: how far inside the outline, and how high.
/// `follow` is how much of the local floor lift (an arch cut) this row takes.
#[derive(Clone, Copy)]
pub struct Row {
    pub inset: f32,
    pub z: f32,
    pub follow: f32,
}

pub fn row(inset: f32, z: f32, follow: f32) -> Row {
    Row { inset, z, follow }
}

/// Sweep a profile around an outline. `scale(p)` scales the insets at a base point (0 to
/// make a band fade into the body, negative insets stick out), `floor(p)` raises the
/// bottom rows (arch cut-outs).
pub fn sweep(
    outline: &Outline,
    rows: &[Row],
    scale: &dyn Fn(Vec2) -> f32,
    floor: &dyn Fn(Vec2) -> f32,
) -> Geo {
    let ztop = rows.iter().map(|r| r.z).fold(f32::MIN, f32::max);
    let zbot = rows.iter().map(|r| r.z).fold(f32::MAX, f32::min);
    let g: Vec<Vec<Vec3>> = rows
        .iter()
        .map(|rw| {
            outline
                .pts
                .iter()
                .map(|(p, n)| {
                    let q = *p - *n * (rw.inset * scale(*p));
                    let lift = (floor(*p) - zbot).max(0.0) * rw.follow;
                    q.extend((rw.z + lift).min(ztop - 1e-4 * (1.0 - rw.follow)))
                })
                .collect()
        })
        .collect();
    grid(&g, true, None, None)
}
