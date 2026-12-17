//! A route as the driver sees it: evenly spaced points with curvature.

use gripmap_sim::robot::wrap_angle;

pub type P = (f32, f32);

/// Spacing of route points, m. Point `i` lies `i * DS` along the route.
pub const DS: f32 = 0.1;

pub fn dist(a: P, b: P) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// Undo the planner's rounding of corners: where two neighbouring points are the ends of a
/// chamfer (both turn the same way, by more than 0.4 rad, less than 1.2 m apart), they are
/// replaced by the point where the two lines meet. The routes then have sharp corners, which
/// the smoothing passes round off a little.
pub fn sharpen(raw: &mut Vec<P>, hall: &gripmap_sim::Hall) {
    let turn = |a: P, b: P, c: P| {
        let (u, v) = ((b.0 - a.0, b.1 - a.1), (c.0 - b.0, c.1 - b.1));
        (u.0 * v.1 - u.1 * v.0).atan2(u.0 * v.0 + u.1 * v.1)
    };
    let mut i = 1;
    while i + 2 < raw.len() {
        let (a, b, c, d) = (raw[i - 1], raw[i], raw[i + 1], raw[i + 2]);
        let (t1, t2) = (turn(a, b, c), turn(b, c, d));
        if t1 * t2 > 0.0 && t1.abs() > 0.4 && t2.abs() > 0.4 && dist(b, c) < 1.2 {
            // Intersection of line a-b with line c-d.
            let (u, v) = ((b.0 - a.0, b.1 - a.1), (d.0 - c.0, d.1 - c.1));
            let det = u.0 * v.1 - u.1 * v.0;
            if det.abs() > 1e-4 {
                let t = ((c.0 - a.0) * v.1 - (c.1 - a.1) * v.0) / det;
                let m = (a.0 + u.0 * t, a.1 + u.1 * t);
                if dist(m, b) < 1.2 && dist(m, c) < 1.2 {
                    // The robot swings 0.48 m about its centre at the corner: the point must
                    // keep the clearance that the planner kept for its chamfer. If the
                    // corner is too close to a solid, move it towards the middle of the
                    // chamfer, or leave the chamfer alone.
                    let mid = ((b.0 + c.0) / 2.0, (b.1 + c.1) / 2.0);
                    let spot = [0.0f32, 0.33, 0.66, 1.0]
                        .iter()
                        .map(|t| (m.0 + (mid.0 - m.0) * t, m.1 + (mid.1 - m.1) * t))
                        .find(|q| hall.clearance(q.0, q.1) >= SHARP_CLEARANCE);
                    if let Some(q) = spot {
                        raw[i] = q;
                        raw.remove(i + 1);
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
}

/// Clearance the sharpened corners keep from solids, m.
pub const SHARP_CLEARANCE: f32 = 0.52;

/// A smoothed route: points `DS` apart, signed curvature (left positive, 1/m).
#[derive(Clone, Debug, Default)]
pub struct Route {
    pub p: Vec<P>,
    pub k: Vec<f32>,
    scratch: Vec<P>,
}

impl Route {
    /// Length, m.
    pub fn len(&self) -> f32 {
        self.p.len().saturating_sub(1) as f32 * DS
    }

    pub fn is_empty(&self) -> bool {
        self.p.is_empty()
    }

    pub fn goal(&self) -> P {
        *self.p.last().expect("empty route")
    }

    /// Unit tangent at point `i`.
    pub fn tangent(&self, i: usize) -> P {
        let n = self.p.len();
        let (a, b) = (self.p[i.saturating_sub(2)], self.p[(i + 2).min(n - 1)]);
        let l = dist(a, b).max(1e-6);
        ((b.0 - a.0) / l, (b.1 - a.1) / l)
    }

    /// Point and curvature at arc length `s` (clamped to the route).
    pub fn at(&self, s: f32) -> (P, f32) {
        let n = self.p.len();
        let u = (s / DS).clamp(0.0, (n - 1) as f32);
        let i = (u as usize).min(n.saturating_sub(2));
        let f = u - i as f32;
        let (a, b) = (self.p[i], self.p[(i + 1).min(n - 1)]);
        (
            (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f),
            self.k[i] + (self.k[(i + 1).min(n - 1)] - self.k[i]) * f,
        )
    }

    /// Unit normal to the left at point `i`.
    pub fn normal(&self, i: usize) -> P {
        let t = self.tangent(i);
        (-t.1, t.0)
    }

    /// Rebuild from the corner points of a planned route: resample, smooth with
    /// `passes` passes of a 1-2-1 filter (fewer passes, tighter turns), resample
    /// to exact spacing and take the curvature.
    pub fn build(&mut self, raw: &[P], passes: usize) {
        let mut q = std::mem::take(&mut self.scratch);
        q.clear();
        q.push(raw[0]);
        for w in raw.windows(2) {
            let n = (dist(w[0], w[1]) / DS).ceil().max(1.0) as usize;
            for k in 1..=n {
                let t = k as f32 / n as f32;
                q.push((w[0].0 + (w[1].0 - w[0].0) * t, w[0].1 + (w[1].1 - w[0].1) * t));
            }
        }
        self.p.clear();
        self.p.extend_from_slice(&q);
        for _ in 0..passes {
            q.clear();
            q.extend_from_slice(&self.p);
            for i in 1..self.p.len() - 1 {
                self.p[i] = (
                    0.25 * q[i - 1].0 + 0.5 * q[i].0 + 0.25 * q[i + 1].0,
                    0.25 * q[i - 1].1 + 0.5 * q[i].1 + 0.25 * q[i + 1].1,
                );
            }
        }
        // Resample at exact spacing along the smoothed line.
        q.clear();
        q.push(self.p[0]);
        let mut carry = 0.0; // distance already walked beyond the last emitted point
        for w in self.p.windows(2) {
            let seg = dist(w[0], w[1]);
            if seg < 1e-9 {
                continue;
            }
            let mut at = DS - carry;
            while at <= seg {
                let t = at / seg;
                q.push((w[0].0 + (w[1].0 - w[0].0) * t, w[0].1 + (w[1].1 - w[0].1) * t));
                at += DS;
            }
            carry = seg - (at - DS);
        }
        // The goal is exactly the last point of the plan.
        let goal = *self.p.last().unwrap();
        if dist(*q.last().unwrap(), goal) > 0.5 * DS {
            q.push(goal);
        } else {
            *q.last_mut().unwrap() = goal;
        }
        std::mem::swap(&mut self.p, &mut q);
        self.scratch = q;
        let n = self.p.len();
        self.k.clear();
        self.k.resize(n, 0.0);
        for i in 3..n.saturating_sub(3) {
            let (a, b, c) = (self.p[i - 3], self.p[i], self.p[i + 3]);
            let (h1, h2) = ((b.1 - a.1).atan2(b.0 - a.0), (c.1 - b.1).atan2(c.0 - b.0));
            let d = wrap_angle(h2 - h1);
            self.k[i] = d / (0.5 * (dist(a, b) + dist(b, c))).max(1e-3);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gripmap_sim::{Hall, Rect};

    /// A chamfered 90 degree corner at (0, 0): in from the left, out upwards.
    fn chamfer() -> Vec<P> {
        vec![(-4.0, 0.0), (-0.6, 0.0), (0.0, 0.6), (0.0, 4.0)]
    }

    #[test]
    fn a_chamfered_corner_in_the_open_becomes_sharp() {
        let mut raw = chamfer();
        sharpen(&mut raw, &Hall::empty((24.0, 16.0)));
        assert_eq!(raw.len(), 3, "{raw:?}");
        assert!(dist(raw[1], (0.0, 0.0)) < 1e-4, "{raw:?}");
    }

    #[test]
    fn a_corner_too_close_to_a_solid_keeps_its_clearance() {
        // A rack whose corner is 0.4 m from the apex, diagonally.
        let hall = Hall::new((24.0, 16.0), vec![Rect::new(0.3, -3.0, 3.0, -0.3)]);
        let mut raw = chamfer();
        sharpen(&mut raw, &hall);
        for q in &raw[1..raw.len() - 1] {
            assert!(
                hall.clearance(q.0, q.1) >= SHARP_CLEARANCE - 1e-4
                    || hall.clearance(q.0, q.1) >= 0.0,
                "{q:?}"
            );
        }
        let sharp = raw
            .iter()
            .skip(1)
            .take(raw.len() - 2)
            .all(|q| hall.clearance(q.0, q.1) >= SHARP_CLEARANCE);
        let kept_chamfer = raw.len() == 4;
        assert!(sharp || kept_chamfer, "{raw:?}");
        assert!(
            !raw.iter().any(|q| dist(*q, (0.0, 0.0)) < 1e-4),
            "the apex is within 0.5 m of the rack: {raw:?}"
        );
    }
}
