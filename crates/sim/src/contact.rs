//! Contact between oriented boxes: robots with their rubber bumpers, solids
//! and walls. A spring and damper along the normal of the separating-axis
//! test, Coulomb friction along the tangent, all from the state at the start
//! of the step.
//!
//! The manifold is the reference face of one box and the incident edge of the
//! other, clipped to the reference face: one or two points. Each point takes a
//! share of the stiffness and damping in proportion to its penetration, so a
//! flat contact has the same total stiffness as a point contact, and a flat
//! contact that tilts until one point lifts off hands its whole stiffness to
//! the other without a jump in the force.

use crate::hall::{ROBOT_HALF, Rect};
use crate::robot::Robot;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactParams {
    /// Normal stiffness for the whole contact, N/m.
    pub stiffness: f32,
    /// Normal damping for the whole contact, N s/m.
    pub damping: f32,
    /// Friction coefficient of the bumper.
    pub friction: f32,
    /// Height of the bumper above the floor, m.
    pub bumper_height: f32,
    /// Sliding speed at which friction reaches its full value, m/s.
    pub slip_speed: f32,
}

impl Default for ContactParams {
    fn default() -> Self {
        Self {
            stiffness: 200e3,
            damping: 2e3,
            friction: 0.5,
            bumper_height: 0.12,
            slip_speed: 0.01,
        }
    }
}

/// A box in the world with its motion: everything contact needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body2 {
    /// Centre of the box.
    pub x: f32,
    pub y: f32,
    pub cos: f32,
    pub sin: f32,
    pub half: (f32, f32),
    /// Centre of mass and its velocity, and the yaw rate.
    pub com: (f32, f32),
    pub vel: (f32, f32),
    pub omega: f32,
    /// Zero for something fixed.
    pub inv_mass: f32,
    pub inv_inertia: f32,
}

impl Body2 {
    pub fn fixed(rect: &Rect) -> Self {
        let (cx, cy) = rect.centre();
        let (w, h) = rect.size();
        Self {
            x: cx,
            y: cy,
            cos: 1.0,
            sin: 0.0,
            half: (w / 2.0, h / 2.0),
            com: (cx, cy),
            vel: (0.0, 0.0),
            omega: 0.0,
            inv_mass: 0.0,
            inv_inertia: 0.0,
        }
    }

    pub fn of_robot(robot: &Robot) -> Self {
        let (s, c) = robot.yaw.sin_cos();
        let (vx, vy) = robot.com_velocity();
        Self {
            x: robot.x,
            y: robot.y,
            cos: c,
            sin: s,
            half: ROBOT_HALF,
            com: robot.com_world(),
            vel: (c * vx - s * vy, s * vx + c * vy),
            omega: robot.yaw_rate,
            inv_mass: 1.0 / robot.params.body.mass,
            inv_inertia: 1.0 / robot.params.body.yaw_inertia,
        }
    }

    fn axis(&self, k: usize) -> (f32, f32) {
        if k == 0 { (self.cos, self.sin) } else { (-self.sin, self.cos) }
    }

    fn half_along(&self, k: usize) -> f32 {
        if k == 0 { self.half.0 } else { self.half.1 }
    }

    /// Half extent of the box along a unit vector.
    fn reach(&self, a: (f32, f32)) -> f32 {
        self.half.0 * (a.0 * self.cos + a.1 * self.sin).abs()
            + self.half.1 * (-a.0 * self.sin + a.1 * self.cos).abs()
    }
}

/// Up to two contact points between boxes `a` and `b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Manifold {
    /// Unit normal from `a` towards `b`.
    pub normal: (f32, f32),
    pub count: usize,
    pub points: [(f32, f32); 2],
    /// Penetration at each point, m.
    pub depth: [f32; 2],
}

/// A box with the larger penetration axis is only chosen over `a` if it is
/// clearly smaller; this keeps the normal from flickering between two nearly
/// equal axes.
const AXIS_BIAS: f32 = 0.98;

/// Separating-axis test and contact points of two boxes; `None` if apart.
pub fn manifold(a: &Body2, b: &Body2) -> Option<Manifold> {
    let d = (b.x - a.x, b.y - a.y);
    let mut best = [(f32::INFINITY, 0usize); 2];
    for k in 0..4 {
        let (boxed, axis) = if k < 2 { (0, a.axis(k)) } else { (1, b.axis(k - 2)) };
        let overlap = a.reach(axis) + b.reach(axis) - (d.0 * axis.0 + d.1 * axis.1).abs();
        if overlap <= 0.0 {
            return None;
        }
        if overlap < best[boxed].0 {
            best[boxed] = (overlap, k % 2);
        }
    }
    let use_b = best[1].0 < AXIS_BIAS * best[0].0 - 5e-4;
    let (reference, incident) = if use_b { (b, a) } else { (a, b) };
    let (overlap, ref_axis) = if use_b { best[1] } else { best[0] };
    // Normal from the reference box towards the incident one.
    let axis = reference.axis(ref_axis);
    let toward = if use_b { (-d.0, -d.1) } else { d };
    let sign = if toward.0 * axis.0 + toward.1 * axis.1 < 0.0 { -1.0 } else { 1.0 };
    let n = (axis.0 * sign, axis.1 * sign);
    let tangent = (-n.1, n.0);
    let href = reference.half_along(ref_axis);
    let htan = reference.half_along(1 - ref_axis);

    // Incident face: the one pointing most against the normal.
    let dots = [incident.axis(0).0 * n.0 + incident.axis(0).1 * n.1, {
        let v = incident.axis(1);
        v.0 * n.0 + v.1 * n.1
    }];
    let face = if dots[0].abs() >= dots[1].abs() { 0 } else { 1 };
    let edge = 1 - face;
    let fa = incident.axis(face);
    let fs = if dots[face] > 0.0 { -1.0 } else { 1.0 };
    let ea = incident.axis(edge);
    let (hf, he) = (incident.half_along(face), incident.half_along(edge));
    let centre = (incident.x + fa.0 * fs * hf, incident.y + fa.1 * fs * hf);
    let mut p = [
        (centre.0 - ea.0 * he, centre.1 - ea.1 * he),
        (centre.0 + ea.0 * he, centre.1 + ea.1 * he),
    ];
    // Clip the incident edge to the sides of the reference face.
    let along = |q: (f32, f32)| (q.0 - reference.x) * tangent.0 + (q.1 - reference.y) * tangent.1;
    let (s0, s1) = (along(p[0]), along(p[1]));
    let original = p;
    let lerp = |t: f32| (p[0].0 + (p[1].0 - p[0].0) * t, p[0].1 + (p[1].1 - p[0].1) * t);
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    if s1 != s0 {
        let hit = |s: f32| (s - s0) / (s1 - s0);
        let (lo, hi) = (hit(-htan), hit(htan));
        t0 = t0.max(lo.min(hi));
        t1 = t1.min(lo.max(hi));
    } else if s0.abs() > htan {
        t0 = 1.0;
        t1 = 0.0;
    }
    let mut points = [(0.0, 0.0); 2];
    let mut depth = [0.0; 2];
    let mut count = 0;
    if t0 <= t1 {
        p = [lerp(t0), lerp(t1)];
        for q in p {
            let inside = (q.0 - reference.x) * n.0 + (q.1 - reference.y) * n.1;
            let pen = href - inside;
            if pen > 0.0 && count < 2 {
                // Halfway between the vertex and the reference face.
                points[count] = (q.0 + n.0 * pen / 2.0, q.1 + n.1 * pen / 2.0);
                depth[count] = pen;
                count += 1;
            }
        }
    }
    if count == 0 {
        // The clip took everything: use the incident corner nearest the face.
        let corner = if s0.abs() <= s1.abs() { original[0] } else { original[1] };
        points[0] = corner;
        depth[0] = overlap;
        count = 1;
    }
    let normal = if use_b { (-n.0, -n.1) } else { n };
    Some(Manifold { normal, count, points, depth })
}

/// What a contact does to the two bodies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Response {
    /// Force on `b`, N, world frame. The force on `a` is its negative.
    pub force_on_b: (f32, f32),
    /// Moments of the contact forces about each body's centre of mass.
    pub moment_a: f32,
    pub moment_b: f32,
    /// Total normal force, N, and the deepest penetration, m.
    pub normal_force: f32,
    pub depth: f32,
    /// Normal from `a` to `b`.
    pub normal: (f32, f32),
}

fn cross(a: (f32, f32), b: (f32, f32)) -> f32 {
    a.0 * b.1 - a.1 * b.0
}

/// Forces between two boxes for a step of `dt`, from their state now.
pub fn respond(a: &Body2, b: &Body2, params: &ContactParams, dt: f32) -> Option<Response> {
    let m = manifold(a, b)?;
    let n = m.normal;
    let t = (-n.1, n.0);
    let total_depth: f32 = m.depth[..m.count].iter().sum();
    let mut out = Response {
        force_on_b: (0.0, 0.0),
        moment_a: 0.0,
        moment_b: 0.0,
        normal_force: 0.0,
        depth: m.depth[..m.count].iter().copied().fold(0.0, f32::max),
        normal: n,
    };
    for i in 0..m.count {
        let p = m.points[i];
        let w = m.depth[i] / total_depth;
        let ra = (p.0 - a.com.0, p.1 - a.com.1);
        let rb = (p.0 - b.com.0, p.1 - b.com.1);
        let va = (a.vel.0 - a.omega * ra.1, a.vel.1 + a.omega * ra.0);
        let vb = (b.vel.0 - b.omega * rb.1, b.vel.1 + b.omega * rb.0);
        let v = (vb.0 - va.0, vb.1 - va.1);
        let vn = v.0 * n.0 + v.1 * n.1;
        let vt = v.0 * t.0 + v.1 * t.1;
        // A rubber bumper cannot pull.
        let fn_ = (w * (params.stiffness * m.depth[i] - params.damping * vn)).max(0.0);
        // Friction is held to half of the force that would stop the sliding
        // within one step, so that it never overshoots.
        let (rat, rbt) = (cross(ra, t), cross(rb, t));
        let eff =
            1.0 / (a.inv_mass + b.inv_mass + rat * rat * a.inv_inertia + rbt * rbt * b.inv_inertia);
        let limit = params.friction * fn_;
        let smooth = (vt / params.slip_speed).clamp(-1.0, 1.0);
        let cap = 0.5 * w * eff * vt.abs() / dt;
        let ft = -(limit * smooth.abs()).min(cap) * smooth.signum();
        let f = (fn_ * n.0 + ft * t.0, fn_ * n.1 + ft * t.1);
        out.force_on_b.0 += f.0;
        out.force_on_b.1 += f.1;
        out.moment_a -= cross(ra, f);
        out.moment_b += cross(rb, f);
        out.normal_force += fn_;
    }
    Some(out)
}
