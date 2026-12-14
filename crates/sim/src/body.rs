//! The parts table of docs/ROBOT.md. Mass, centre of mass and yaw inertia are
//! summed from it.

#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub name: &'static str,
    pub mass: f32,
    /// Box size (x, y, z), m.
    pub size: [f32; 3],
    /// Box centre relative to the robot centre at floor level, m.
    pub centre: [f32; 3],
}

/// Payload on the top deck: mass and offset of its centre from the robot centre.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Payload {
    pub mass: f32,
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    pub parts: Vec<Part>,
    pub mass: f32,
    /// Centre of mass relative to the robot centre (forward, left).
    pub com: (f32, f32),
    pub com_height: f32,
    /// Yaw inertia about the vertical axis through the centre of mass.
    pub yaw_inertia: f32,
}

impl Body {
    pub fn from_parts(parts: Vec<Part>) -> Self {
        let mass: f32 = parts.iter().map(|p| p.mass).sum();
        let moment = |k: usize| parts.iter().map(|p| p.mass * p.centre[k]).sum::<f32>() / mass;
        let (cx, cy, cz) = (moment(0), moment(1), moment(2));
        let yaw_inertia = parts
            .iter()
            .map(|p| {
                let own = p.mass / 12.0 * (p.size[0] * p.size[0] + p.size[1] * p.size[1]);
                own + p.mass * ((p.centre[0] - cx).powi(2) + (p.centre[1] - cy).powi(2))
            })
            .sum();
        Self { parts, mass, com: (cx, cy), com_height: cz, yaw_inertia }
    }

    /// FR-1 with the given wheels and payload.
    pub fn fr1(wheel_mass: f32, payload: Payload) -> Self {
        let part = |name, mass, size, centre| Part { name, mass, size, centre };
        let mut parts = vec![
            part("frame", 12.0, [0.60, 0.40, 0.18], [0.0, 0.0, 0.17]),
            part("battery", 5.80, [0.197, 0.166, 0.176], [-0.05, 0.0, 0.16]),
            part("electronics", 2.5, [0.20, 0.20, 0.08], [0.12, 0.0, 0.22]),
            part("lidar and mast", 1.2, [0.10, 0.10, 0.20], [0.20, 0.0, 0.40]),
            part("top deck", 4.0, [0.62, 0.46, 0.01], [0.0, 0.0, 0.30]),
            part("covers and bumper", 3.0, [0.72, 0.54, 0.15], [0.0, 0.0, 0.15]),
            part("payload", payload.mass, [0.40, 0.40, 0.30], [payload.x, payload.y, 0.455]),
        ];
        for (sx, sy) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            parts.push(part("drive", 1.00, [0.042, 0.162, 0.042], [0.20 * sx, 0.15 * sy, 0.10]));
            parts.push(part("wheel", wheel_mass, [0.20, 0.05, 0.20], [0.20 * sx, 0.25 * sy, 0.10]));
        }
        Self::from_parts(parts)
    }
}
