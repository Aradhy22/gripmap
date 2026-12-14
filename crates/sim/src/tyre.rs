//! Tyre: LuGre bristle friction with rolling, shared by the along, across and
//! twisting slip of the contact patch. Equations: docs/ROBOT.md.

use crate::floor::Contact;

/// Load at which the grip factors are quoted, N.
pub const REFERENCE_LOAD: f32 = 94.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TyreType {
    SoftRubber,
    Polyurethane75A,
    Polyurethane92A,
    Pneumatic,
}

impl TyreType {
    pub const ALL: [TyreType; 4] = [
        TyreType::SoftRubber,
        TyreType::Polyurethane75A,
        TyreType::Polyurethane92A,
        TyreType::Pneumatic,
    ];
}

#[derive(Clone, Debug, PartialEq)]
pub struct TyreParams {
    pub kind: TyreType,
    /// Mass of the wheel with its tyre, kg.
    pub mass: f32,
    pub width: f32,
    /// Grip relative to soft rubber on the floor's dry and wet values.
    pub dry: f32,
    pub wet: f32,
    /// Static over sliding grip.
    pub static_ratio: f32,
    pub stribeck_speed: f32,
    pub load_exponent: f32,
    /// Bristle stiffness, 1/m.
    pub sigma0: f32,
    /// Bristle damping, s/m.
    pub sigma1: f32,
    pub contact_length: f32,
    pub rolling: f32,
    /// Grip multiplier; below 1 is worn.
    pub wear: f32,
}

/// State of one contact patch, as seen by the linearisation.
#[derive(Clone, Copy, Debug)]
pub struct Patch {
    /// Friction coefficient at the reference load (see [`TyreParams::grip`]).
    pub grip: f32,
    pub load: f32,
    /// Slip speed along, across and twisting (m/s).
    pub slip: [f32; 3],
    /// Speed at which rolling carries bristles out of the patch, m/s.
    pub roll_speed: f32,
    /// Bristle deflection at the start of the step, m.
    pub bristle: [f32; 3],
}

/// `F = c s + f0` for one step, already limited to the friction limit.
#[derive(Clone, Copy, Debug, Default)]
pub struct Linear {
    pub c: f32,
    pub f0: [f32; 3],
    /// 1/D of the backward Euler bristle update; zero when there is no grip.
    pub inv_d: f32,
    /// Sliding friction coefficient at this load.
    pub mu: f32,
    /// Friction limit g N at this slip speed, N.
    pub limit: f32,
}

impl Linear {
    /// Bristle deflection at the end of the step for the final slip.
    pub fn bristle_after(&self, z0: [f32; 3], slip: [f32; 3], dt: f32) -> [f32; 3] {
        std::array::from_fn(|k| (z0[k] + dt * slip[k]) * self.inv_d)
    }

    pub fn force(&self, slip: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|k| self.c * slip[k] + self.f0[k])
    }
}

impl TyreParams {
    pub fn new(kind: TyreType) -> Self {
        // mass, dry, wet, static ratio, Stribeck speed, load exponent,
        // sigma0, sigma1, contact length, rolling
        let t = match kind {
            TyreType::SoftRubber => (1.5, 1.00, 1.00, 1.15, 0.10, 0.10, 400.0, 4.0, 0.030, 0.015),
            TyreType::Polyurethane75A => {
                (1.5, 0.85, 0.75, 1.15, 0.10, 0.10, 450.0, 4.0, 0.028, 0.012)
            }
            TyreType::Polyurethane92A => {
                (1.5, 0.70, 0.55, 1.10, 0.10, 0.05, 700.0, 4.0, 0.020, 0.008)
            }
            TyreType::Pneumatic => (1.3, 0.95, 1.05, 1.10, 0.15, 0.10, 150.0, 5.0, 0.060, 0.020),
        };
        Self {
            kind,
            mass: t.0,
            width: 0.05,
            dry: t.1,
            wet: t.2,
            static_ratio: t.3,
            stribeck_speed: t.4,
            load_exponent: t.5,
            sigma0: t.6,
            sigma1: t.7,
            contact_length: t.8,
            rolling: t.9,
            wear: 1.0,
        }
    }

    /// Effective radius of the contact patch for twisting.
    pub fn patch_radius(&self) -> f32 {
        (self.contact_length + self.width) / 6.0
    }

    /// Rate at which rolling carries bristles out of the patch, per metre.
    pub fn rolling_rate(&self) -> f32 {
        7.0 / (6.0 * self.contact_length)
    }

    /// Dry-to-wet blend of floor and tyre, times wear.
    pub fn grip(&self, contact: &Contact) -> f32 {
        let dry = contact.mu_dry * self.dry;
        let wet = contact.mu_wet * self.wet;
        (dry + (wet - dry) * contact.wetness) * self.wear
    }

    /// Sliding friction coefficient at a given load.
    pub fn sliding_mu(&self, grip: f32, load: f32) -> f32 {
        grip * (load.max(1.0) / REFERENCE_LOAD).powf(-self.load_exponent)
    }

    /// Friction coefficient at slip speed `speed`, with the Stribeck peak.
    pub fn friction(&self, mu: f32, speed: f32) -> f32 {
        mu * (1.0 + (self.static_ratio - 1.0) * (-speed / self.stribeck_speed).exp())
    }

    /// Linearise the bristle force for one backward Euler step. `|s|`, `g` and
    /// the limiting factor come from the slip in `patch`.
    pub fn linearise(&self, patch: &Patch, dt: f32) -> Linear {
        let mu = self.sliding_mu(patch.grip, patch.load.max(0.0));
        self.linearise_with(patch, mu, dt)
    }

    /// [`TyreParams::linearise`] with the sliding friction coefficient `mu` of
    /// the patch's grip and load already worked out. It does not change from
    /// one pass of the solver to the next.
    pub fn linearise_with(&self, patch: &Patch, mu: f32, dt: f32) -> Linear {
        let load = patch.load.max(0.0);
        let [s0, s1, s2] = patch.slip;
        let speed = (s0 * s0 + s1 * s1 + s2 * s2).sqrt();
        let g = self.friction(mu, speed);
        let limit = g * load;
        if limit < 1e-6 {
            return Linear { mu, ..Linear::default() };
        }
        let a = self.sigma0 + self.sigma1 / dt;
        let d = 1.0 + dt * (self.sigma0 * speed / g + self.rolling_rate() * patch.roll_speed);
        let mut c = load * a * dt / d;
        let k0 = load * (a / d - self.sigma1 / dt);
        let mut f0 = patch.bristle.map(|z| k0 * z);
        let f: [f32; 3] = std::array::from_fn(|k| c * patch.slip[k] + f0[k]);
        let force = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        if force > limit {
            let scale = limit / force;
            c *= scale;
            f0 = f0.map(|x| x * scale);
        }
        Linear { c, f0, inv_d: 1.0 / d, mu, limit }
    }
}
