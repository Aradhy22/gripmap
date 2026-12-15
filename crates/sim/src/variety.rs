//! Everything random about a world comes from one seed: the world seed gives
//! the hall, the floor and the spills, and the robot seed (from the world seed
//! and the robot's index) gives one robot, so that robot 7 of world 12 can be
//! recreated alone. Ranges are in docs/FLEET.md.

use crate::floor::{Floor, Surface};
use crate::motor::MotorTrim;
use crate::rng::Rng;
use crate::robot::RobotParams;
use crate::sensors::Imu;
use crate::tyre::TyreType;

/// Which set of worlds. `Train` and `Test` never share a world seed.
/// `Harder` worlds are test worlds drawn from harder ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Test,
    Harder,
}

/// SplitMix64 finaliser: a good hash of one `u64`.
pub fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Seed of world `index` of a split. The lowest bit tells training worlds (0)
/// from test worlds (1), so the two can never coincide.
pub fn world_seed(base: u64, split: Split, index: u64) -> u64 {
    let h = mix(mix(base) ^ index);
    (h & !1) | (split != Split::Train) as u64
}

/// Seed of robot `index` in a world.
pub fn robot_seed(world_seed: u64, index: usize) -> u64 {
    mix(world_seed ^ mix(0x0B07 + index as u64))
}

/// Seed for the hall, the floor and the spills of a world.
pub fn hall_seed(world_seed: u64) -> u64 {
    mix(world_seed ^ 0x4841_4C4C)
}
pub fn floor_seed(world_seed: u64) -> u64 {
    mix(world_seed ^ 0x464C_4F52)
}
pub fn spill_seed(world_seed: u64) -> u64 {
    mix(world_seed ^ 0x5350_494C)
}
pub fn place_seed(world_seed: u64) -> u64 {
    mix(world_seed ^ 0x504C_4143)
}

/// Seconds between spills, and their radius, m.
pub const SPILL_INTERVAL: (f32, f32) = (20.0, 120.0);
pub const SPILL_RADIUS: (f32, f32) = (0.3, 1.2);

/// One robot's randomised parameters and the things around the physics.
#[derive(Clone, Debug, PartialEq)]
pub struct RobotSpec {
    pub params: RobotParams,
    /// Command delay in physics steps (1 ms each).
    pub delay_steps: usize,
    /// Battery state of charge at the start.
    pub charge: f64,
    pub imu: Imu,
}

/// The robot with this index in the world with this seed.
pub fn robot_spec(world_seed: u64, index: usize, split: Split) -> RobotSpec {
    let mut rng = Rng::new(robot_seed(world_seed, index));
    let mut imu_rng = Rng::new(rng.next_u64());
    sample_robot(split, &mut || rng.unit(), &mut imu_rng)
}

/// Draw a robot from the unit-interval numbers `unit` returns, `[0, 1)`.
/// The number and order of draws is fixed; tests drive it with extreme values.
pub fn sample_robot(split: Split, unit: &mut impl FnMut() -> f32, imu_rng: &mut Rng) -> RobotSpec {
    let mut range = |lo: f32, hi: f32| lo + (hi - lo) * unit();
    let harder = split == Split::Harder;

    let has_payload = range(0.0, 1.0) >= 0.3 || harder;
    let payload_mass = if harder { range(30.0, 50.0) } else { range(2.0, 40.0) };
    let (px, py) = (range(-0.08, 0.08), range(-0.08, 0.08));
    let kind = TyreType::ALL[(range(0.0, 4.0) as usize).min(3)];
    let wear = if harder { range(0.6, 0.75) } else { range(0.75, 1.05) };
    let bristle = range(0.5, 2.0);
    let rolling = range(0.6, 1.6);
    let static_ratio = range(1.0, 1.25);
    let radius = 1.0 + range(-0.02, 0.02);
    let kt = [range(0.95, 1.05), range(0.95, 1.05)];
    let res = [range(0.9, 1.1), range(0.9, 1.1)];
    let efficiency = range(0.62, 0.80);
    let drag = range(0.5, 2.0);
    let charge = range(0.25, 1.0);
    let delay_ms = if harder { range(60.0, 100.0) } else { range(0.0, 60.0) };

    let mut params = RobotParams::fr1().with_tyre(kind);
    if has_payload {
        params = params.with_payload(payload_mass, px, py);
    }
    params.tyre.wear = wear;
    params.tyre.sigma0 *= bristle;
    params.tyre.rolling *= rolling;
    params.tyre.static_ratio = static_ratio;
    params.wheel_radius = params.nominal_wheel_radius * radius;
    for (wheel, trim) in params.motor_trim.iter_mut().enumerate() {
        let side = wheel & 1;
        *trim = MotorTrim { torque: kt[side], resistance: res[side] };
    }
    params.gear.efficiency = efficiency;
    params.gear.drag *= drag;
    RobotSpec {
        params,
        delay_steps: delay_ms as usize,
        charge: charge as f64,
        imu: Imu::new(1.0 / crate::CONTROL_STEP, imu_rng),
    }
}

/// How a world's floor differs from the defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloorSpec {
    /// Grip factor per surface, in the order of [`Surface::ALL`].
    pub grip_scale: [f32; 4],
    pub drying_time: f32,
}

pub fn floor_spec(world_seed: u64, split: Split) -> FloorSpec {
    let mut rng = Rng::new(floor_seed(world_seed));
    let (lo, hi) = if split == Split::Harder { (0.65, 0.8) } else { (0.8, 1.2) };
    FloorSpec {
        grip_scale: std::array::from_fn(|_| rng.range(lo, hi)),
        drying_time: rng.range(60.0, 600.0),
    }
}

/// The floor of a world: mixed surfaces, with this world's grip and drying.
pub fn make_floor(size: (f32, f32), world_seed: u64, split: Split) -> Floor {
    make_floor_with(size, world_seed, split, true)
}

/// [`make_floor`], without the puddles at time zero if `puddles` is false.
pub fn make_floor_with(size: (f32, f32), world_seed: u64, split: Split, puddles: bool) -> Floor {
    let mut floor = Floor::random_with(size.0, size.1, floor_seed(world_seed) ^ 1, puddles);
    let spec = floor_spec(world_seed, split);
    for (surface, scale) in Surface::ALL.into_iter().zip(spec.grip_scale) {
        floor.set_grip_scale(surface, scale);
    }
    floor.drying_time = spec.drying_time;
    floor
}
