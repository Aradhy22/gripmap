//! Motor, gearhead and driver: parameters, per-wheel state, and the current
//! the driver can deliver.

#[derive(Clone, Debug, PartialEq)]
pub struct MotorParams {
    /// Torque constant = back-EMF constant, Nm/A.
    pub torque_constant: f32,
    /// Terminal resistance at 25 C, ohm.
    pub resistance_25: f32,
    pub no_load_current: f32,
    /// Continuous current rating, A.
    pub continuous_current: f32,
    pub rotor_inertia: f32,
    /// Thermal resistances winding-housing and housing-ambient, K/W.
    pub r_winding_housing: f32,
    pub r_housing_ambient: f32,
    /// Heat capacities, J/K.
    pub c_winding: f32,
    pub c_housing: f32,
    pub max_winding_temp: f32,
    pub copper_coefficient: f32,
    pub ambient_temp: f32,
    /// Encoder lines per motor turn (counted x4).
    pub encoder_lines: f32,
}

impl MotorParams {
    /// maxon RE 40, 148867.
    pub fn re40() -> Self {
        Self {
            torque_constant: 0.0302,
            resistance_25: 0.299,
            no_load_current: 0.137,
            continuous_current: 6.0,
            rotor_inertia: 1.42e-5,
            r_winding_housing: 1.9,
            r_housing_ambient: 4.7,
            c_winding: 41.5 / 1.9,
            // The motor's time constant covers winding and housing together.
            c_housing: 809.0 / 4.7 - 41.5 / 1.9,
            max_winding_temp: 155.0,
            copper_coefficient: 0.0039,
            ambient_temp: 25.0,
            encoder_lines: 500.0,
        }
    }

    /// The same motor with its torque constant and resistance scaled.
    pub fn trimmed(&self, trim: MotorTrim) -> Self {
        Self {
            torque_constant: self.torque_constant * trim.torque,
            resistance_25: self.resistance_25 * trim.resistance,
            ..self.clone()
        }
    }

    pub fn resistance(&self, winding_temp: f32) -> f32 {
        self.resistance_25 * (1.0 + self.copper_coefficient * (winding_temp - 25.0))
    }
}

/// Factors on one motor's torque constant and terminal resistance. The two
/// sides of a robot may carry motors from different batches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorTrim {
    pub torque: f32,
    pub resistance: f32,
}

impl MotorTrim {
    pub const NONE: MotorTrim = MotorTrim { torque: 1.0, resistance: 1.0 };
}

#[derive(Clone, Debug, PartialEq)]
pub struct GearParams {
    pub ratio: f32,
    pub efficiency: f32,
    pub continuous_torque: f32,
    pub intermittent_torque: f32,
    /// Total backlash, rad.
    pub backlash: f32,
    /// Inertia at the motor shaft.
    pub inertia: f32,
    /// Torsional stiffness and damping at the output.
    pub stiffness: f32,
    pub damping: f32,
    /// Constant drag at the output, besides the motor's, Nm.
    pub drag: f32,
}

impl GearParams {
    /// maxon GP 42 C, 203120.
    pub fn gp42c() -> Self {
        Self {
            ratio: 343.0 / 8.0,
            efficiency: 0.72,
            continuous_torque: 15.0,
            intermittent_torque: 22.5,
            backlash: 1.0f32.to_radians(),
            inertia: 1.5e-6,
            stiffness: 3000.0,
            damping: 2.5,
            drag: 0.15,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DriverParams {
    /// Configured current limit, A.
    pub current_limit: f32,
    /// Winding temperature at which the limit starts to fall; it reaches zero
    /// at the motor's maximum.
    pub derate_start: f32,
    /// Output voltage as a fraction of battery voltage.
    pub voltage_fraction: f32,
}

impl DriverParams {
    /// maxon ESCON 70/10.
    pub fn escon() -> Self {
        Self { current_limit: 15.0, derate_start: 130.0, voltage_fraction: 0.95 }
    }

    /// Current limit at a winding temperature.
    pub fn limit(&self, motor: &MotorParams, winding_temp: f32) -> f32 {
        let span = motor.max_winding_temp - self.derate_start;
        self.current_limit * ((motor.max_winding_temp - winding_temp) / span).clamp(0.0, 1.0)
    }
}

/// What one wheel's motor did during the last step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorState {
    /// Winding current, A.
    pub current: f32,
    /// Terminal voltage, V.
    pub voltage: f32,
    /// Torque transmitted to the wheel through the gearbox, Nm.
    pub torque: f32,
    /// Speed of the gearbox input at the output shaft, rad/s.
    pub speed: f32,
    /// Shaft twist (motor side minus wheel side), rad.
    pub twist: f32,
    /// `|current|` as a fraction of the continuous rating.
    pub load: f32,
    /// Temperatures, C. Double precision: one 1 ms step of a 40 s time constant
    /// is below what an f32 near 100 C can resolve.
    pub winding_temp: f64,
    pub housing_temp: f64,
}

impl MotorState {
    pub fn cold(motor: &MotorParams) -> Self {
        Self {
            current: 0.0,
            voltage: 0.0,
            torque: 0.0,
            speed: 0.0,
            twist: 0.0,
            load: 0.0,
            winding_temp: motor.ambient_temp as f64,
            housing_temp: motor.ambient_temp as f64,
        }
    }

    /// Advance the two-node thermal model by `dt`.
    pub fn heat(&mut self, motor: &MotorParams, current: f32, dt: f32) {
        let (tw, th) = (self.winding_temp, self.housing_temp);
        let power = (current * current * motor.resistance(tw as f32)) as f64;
        let to_housing = (tw - th) / motor.r_winding_housing as f64;
        let to_ambient = (th - motor.ambient_temp as f64) / motor.r_housing_ambient as f64;
        self.winding_temp += (power - to_housing) / motor.c_winding as f64 * dt as f64;
        self.housing_temp += (to_housing - to_ambient) / motor.c_housing as f64 * dt as f64;
    }
}

/// The motor torque at the output shaft as a function of the speed: `u0 + u1 wm`.
/// `u1` is non-zero only when the driver runs out of voltage.
#[derive(Clone, Copy, Debug, Default)]
pub struct Drive {
    pub current: f32,
    pub u0: f32,
    pub u1: f32,
    /// Losses that oppose the motor's motion, Nm: no-load, drag and gear efficiency.
    pub friction: f32,
}

/// Current from a demand: limited by the driver, and so that the terminal
/// voltage stays within `v_max`. `speed` is the output-shaft speed.
pub struct Drivetrain<'a> {
    pub motor: &'a MotorParams,
    pub gear: &'a GearParams,
}

impl Drivetrain<'_> {
    /// Output-shaft torque per amp (and back-EMF per rad/s).
    pub fn gain(&self) -> f32 {
        self.motor.torque_constant * self.gear.ratio
    }

    pub fn drive(&self, demand: f32, limit: f32, resistance: f32, v_max: f32, speed: f32) -> Drive {
        let k = self.gain();
        let wanted = demand.clamp(-limit, limit);
        let (hi, lo) = ((v_max - k * speed) / resistance, (-v_max - k * speed) / resistance);
        // Past the voltage limit the current is not limited by the driver, even
        // beyond its rating: a wheel driven faster than the battery allows pushes
        // current back through the bridge diodes.
        let (current, u0, u1) = if wanted > hi {
            (hi, k * v_max / resistance, -k * k / resistance)
        } else if wanted < lo {
            (lo, -k * v_max / resistance, -k * k / resistance)
        } else {
            (wanted, k * wanted, 0.0)
        };
        let friction = k * self.motor.no_load_current
            + self.gear.drag
            + (1.0 - self.gear.efficiency) * k * current.abs();
        Drive { current, u0, u1, friction }
    }
}
