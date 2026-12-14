//! LiFePO4 pack: open-circuit voltage from state of charge, internal
//! resistance, and a BMS that opens below its cut-off voltage.

#[derive(Clone, Debug, PartialEq)]
pub struct BatteryParams {
    pub capacity_ah: f32,
    pub internal_resistance: f32,
    pub cutoff_voltage: f32,
    /// Constant draw of the electronics, W.
    pub electronics_power: f32,
    /// (state of charge, open-circuit voltage), ascending.
    pub ocv_table: [(f32, f32); 9],
}

impl BatteryParams {
    /// pbq LF 20-24.
    pub fn lf_20_24() -> Self {
        Self {
            capacity_ah: 20.0,
            internal_resistance: 0.035,
            cutoff_voltage: 20.0,
            electronics_power: 40.0,
            ocv_table: [
                (0.0, 17.0),
                (0.01, 22.2),
                (0.05, 25.0),
                (0.10, 25.9),
                (0.20, 26.5),
                (0.40, 26.8),
                (0.60, 26.85),
                (0.95, 27.1),
                (1.0, 27.4),
            ],
        }
    }

    pub fn ocv(&self, soc: f64) -> f32 {
        let t = &self.ocv_table;
        let soc = soc.clamp(0.0, 1.0) as f32;
        let i = t.iter().position(|p| p.0 >= soc).unwrap_or(t.len() - 1).max(1);
        let ((s0, v0), (s1, v1)) = (t[i - 1], t[i]);
        v0 + (v1 - v0) * (soc - s0) / (s1 - s0)
    }

    /// Terminal voltage and current when the load draws `power` watts.
    pub fn load(&self, soc: f64, power: f32) -> (f32, f32) {
        let (ocv, r) = (self.ocv(soc), self.internal_resistance);
        // V = ocv - r I and V I = power.
        let current = (ocv - (ocv * ocv - 4.0 * r * power).max(0.0).sqrt()) / (2.0 * r);
        (ocv - r * current, current)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatteryState {
    /// Double precision: one step moves it by less than an f32 can resolve.
    pub soc: f64,
    /// Terminal voltage, V.
    pub voltage: f32,
    /// Discharge current, A (negative while charging).
    pub current: f32,
    /// The BMS has opened: no current until the robot is rebuilt.
    pub cut_off: bool,
}

impl BatteryState {
    pub fn new(params: &BatteryParams, soc: f64) -> Self {
        let (voltage, current) = params.load(soc, params.electronics_power);
        Self { soc, voltage, current, cut_off: false }
    }

    /// Advance by `dt` with the motors drawing `motor_power` watts.
    pub fn step(&mut self, params: &BatteryParams, motor_power: f32, dt: f32) {
        if self.cut_off {
            self.voltage = params.ocv(self.soc);
            self.current = 0.0;
            return;
        }
        (self.voltage, self.current) =
            params.load(self.soc, motor_power + params.electronics_power);
        self.soc =
            (self.soc - (self.current * dt) as f64 / (3600.0 * params.capacity_ah as f64)).max(0.0);
        if self.voltage < params.cutoff_voltage {
            self.cut_off = true;
        }
    }
}
