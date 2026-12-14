# FR-1: the simulated robot

A 38.5 kg four-wheel skid-steer AMR built from parts you can buy. Every wheel has
its own motor. This file is the specification: code must match it.

Source codes: **D** datasheet, **C** calculated from other values here,
**E** engineering estimate (no source found, must be randomised in training).

## Parts

### Motor: maxon RE 40, 148867 (24 V, 150 W), one per wheel

| Parameter | Value | Src |
|---|---|---|
| Torque constant | 0.0302 Nm/A (= V s/rad) | D |
| Terminal resistance at 25 C | 0.299 ohm | D |
| No-load current | 0.137 A | D |
| Continuous current | 6.0 A | D |
| Rotor inertia | 142 g cm2 = 1.42e-5 kg m2 | D |
| Thermal resistance winding-housing / housing-ambient | 1.9 / 4.7 K/W | D |
| Thermal time constant winding / motor | 41.5 / 809 s | D |
| Max winding temperature | 155 C | D |
| Copper temperature coefficient | 0.0039 /K | material constant |
| Heat capacity winding / housing | 41.5/1.9 = 21.8, 809/4.7 - 21.8 = 150 J/K | C |

Inductance (0.082 mH, L/R = 0.27 ms) is faster than the 1 ms step, so ignored.

### Gearhead: maxon GP 42 C, 203120

| Parameter | Value | Src |
|---|---|---|
| Ratio | 343/8 = 42.875 | D |
| Max efficiency | 0.72 | D |
| Continuous / intermittent output torque | 15 / 22.5 Nm | D |
| Backlash (average, no load) | 1.0 deg total | D |
| Inertia at motor shaft | 15 g cm2 = 1.5e-6 kg m2 | D |
| Torsional stiffness at output | 3000 Nm/rad | E |
| Torsional damping at output | 2.5 Nm s/rad | E |
| Constant drag at output, besides the motor's | 0.15 Nm | E |

Rotor plus gear inertia seen at the wheel: 1.57e-5 * 42.875^2 = 0.0289 kg m2,
about four times the wheel's own inertia. (C)

### Driver: maxon ESCON 70/10, current control

10 A continuous, 30 A peak (D). Configured limit: 15 A (our choice; gives about
14 Nm at the wheel, inside the gearhead rating). Output voltage up to 95% of
battery voltage (E). Current limit falls linearly from full at 130 C winding
temperature to zero at 155 C (our protection setting).

### Encoder: maxon HEDL 5540, 500 counts/turn on the motor shaft (D)

Quadrature x 4 x 42.875 = 85 750 counts per wheel turn (C). It is on the motor
side of the gearbox, so it does not see backlash, twist or tyre slip.

### Battery: pbq LF 20-24, LiFePO4, 25.6 V 20 Ah

Mass 5.80 kg, 20 A continuous, 85 A for 3 s, BMS cut-off 20.0 V (D).
Internal resistance 0.035 ohm (C: gap between the datasheet's charge and
discharge curves; the data sheet only promises <= 0.1).
Open-circuit voltage, read off the datasheet's 1C 25 C curve plus 20 A x 0.035:

| SOC | 0 | 0.01 | 0.05 | 0.10 | 0.20 | 0.40 | 0.60 | 0.95 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|
| V | 17.0 | 22.2 | 25.0 | 25.9 | 26.5 | 26.8 | 26.85 | 27.1 | 27.4 |

Electronics draw a constant 40 W (E).

### IMU: Bosch BMI088

Gyro noise 0.014 deg/s/sqrt(Hz), zero-rate offset +-1 deg/s; accelerometer noise
190 ug/sqrt(Hz), zero-g offset 20 mg (D).

### Tyres: 200 x 50 mm, four types

| | Soft rubber | PU 75A | PU 92A | Pneumatic |
|---|---|---|---|---|
| Wheel mass (kg) | 1.5 | 1.5 | 1.5 | 1.3 |
| Dry grip factor | 1.00 | 0.85 | 0.70 | 0.95 |
| Wet grip factor | 1.00 | 0.75 | 0.55 | 1.05 |
| Static / sliding grip | 1.15 | 1.15 | 1.10 | 1.10 |
| Stribeck speed (m/s) | 0.10 | 0.10 | 0.10 | 0.15 |
| Load exponent | 0.10 | 0.10 | 0.05 | 0.10 |
| Bristle stiffness (1/m) | 400 | 450 | 700 | 150 |
| Bristle damping (s/m) | 4 | 4 | 4 | 5 |
| Contact length (m) | 0.030 | 0.028 | 0.020 | 0.060 |
| Rolling resistance | 0.015 | 0.012 | 0.008 | 0.020 |

All E. No manufacturer publishes these. They follow published trends: grip falls
with hardness and with load (NBS RP1463, 1942), and generic dry-concrete values
are about 0.85 for soft and 0.6 for hard rubber. **These are the least certain
numbers in the model and need a drag test on a real wheel.** FR-1 uses PU 75A.

Floor grip values describe soft rubber; the tyre's factors scale them.

## Layout

Origin: robot centre, at floor level. x forward, y left, z up. Metres.
Mass, centre of mass and yaw inertia are summed from this table, never typed in.

| Part | Mass | Size (x, y, z) | Centre | Src |
|---|---|---|---|---|
| Frame | 12.0 | 0.60 0.40 0.18 | 0 0 0.17 | E |
| Battery | 5.80 | 0.197 0.166 0.176 | -0.05 0 0.16 | D |
| Drive x4 (0.48 + 0.46 + 0.06) | 1.00 | 0.042 0.162 0.042 | +-0.20 +-0.15 0.10 | D, encoder E |
| Wheel x4 | by tyre | 0.20 0.05 0.20 | +-0.20 +-0.25 0.10 | E |
| Electronics | 2.5 | 0.20 0.20 0.08 | 0.12 0 0.22 | E |
| Lidar and mast | 1.2 | 0.10 0.10 0.20 | 0.20 0 0.40 | E |
| Top deck | 4.0 | 0.62 0.46 0.01 | 0 0 0.30 | E |
| Covers and bumper | 3.0 | 0.72 0.54 0.15 | 0 0 0.15 | E |
| Payload (0-40 kg) | 0 | 0.40 0.40 0.30 | 0 0 0.455 | choice |

Half wheelbase 0.20, half track 0.25, wheel radius 0.10. The wheelbase is shorter
than the track so it can turn on the spot without overloading the motors.

## Equations

Step 1 ms, implicit in velocity. Subscript 0 is the start of the step.

### Tyre (LuGre bristle model with rolling)

Three slip speeds share one friction limit: along, across, and twisting of the
contact patch. `Rp = (contact_length + width) / 6` is the patch's effective radius.

    s  = (r w - v_long,  -v_lat,  -Rp wz)
    mu = grip * (N / N_ref)^-load_exponent          N_ref = 94 N
    g  = mu * (1 + (static_ratio - 1) exp(-|s| / v_stribeck))
    dz/dt = s - (sigma0 |s| / g + kappa |r w|) z     kappa = 7 / (6 contact_length)
    F  = N (sigma0 z + sigma1 dz/dt),   |F| <= g N

`grip` blends dry and wet: (floor dry * tyre dry) to (floor wet * tyre wet) by
wetness, times a wear factor. Unlike a plain slip curve this gives real static
friction: a robot parked on a slope of force stays put. Rolling carries bristles
out of the patch, which gives the gradual build-up of side force with slip angle.

Backward Euler in z: with `D = 1 + dt (sigma0 |s|/g + kappa |r w|)`,
`z = (z0 + dt s)/D`, so `F = c s + f0` with

    c  = N (sigma0 + sigma1/dt) dt / D
    f0 = N ((sigma0 + sigma1/dt) z0 / D - sigma1/dt z0)

and both scaled by `min(1, g N / |F|)`. |s|, g, D and the scale come from the
previous iterate of the fixed-point loop.

### Drivetrain

Motor speed `wm` and wheel speed `w` are separate, both at the output shaft. The
shaft twist `d` has a dead zone of half the backlash, b = 0.5 deg:

    Jw dw/dt  = T - r F_long - rolling
    Jm dwm/dt = n Kt I - loss - T
    dd/dt = wm - w
    T = k (d -+ b) + c (wm - w)  when |d| > b,  else 0

    loss = n Kt I0 + drag + (1 - efficiency) |n Kt I|     opposes wm
    rolling = (tyre + floor coefficient) N r              opposes w

Terms that "oppose" a speed fade out below about 0.05 rad/s, so a fully stalled
wheel sees no gear loss. While turning, 15 A gives 13.7 Nm, part of which goes
into accelerating the rotor.

Both unknown speeds are eliminated, so the body system stays 3x3.

The loop stops when relinearising would change no tyre force by more than 0.2% of
its limit and no gear tooth changes contact. At the edge of the backlash the two
contact states can each imply the other; after two flips in one step the wheel
keeps the contact state it started the step with.

### Motor, driver, battery

    R = R25 (1 + 0.0039 (Tw - 25))
    I limited to the (temperature-reduced) driver limit, and so that
    |R I + Kt n wm| <= 0.95 V_battery
    winding:  Cw dTw/dt = I^2 R - (Tw - Th)/Rwh
    housing:  Ch dTh/dt = (Tw - Th)/Rwh - (Th - 25)/Rha
    I_battery = (sum over motors of (R I + Kt n wm) I  + 40 W) / V_battery
    V_battery = OCV(soc) - 0.035 I_battery

Below 20.0 V the BMS opens, stays open, and all motor currents are zero.
Charge and temperatures are stored in f64: their change in 1 ms is too small for f32.

### Body

Planar, with quasi-static weight transfer from the last step's acceleration.
Position is integrated with the mean of the old and new body velocity at the
midpoint heading, which is second-order accurate both rolling and sliding.

## Not modelled

Suspension and uneven floor, slopes, tipping over, tyre temperature, motor
inductance and commutation ripple, gearbox wear, battery temperature.
