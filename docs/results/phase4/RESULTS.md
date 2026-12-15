# Phase 4 results (2026-12-16)

Specification: `docs/MEMORY.md`. Same frozen task, worlds and score as phase 3. Test worlds, 20 000
trips per row. "At 1%" searches the caution setting on the test worlds so that all drivers have
exactly 1% of trips with an incident.

| Driver | Knows about the floor | Speed at 1% (m/s) | vs C |
|---|---|---|---|
| A, tuned rules | nothing | 0.870 | -2% |
| C, 3 seeds | nothing | 0.887 (sd 0.012) | |
| R, 1 seed | its own tyres, load and delay (given) | 0.861 | -3% |
| **D, 3 seeds** | **what it feels with the grip sensor** | **1.075 (sd 0.014)** | **+21%** |
| H, 1 seed | the true grip under its wheels (given) | 1.112 | +25% |
| HR, 1 seed | both (given) | 1.130 | +27% |
| F, 3 seeds | the true grip ahead (given) | 1.146 (sd 0.005) | +29% |

With the setting chosen on validation worlds D drives 1.048 m/s at 0.8% incidents (seeds 1.064,
1.041, 1.040), C 0.918 at 1.1%. Harder worlds: D 0.880 m/s at 8.7%, C 0.869 at 12.4%.

## What it shows

1. **A robot can feel the floor well enough to matter.** D uses only what a real robot measures and
   closes 73% of the gap between knowing nothing (C) and knowing everything ahead (F).
2. **How it is told matters more than that it could know.** The same last two seconds of readings
   fed straight into the driver were useless (0.876 on validation, C 0.922). A separate sensor
   trained to say "how slippery is it, and how likely" made the difference; its probability output
   alone raised D from 1.00 to 1.07 on validation. One seed per variant in this comparison.
3. **Knowing itself is worth nothing** (R). The expectation written down before the phase had this
   the wrong way round: own tyres were expected to help most and feeling the floor least.
4. **Where D still fails: the first metre.** Protective stops in the first metre of a slippery
   stretch fail 5.9% of the time, later in the stretch 1.2%, elsewhere about 0.02%. Nothing has been
   felt there yet. No robot can feel this alone; one that was there before could have told it.

## The grip sensor

77% of slippery stretches noticed before leaving them, after 0.4 s or 0.41 m (median); false alarms
0.1% of the time on dry floor. Good while turning, braking or accelerating; driving straight at
steady speed it recognises 24% of slippery moments, because the tyres are not pushed. Its
probability is honest there: 1.3% predicted, 1.4% true. Use P(slippery), not the sigma of the
grip estimate, which is too small on slippery floor. White noise of 0.1 and 0.2 A on the motor
currents and 0.5% on wheel speeds changes neither the sensor nor D noticeably (D 1.066 and 1.059
against 1.067 on validation).

## What this leaves for a shared map (phase 5)

At equal safety the map can add at most 1.146 - 1.075 = 0.07 m/s (7%), mostly in the first metre of
each stretch. Smaller than the 29% between C and F, and the honest target.

## Limits

- Simulation only; tyre grip values are estimates. Steady offsets of the current sensors and a
  wrong rolling resistance were not tested.
- The sensor was trained on drives of C and A, not of D.
- H, R, HR and the rejected variants have one seed each.
- D barely adapts to worn tyres: robots with the worst third of tyres have 1.9% incidents, the best
  third 0.4%.
