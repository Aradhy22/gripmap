# Trained models

Small enough to keep in git. Formats are read by `crates/task/src/policy.rs` (version 1) and
`crates/task/src/model.rs` (version 2).

| File | Driver | Trained in |
|---|---|---|
| `C1..3.policy` | C: no floor knowledge, no memory | phase 3 |
| `F1..3.policy` | F: true grip ahead (not possible on a real robot) | phase 3 |
| `D1..3.policy` | D: grip sensor built in | phase 4 |
| `E1..3.policy` | E and E-own: D's sensor and a floor map, shared or own (the group size is set when it runs) | phase 5 |
| `Estar1.policy` | E*: the same with a perfect map of visited places (not possible on a real robot) | phase 5 |
| `G1..3.policy` | G: E plus announcements of where the floor was mopped | phase 6 |
| `grip_sensor.bin` | grip sensor: last 2 s of readings to grip, own tyre factor, P(slippery) | phase 4 |
| `hindsight_sensor.bin` (with `.base`), `map_params.txt` | makes the reports for the shared map; map settings (both are also inside the E and G files) | phase 5 |
| `stages/d1_*.policy` | D after 1, 5 and 20 million steps, for the film of the learning | phase 4 |

Scores: `docs/results/`. Commands that made them: the `training_notes.md` there.
