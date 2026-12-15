# Trained models

Small enough to keep in git. Formats are read by `crates/task/src/policy.rs` (version 1) and
`crates/task/src/model.rs` (version 2).

| File | Driver | Trained in |
|---|---|---|
| `C1..3.policy` | C: no floor knowledge, no memory | phase 3 |
| `F1..3.policy` | F: true grip ahead (not possible on a real robot) | phase 3 |
| `D1..3.policy` | D: grip sensor built in | phase 4 |
| `grip_sensor.bin` | grip sensor: last 2 s of readings to grip, own tyre factor, P(slippery) | phase 4 |

Scores: `docs/results/`. Commands that made them: the `training_notes.md` there.
