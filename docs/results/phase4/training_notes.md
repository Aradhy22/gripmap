# Phase 4 working notes (git-ignored). Spec: docs/MEMORY.md. Started 2026-12-15.

Setup in every shell: `. ~/.cargo/env; export CARGO_TARGET_DIR=/home/aradhy/fleet_rl/target/train`
Binaries used for runs are copied to runs/phase4/bin/ so that rebuilding does not disturb a running job.

## Code changes (all with tests)
- crates/task/src/env.rs: `Extra {here, robot, window}` in `TaskConfig.extra` (default = off = phase 3 observation),
  `TaskEnv::obs_size()/fresh()/truth(i)`. Extra values are appended after the 68 base values.
  Test crates/task/tests/default_obs.rs: default and `grip_known` observation streams have the checksums taken
  BEFORE the change (0xe7f1eef1611de7e3, 0x8be8112e710b61d1); second test checks the appended values and window.
- crates/train/src/task_env.rs: drivers h, r, hr, dwin for `train --driver`.
- examples/score_policies.rs: `NAME=FILE[:known|:here|:robot|:hr|:win]`.

## Step 1 (bounds): runs/phase4/run_step1.sh  -> h1, r1, hr1 (logs h1.csv/.out, policies h1.policy ...), times in times.txt
  Command per run: runs/phase4/bin/train_s1 --driver {h,r,hr} --seed 1 --steps 150000000 --horizon 128 --minibatches 16 --print_every 10 --checkpoint_every 20 --log ... --checkpoint ... --export ...

## Step 2 / 3 code (all with tests, `cargo test --release -p fleet-task -p fleet-train`)
- crates/train/src/gru.rs: GRU layer + `RecNet`/`RecRef` (GRU then MLP on [input, state]); finite-difference tests, composition test.
- crates/train/src/ppo_rec.rs + ppo.rs: recurrent actor (`--recurrent H`): rollout carries states, cleared where `VecEnv::fresh()`;
  update by whole robots x horizon (BPTT from the stored state), critic unchanged (MLP with privileged inputs).
  Tests: same result for any thread count, exact resume, `recurrent_policy_remembers_across_trips` (needs memory across trips + clear on replace).
- crates/task/src/model.rs: file format version 2 (kinds mlp-linear, gru, sensed), `RecurrentDriver`, `SensedDriver`; version 1 loads unchanged.
- crates/train/src/sensor.rs, examples/{record_drives,train_sensor,eval_sensor}.rs: grip sensor data, models, evaluation.
- crates/train/src/sensed_env.rs: D-sensor training env; test `sensed_training_environment_matches_the_exported_driver`.
- Memory is cleared only when a robot is replaced (`TaskEnv::fresh()`: start, and after any incident, because `relocate`
  = `reset_robot` makes a new robot), not at the end of a clean trip. The robot's tyre/payload/delay are NOT redrawn by
  the environment when it is replaced (same `RobotSpec`); so a replaced robot has the same properties but lost its memory.
- CPU note: I ran recording and sensor training with 4-6 threads while a PPO job was running (results do not depend on it, only wall time).

## Step 1 results so far (validation worlds, score_p4 --validation-only --trips 10000; speed at 1% by the interpolation of fleet_task::score)
- C (phase 3 policies, recomputed from score_c*.txt by runs/phase4/val_at_1pct.py -> val_C_F_phase3.txt): C1 0.9294 (c .770), C2 0.9203 (c .798), C3 0.9166 (c .899); mean 0.922, sd 0.0067.
- H1: 1.1155 at c = 0.395 (runs/phase4/val_h1.txt). Training time 1801 s (slowed by side jobs).
Commands: `runs/phase4/bin/score_p4 --validation-only --trips 10000 --threads 6 NAME=runs/phase4/NAME.policy:{here|robot|hr}`

## Step 2 data and sensors (runs/phase4/sensor/)
- train_drives.bin: 1200 robots x 3000 steps (seed 4242, Split::Train); train_drives2.bin: 2400 x 2500 (seed 5151); val_drives.bin: 400 x 6000 on validation worlds.
  `record_drives OUT --split train|validation --robots N --steps T --seed S --threads K` (drivers by robot index: C1 C2 C3 A0.7 A1.2 A2.5 C1 C2, C caution drawn per trip).
- window_a / gru_a were first trials on train_drives.bin (window_a: window 20, 10 epochs; gru_a: GRU 64, 20 epochs); train_all.sh trains window2, gru2, gruw2 on train_drives2.bin.
- Evaluate: `eval_sensor --data val_drives.bin --prior "$(cat X.bin.prior)" NAME=X.bin[:kappa]`

## STATUS after the interruption (written at resume)
Done: step 1 (CHECKPOINT1.md; test scores score_{h1,r1,hr1}.txt: H 1.110@0.97% (equal 1.112), R 0.948@1.45% (equal 0.861), HR 1.119@0.91% (equal 1.130)).
Step 2 (CHECKPOINT2.md; BEST_grip_sensor_window3.bin used by D-sensor). Noise recordings val_n1/val_n2/train_n1 exist (train_n1 unused).
Step 3 variants, seed 1, validation speed at 1% (val_*.txt): D-window 0.876 (never reaches 1%: 1.5% at c=1), D-recurrent 0.961 (c .799), D-sensor 1.001 (c .999; inc 0.96% at c=1.0).
  C 0.922 (mean of 3 seeds), H 1.116, HR 1.122. Training times 2580/2834/2584 s. Commands: runs/phase4/run_step3_variants.sh {dwin|drec|dsens} (dsens: SENSOR=runs/phase4/sensor/window3.bin KAPPA=0).
Next: (1) why incidents at c=1 for D-sensor; (2) one run recurrent+sensor (drsens); (3) pick, seeds 2,3, test scores, noise test, diagnosis, report; (4) fmt/clippy/tests.
- Variant 4 (drsens): D-sensor with recurrent actor (SensedPolicy.rec = GruPolicy actor, file kind sensed with "actor_kind":"gru"). Command:
  runs/phase4/bin/train_p6 --driver dsens --sensor runs/phase4/sensor/window3.bin --kappa 0 --recurrent 64 --seed 1 --steps 150000000 --horizon 128 --minibatches 16 --print_every 10 --checkpoint_every 20 --log runs/phase4/drsens1.csv --checkpoint runs/phase4/drsens1.ck --export runs/phase4/drsens1.policy   (started)
- FOUND: dsens1.policy (0.9-1.001 validation) was trained AND scored with binaries built before the sensor got its 7th output
  (p_slick): it uses 6 sensor features (actor input 74) and ignores output 7 of window3.bin. Current code needs 75 inputs, so dsens1.policy
  no longer loads (score_p5 binary still loads it). It is reported as "D-sensor v1 (6 features)". Final D-sensor = 7 features, retrained as dsx1 (seed 1), dsx2, dsx3.
  (drsens1 uses the current code.)  Command dsx{s}: runs/phase4/bin/train_p6 --driver dsens --sensor runs/phase4/sensor/window3.bin --kappa 0 --seed s --steps 150000000 --horizon 128 --minibatches 16 --print_every 10 --checkpoint_every 20 --log runs/phase4/dsxs.csv --checkpoint runs/phase4/dsxs.ck --export runs/phase4/dsxs.policy
- dsx1 trained (see times.txt); validation -> val_dsx1.txt, probe -> probe_dsx1_c1.txt
- RESULT dsx1 (D-sensor, 7 features, seed 1): validation speed at 1% = 1.0673 (c .577; c=1: 0.986 m/s, 0.44%) vs D-sensor v1 1.001, C 0.922, H 1.116.
- Started runs/phase4/run_dsx_seeds.sh (dsx2, dsx3) in anticipation; if drsens1 (val_drsens1.txt) beats dsx1 by > 0.01, the choice changes (then train drsens seeds instead).
- RESULT drsens1 (recurrent actor + sensor features): validation 1.0189 (reaches c=1) < dsx1 1.0673 -> chosen: D-sensor (dsx). Seeds 2, 3 running via run_dsx_seeds.sh.
- diag_dsx1.txt (D-sensor seed 1 at its validation c=.577), diag_C1_H1_R1.txt (C1 c=.77, H1, R1). Noise validation runs: val_noise_0.1.txt, val_noise_0.2.txt (DSX1 and C1 under current noise A + 0.5% wheel noise, `score_p7 --validation-only --cur-noise X --wheel-noise 0.005`).

## STATUS (2026-12-16 01:22, after second interruption)
dsx1, dsx2, dsx3 trained (times.txt). Validation: dsx1 1.0673 (c .577), drsens1 1.0189, C 0.922, H 1.116. Noise (validation): DSX1 1.0663/..(0.1 A: 1.059, 0.2 A: 1.066), C1 0.924/0.925 -> no drop; D-sensor confirmed as the choice.
Next: score_dsx{1,2,3}.txt (script run_score_dsx.sh), fmt/clippy/tests, diagnosis write-up, equal-incident table, report.
- run_score_dsx.sh (score_dsx{1,2,3}.txt) running, then run_equal.sh (equal_1p5_2.txt: speed at 1.5% and 2% test incidents). fmt/clippy clean; tests of both crates pass (known_problems last checked in background).
- tests/fmt/clippy final: all pass (checked after the last code edit except the score_policies --equal-only flag, fmt run).
- TEST (20k trips): DSX1 c .577 1.0639 [1.0552,1.0718] inc 0.91% harder 0.8875@9.07% equal-1% 1.0908; DSX2 c .685 1.0407 [1.0322,1.0486] 0.665% harder .8858@9.31% equal 1.0651; DSX3 c .791 1.0404 [1.0325,1.0476] 0.785% harder .8665@7.73% equal 1.0675. (score_dsx*.txt)
- Waiting for equal_1p5_2.txt (run_equal.sh). Then write report.
- equal_1p5_2.txt complete when DSX3 line present; final report written.
