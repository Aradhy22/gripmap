# Checkpoint after step 2 (grip sensor), validation drives (400 robots x 6000 steps, C and A drivers). Full outputs: runs/phase4/sensor/eval_*.txt

Input: the 68 base readings of one step (motion, wheel speeds, currents, previous action, route...) and the 20 readings (13 numbers, motion/wheels/currents/previous action) of the last 2 s;
window sensor = MLP 328-128-128-7 (file kind mlp v2, linear output; env option Extra{window:20}); GRU sensors = GRU 64 + dense (kind gru). Output 7 numbers: mean and log-variance of ln(soft-rubber grip under the robot),
of ln(own tyre factor dry), ln(own tyre factor wet), and the logit of P(slick, grip < 0.3). Trained on 2400 robots x 2500 steps of C/A drives in training worlds (train_drives2.bin), Gaussian NLL + cross entropy.
Exported: runs/phase4/sensor/BEST_grip_sensor_window3.bin (grip; used by D-sensor) and BEST_tyre_history_sensor_gru3.bin (tyre factor from history; GRU over the base row, state kept while a robot lives, cleared on replacement).

Floor grip (ln g rmse; constant guess = best constant on the set 0.318; mean over all rows) : window3 0.219, gru3 0.228, gruw3 (GRU on window) 0.227.
Slick floor rows (grip<0.3): window3 rmse 0.575 (const 1.136), gru3 0.599, gruw3 0.610. Slick stretches noticed (estimate < 0.35) before leaving: window3 77%, gru3 70%, gruw3 68%; median delay 0.4 s / 0.41 m (window3), false alarms 0.10% of dry rows.
Calibration of the Gaussian over all rows: z-sd 1.02, 67% within 1 sigma, 96% within 2; deciles of predicted sigma match rms error (0.115->0.108 ... 0.339->0.355).
By situation, rmse ln g (not slick | slick) for window3: steady straight 0.211 | 0.844 (const 0.241 | 1.185); turning 0.177 | 0.566; accelerating 0.183 | 0.444; braking 0.201 | 0.650; protective stop 0.192 | 0.295; at rest 0.188 | 0.410.
  => Only where tyres push (accelerate, brake, stop, turn) does it beat the constant on slick floor; on steady straight slick floor it can barely tell (0.844 vs 1.185) and the Gaussian is overconfident there (z-sd 2.8, 18% within 1 sigma, conditional on the floor being slick).
Overconfidence fix: the Gaussian cannot say "usually dry, rarely slick". Added output 7, P(slick), cross-entropy trained; calibrated overall (predicted .002/.020/.10/.33/.65/.90 vs actual .002/.025/.136/.344/.608/.856)
  and by situation: steady straight mean p 0.013 for a slick share of 0.014 (only 24% of slick rows get p>0.5, 0.16% false alarms) = "don't know" is reported honestly; protective stop mean p 0.156 vs 0.160.
  Phase 5 should use P(slick) (and the Gaussian sigma only unconditionally), not the sigma of a slick-conditioned error.
Own tyre factor (ln), rmse after n trips, dry | wet, prior guess 0.179|0.300 at 0 trips, 0.158|0.263 at 20:
  window3 (per step, no memory): 0.168|0.283 -> 0.144|0.239 (20 trips);  with fusion over time (kappa .003 .. .1): rmse 0.135|0.225 at 20 trips but sigma 5-10x too small (not used).
  gru3: 0.169|0.282 (0) -> 0.135|0.217 (1) -> 0.110|0.183 (3) -> 0.094|0.151 (20 trips), sigma 0.092|0.137, 69% within 1 sigma: about 3 trips for most of the gain (40% below the prior at 20 trips).
Noise test (white current noise 0.1 A and 0.2 A, wheel speed 0.5%, validation worlds, sensors trained WITHOUT noise): window3 slick rmse 0.556/0.552 (clean 0.575), noticed 76/77% (clean 77%); gruw3 identical to clean to 3 digits; tyre factor rmse at 20 trips unchanged (gru: 0.105|0.166).
  => no noticeable drop (noise averages out; a systematic current offset or rolling-resistance difference between floors was not tested). So the noisy-trained option was not needed for the sensor; D is re-tested under noise below.
