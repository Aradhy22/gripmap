# Checkpoint after step 1 (bounds), validation worlds only, speed (m/s) at 1% incidents

| Driver | Gets | validation speed at 1% | chosen c |
|---|---|---|---|
| C (seeds 1,2,3, phase 3) | nothing | 0.9294 / 0.9203 / 0.9166 (mean 0.922, sd 0.007) | .77/.80/.90 |
| H (seed 1) | true soft-rubber grip under the robot now | 1.1155 | .395 |
| R (seed 1) | own tyre factors dry/wet, payload, delay | 0.9418 | .80 |
| HR (seed 1) | both | 1.1216 | .275 |
| F (phase 3, grip ahead) | 12 points ahead | not at 1% (all c below 1%): fastest point 1.140-1.151 | |

Bound for memory: HR is 0.20 m/s (+22%) above C, so memory could in principle help a lot; D-window, D-recurrent, D-sensor all go ahead.
But the gain is almost all in H (knowing the grip *now*, also while cruising, when nothing can be felt): R alone (knowing the
own tyres) is +0.02 (about 2.5 sd of C seeds); HR - H = 0.006 is within noise.
Diagnosis on validation (runs/phase4/diag_C1_H1_R1.txt): H drives 1.09-1.12 m/s in the 3 s before a slick stretch (C 0.90-0.93),
on the stretch both 0.73-0.74, 3 s after H 1.06 vs C 0.88. R speed by thirds of own wet tyre factor 0.80/0.95/1.04 (C: 0.93 for all, incidents 2.0/0.8/0.2%).
Settings: all as phase 3 (150M samples, horizon 128, 16 minibatches, 4 epochs, seed 1). Training time 1801/2770/2943 s (slowed by concurrent jobs).
