# Phase 5: how the results were made

Scripts as they were run (working folder `runs/phase5/`, not in git). Binaries: `cargo build --release -p gripmap-train -p gripmap-task --examples --bins`.

Map parameters chosen on training worlds: `tau=60,sigma=0.25,gain=1.5,clip=5,prior=0.12,info0=3`

## record.sh
```sh
#!/bin/bash
# Recordings for the hindsight sensor (step 1). Total about 2.2 GB.
cd "$(git rev-parse --show-toplevel)"
R=runs/phase5/bin/record_drives; D=runs/phase5/data
$R $D/d_c65.bin --drivers d --caution 0.65 --split train --robots 800 --steps 3000 --seed 7001 --threads 12 2> $D/d_c65.log
$R $D/d_drawn.bin --drivers d --caution drawn --split train --robots 500 --steps 3000 --seed 7002 --threads 12 2> $D/d_drawn.log
$R $D/ca.bin --split train --robots 600 --steps 3000 --seed 7003 --threads 12 2> $D/ca.log
$R $D/val_d.bin --drivers d --caution 0.65 --split validation --robots 400 --steps 3000 --threads 12 2> $D/val_d.log
echo done > $D/record.done
```

## train_e.sh
```sh
#!/bin/bash
# usage: train_e.sh NAME SEED MODE(reports|oracle) [STEPS]
# Trains driver E (reports) or E* (oracle) with random sharing groups of 1, 2, 5, 10 per hall.
cd "$(git rev-parse --show-toplevel)"
NAME=$1; SEED=$2; MODE=$3; STEPS=${4:-150000000}
P=$(cat runs/phase5/map_params.txt)
S=$(date +%s)
runs/phase5/bin/train_e --driver emap --sensor runs/phase5/hind/grip_sensor.bin --kappa 0 \
  --hind runs/phase5/hind/hind.bin --map "$P" --map_mode $MODE --groups random \
  --seed $SEED --steps $STEPS --horizon 128 --minibatches 16 --epochs 4 --print_every 10 --checkpoint_every 20 \
  --log runs/phase5/$NAME.csv --checkpoint runs/phase5/$NAME.ck --export runs/phase5/$NAME.policy \
  > runs/phase5/$NAME.out 2>&1
echo "$NAME $(( $(date +%s) - S )) s" >> runs/phase5/times.txt
```

## run_step2.sh
```sh
#!/bin/bash
# Step 2 checkpoint: validation speed at 1% of E* (seed 1) against D1..D3.
cd "$(git rev-parse --show-toplevel)"
B=runs/phase5/bin
$B/score_p5 --threads 14 --out runs/phase5/scores_val Estar1=runs/phase5/estar1.policy:val > runs/phase5/val_estar1.txt 2>&1
for s in 1 2 3; do
  $B/score_p5 --threads 14 --out runs/phase5/scores_val D$s=models/D$s.policy:val > runs/phase5/val_D$s.txt 2>&1
done
echo done > runs/phase5/step2.done
```

## run_step3.sh
```sh
#!/bin/bash
# Step 3: E seeds 1 to 3, then the tuning of A+ (same budget as A and F0 had: 90 sets, 2500 trips).
cd "$(git rev-parse --show-toplevel)"
for s in 1 2 3; do runs/phase5/train_e.sh e$s $s reports; done
runs/phase5/bin/tune_aplus runs/phase5/hind/hind.bin "$(cat runs/phase5/map_params.txt)" 90 2500 1 > runs/phase5/tune_aplus.txt 2>&1
echo done > runs/phase5/step3.done
```

## run_step4.sh
```sh
#!/bin/bash
# Step 4: scores on validation (curve, chosen setting) and test worlds (20 000 trips per run, per world numbers),
# at the chosen setting and at equal 1% and 1.5% incidents. One file per driver in runs/phase5/scores/.
cd "$(git rev-parse --show-toplevel)"
B=runs/phase5/bin
S="$B/score_p5 --threads 14 --val-trips 10000 --test-trips 20000 --equal 0.01,0.015 --out runs/phase5/scores"
P=runs/phase5
$S Estar1=$P/estar1.policy
for s in 1 2 3; do
  $S E${s}_g10=$P/e$s.policy:g10 E${s}_g1=$P/e$s.policy:g1
done
for s in 1 2 3; do
  $S D$s=models/D$s.policy
done
for s in 1 2 3; do
  $S E${s}_g2=$P/e$s.policy:g2 E${s}_g5=$P/e$s.policy:g5
done
$S A=rules:A Aplus=rules:A+
for s in 1 2 3; do
  $S C$s=models/C$s.policy F$s=models/F$s.policy:known
done
echo done > $P/step4.done
```

## run_firstmetre.sh
```sh
#!/bin/bash
# First-metre table: D, E-own (groups of 1) and E (groups of 10) at their validation-chosen settings, test worlds.
cd "$(git rev-parse --show-toplevel)"
P=runs/phase5; B=$P/bin
getc() { grep "setting c=" $P/scores/$1.tsv | sed 's/.*setting c=\([0-9.]*\).*/\1/'; }
for s in 1 2 3; do
  $B/firstmetre --robots 640 --steps 6000 --threads 14 --group 10 \
    D$s=models/D$s.policy:c$(getc D$s) \
    Eown$s=$P/e$s.policy:c$(getc E${s}_g1),g1 \
    E$s=$P/e$s.policy:c$(getc E${s}_g10),g10 > $P/firstmetre_$s.txt 2>&1
done
echo done > $P/firstmetre.done
```

## run_step5.sh
```sh
#!/bin/bash
# Step 5: robustness of E (groups of 10) without retraining: the caution setting of the clean run is kept.
cd "$(git rev-parse --show-toplevel)"
B=runs/phase5/bin; P=runs/phase5
for s in 1 2 3; do
  c=$(grep "setting c=" $P/scores/E${s}_g10.tsv | sed 's/.*setting c=\([0-9.]*\).*/\1/')
  for opt in pos0.1 pos0.2 loss0.5 delay5 bad+ bad-; do
    $B/score_p5 --threads 14 --test-trips 20000 --out $P/scores_robust E${s}_g10_$opt=$P/e$s.policy:g10,noeq,c$c,$opt > /dev/null 2>&1
  done
  $B/score_p5 --threads 14 --test-trips 20000 --out $P/scores_robust E${s}_g10_clean=$P/e$s.policy:g10,noeq,c$c > /dev/null 2>&1
done
echo done > $P/step5.done
```
