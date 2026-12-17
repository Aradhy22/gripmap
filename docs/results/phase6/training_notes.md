# Phase 6a: how the results were made

Scripts as they were run from the repository root (working folder `runs/phase6a/`, not in git). Binaries: `cargo build --release -p gripmap-train --examples --bins`, copied to `runs/phase6a/bin/`.

## train_g.sh
```sh
#!/bin/bash
# Trains driver G seeds 1-3 (random share 0/0.5/1 and random groups 1/2/5/10 per hall); skips finished ones.
cd "$(git rev-parse --show-toplevel)"
P=$(cat runs/phase5/map_params.txt)
for s in 1 2 3; do
  N=g$s
  [ -f runs/phase6a/$N.policy ] && continue
  S=$(date +%s)
  runs/phase6a/bin/train_g --driver emap --sensor runs/phase5/hind/grip_sensor.bin --kappa 0 \
    --hind runs/phase5/hind/hind.bin --map "$P" --map_mode reports --groups random \
    --announce_tau 480 --announce_share random \
    --seed $s --steps 150000000 --horizon 128 --minibatches 16 --epochs 4 --print_every 10 --checkpoint_every 20 \
    $( [ -f runs/phase6a/$N.ck ] && echo --resume runs/phase6a/$N.ck ) \
    --log runs/phase6a/$N.csv --checkpoint runs/phase6a/$N.ck --export runs/phase6a/$N.policy \
    >> runs/phase6a/$N.out 2>&1
  echo "$N $(( $(date +%s) - S )) s" >> runs/phase6a/times.txt
done
echo done > runs/phase6a/train.done
```

## run_all.sh
```sh
#!/bin/bash
# After training: (V) validation settings of the G runs, (T) scores on fresh test worlds (from 200000) with
# settings chosen on validation worlds only, (F) first metre, (R) robustness, (C) tables.
# Resumable: every output is skipped if it exists. Final marker: all.done
cd "$(git rev-parse --show-toplevel)"
P=runs/phase6a; B=$P/bin; O5=runs/phase5/scores
mkdir -p $P/val $P/fresh $P/robust
while [ ! -f $P/train.done ]; do sleep 60; done
getc() { grep -h "setting c=" "$1" | head -1 | sed 's/.*setting c=\([0-9.]*\).*/\1/'; }
# --- V: validation curves for G (other drivers keep the settings chosen on validation worlds in phase 5)
for s in 1 2 3; do
  for spec in "100:g10,share1" "50:g10,share0.5" "0:g10,share0" "100own:g1,share1" "0own:g1,share0"; do
    n=G${s}_${spec%%:*}; o=${spec#*:}
    [ -f $P/val/$n.txt ] && grep -q "setting c=" $P/val/$n.txt && continue
    $B/score_p5 --threads 14 --val-trips 10000 --out $P/val_tsv $n=$P/g$s.policy:$o,val > $P/val/$n.txt 2>&1
  done
done
echo done > $P/val.done
# --- T: fresh worlds, settings fixed
T="$B/score_p5 --threads 14 --test-trips 20000 --equal 0.01 --first-world 200000 --out $P/fresh"
for s in 1 2 3; do
  run() { n=$1; f=$2; o=$3; c=$4; [ -f $P/fresh/$n.tsv ] || $T $n=$f:$o,c$c > /dev/null 2>&1; }
  for spec in "100:g10,share1" "50:g10,share0.5" "0:g10,share0" "100own:g1,share1" "0own:g1,share0"; do
    n=G${s}_${spec%%:*}; o=${spec#*:}
    run $n $P/g$s.policy $o $(getc $P/val/$n.txt)
  done
  run D$s models/D$s.policy "" $(getc $O5/D$s.tsv)
  run E${s}_g10 models/E$s.policy g10 $(getc $O5/E${s}_g10.tsv)
  run E${s}_g1 models/E$s.policy g1 $(getc $O5/E${s}_g1.tsv)
  run F$s models/F$s.policy known $(getc $O5/F$s.tsv)
done
echo done > $P/fresh.done
# --- F: first metre, fresh worlds, each driver at its setting
for s in 1 2 3; do
  [ -f $P/firstmetre_$s.txt ] || $B/firstmetre --first-world 200000 --robots 640 --steps 6000 --threads 14 --group 10 \
    D$s=models/D$s.policy:c$(getc $O5/D$s.tsv) \
    E$s=models/E$s.policy:c$(getc $O5/E${s}_g10.tsv),g10 \
    G$s=$P/g$s.policy:c$(getc $P/val/G${s}_100.txt),g10,share1 > $P/firstmetre_$s.txt 2>&1
done
echo done > $P/firstmetre.done
# --- R: robustness of G-100 without retraining (same setting)
R="$B/score_p5 --threads 14 --test-trips 20000 --first-world 200000 --out $P/robust"
for s in 1 2 3; do
  c=$(getc $P/val/G${s}_100.txt)
  [ -f $P/robust/G${s}_100_pos0.5.tsv ] || $R G${s}_100_pos0.5=$P/g$s.policy:g10,share1,noeq,anpos0.5,c$c > /dev/null 2>&1
  [ -f $P/robust/G${s}_100_false0.1.tsv ] || $R G${s}_100_false0.1=$P/g$s.policy:g10,share1,noeq,anfalse0.1,c$c > /dev/null 2>&1
done
echo done > $P/robust.done
echo done > $P/all.done
```
