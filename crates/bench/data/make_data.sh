#!/bin/sh
# Makes data/phase5_chosen.tsv (the per-world rows of the published runs at their chosen setting)
# and data/phase5_table.tsv (the published pooled numbers) from the phase 5 working folder.
# Run from the repository root; the result is committed so that a fresh clone does not need runs/.
set -e
S=runs/phase5/scores
OUT=crates/bench/data
: > $OUT/phase5_chosen.tsv
for f in A Aplus C1 C2 C3 D1 D2 D3 E1_g10 E2_g10 E3_g10 E1_g1 E2_g1 E3_g1 Estar1 F1 F2 F3; do
  c=$(grep "setting c=" $S/$f.tsv | sed 's/.*setting c=\([-0-9.]*\) bracketed=\(.*\)/\1 \2/')
  v=$(grep "validation speed at 1%" $S/$f.tsv | sed 's/.*: //')
  echo "#run	$f	$c	$v" >> $OUT/phase5_chosen.tsv
  grep "^#   c=" $S/$f.tsv | sed 's/^#   c=\([-0-9.]*\) \([0-9.]*\) \([0-9.]*\)%/#curve\t'$f'\t\1\t\2\t\3/' >> $OUT/phase5_chosen.tsv
  grep "^chosen	" $S/$f.tsv | awk -v f=$f -F'\t' '{print f "\t" $2 "\t" $3 "\t" $4 "\t" $5}' >> $OUT/phase5_chosen.tsv
done
grep -v "^difference\|^tag" runs/phase5/compare_chosen.txt | sed 's/  */\t/g' > $OUT/phase5_table.tsv
