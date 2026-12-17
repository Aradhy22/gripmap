# Where the published numbers come from

`phase5_chosen.tsv`: per world (64 test worlds from `Split::Test` index 100 000): trips, sum of trip speeds, incidents of every
published run at its validation-chosen setting (tag `chosen`), plus its setting (caution c printed with 3 decimals, whether 1% was
bracketed, validation speed at 1%). Copied by `make_data.sh` from `runs/phase5/scores/*.tsv`, which `score_p5`
(`crates/train/examples/score_p5.rs`) wrote with the commands of `runs/phase5/run_step4.sh` (also in `docs/results/phase5/training_notes.md`):

    score_p5 --threads 14 --val-trips 10000 --test-trips 20000 --equal 0.01,0.015 --out runs/phase5/scores NAME=FILE[:options]

(`E1_g10=e1.policy:g10`, `E1_g1=e1.policy:g1`, `F1=models/F1.policy:known`, `A=rules:A`, `Aplus=rules:A+` with the hindsight net and
`map_params.txt` of phase 5; `models/E*.policy` are byte-identical to `runs/phase5/e*.policy` and contain that net and those parameters.)

`phase5_table.tsv`: the pooled table of `compare_p5 --tag chosen` (`runs/phase5/compare_chosen.txt`): seeds pooled, intervals by
bootstrap over seeds and worlds (draws shared by all drivers, generator seed 12345, 2000 rounds), reproduced by `stats.rs`.

F0 is not in phase 5: phase 3, `docs/results/phase3/rules_score.txt` (`cargo run --release -p gripmap-task --example score`), knob 7.349,
1.111 [1.103, 1.119] m/s at 0.8% [0.6, 1.0].

The result files print the caution with 3 decimals only. The exact setting (a 32-bit float) of every run was found again by repeating
the validation search (`gripmap-bench table --settings-only`); they are in `src/published.rs` (`KNOBS`).
