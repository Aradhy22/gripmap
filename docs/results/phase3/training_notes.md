# Phase 3 training runs (ignored by git)

Pilot notes (all choices by validation worlds only):
- pilot_c1: driver C seed 1, defaults (gamma .99, lambda .95, horizon 32, 4 epochs x 16 minibatches, lr 3e-4/1e-3), 60M then 120M samples.
  Validation: never reaches 1% (c=1: 0.862 m/s 2.3% at 60M; 0.875 m/s 3.2% at 120M); stop incidents dominate.
- pilot_c1_g995: gamma .995 lambda .98 (60M): no better (c=1: 0.82 m/s, 2.4% incidents). Not kept.
- Diagnosis (examples/stops.rs): with horizon 32 the policy still cruised at 1.4-1.5 m/s at c=1 (failed protective stops were at 1.29 m/s);
  constant 0.7/0.9 m/s target policies had ~0 stop failures. Only ~12 incident events per 82k-sample update -> credit too noisy.
- Change: horizon 128 (328k samples per update, 16 minibatches of 20k). pilot_c1_h128 (100M, 18 min): validation crosses 1% at c=0.80 with 0.935 m/s;
  c=1: 0.849 m/s, 0.64% incidents. KEPT: horizon 128, minibatches 16.

## Final runs (all: horizon 128, 16 minibatches, 4 epochs, lr 3e-4/1e-3, gamma .99, lambda .95, 150M samples, 2560 robots)
Command (seed s, driver d in b/c/f), see run_final.sh:
  ./target/train/release/train --driver d --seed s --steps 150000000 --horizon 128 --minibatches 16 --print_every 10 --checkpoint_every 20 \
      --log runs/phase3/NAME.csv --checkpoint runs/phase3/NAME.ck --export runs/phase3/NAME.policy
- f1 = pilot_f1 (identical command, seed 1). c1 = pilot_c1_h128: trained 100M, then resumed from its checkpoint to 150M (environment restarted at the resume; learner state exact).
- c2 c3 f2 f3 b1 by run_final.sh (chain: run_chain.sh). Wall time per 150M run: 1670 s (c2 1678, c3 1675, f2 1674, f3 1667, b1 1557) = ~90k samples/s incl. simulation.
- Scoring: score_all.sh -> score_NAME.txt (examples/score_policies.rs; knob = fixed caution c; validation 10000 trips/point; test and Harder 20000 trips). aggregate.py makes the table.
- probe_c1.txt, probe_f1.txt, stops_*.txt: behaviour on validation worlds.
