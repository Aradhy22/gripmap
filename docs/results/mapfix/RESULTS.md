# Map fix (docs/MAP_FIX.md): stopped at the checkpoint of step 1

**Result: the rule of step 1 says stop, and it is met.** Calm passes do erase flagged cells (more often than nothing would), but this
explains at most 0.6% of the slippery stretches that the map missed when they came into view. Two thirds of the misses are places no robot had visited since they became wet. Steps 2 to 4 were not run: no fix was chosen, no E+ was trained and
nothing was run on the worlds from index 200 000. E stays the driver.

## What was measured
Tool `crates/train/examples/erasure.rs` (binary `runs/mapfix/erasure`, chain `runs/mapfix/step1.sh`, outputs `runs/mapfix/step1_*.txt`). Training worlds (seed 9100, 64 worlds,
4500 steps = 450 s, groups of 10), the map of phase 5 driven by E1, E2, E3 at their validation-chosen caution (0.396, 0.503, 0.398) and by D2 (c = 0.685; its map is fed passively).
Definitions, fixed before the results: a pass is a robot entering a cell. *Calm* = in the window from 2 s before to 2 s after, no deceleration over 1.0 m/s2 (over 0.3 s),
no yaw rate over 0.5 rad/s, no protective stop, mean speed at least 0.3 m/s. A cell is *flagged* if the map says P(slippery) > 0.5, *slippery* if soft-rubber grip at its centre is below 0.3.
*Erased* = no longer flagged 5 s later while the cell is still slippery. The threshold of "hard brake" is my choice; the run with 2.0 m/s2 is given as a check.

| Map driven by | calm passes over flagged slippery cells: n, erased | not calm passes: n, erased | flagged cell had dried, calm pass: n, no longer flagged | no robot near (fade only): n, no longer flagged |
|---|---|---|---|---|
| E1 | 294, **22.4%** | 21 327, 10.3% | 401, 86.0% | 333 682, 5.1% |
| E2 | 726, **12.8%** | 21 065, 9.2% | 558, 60.0% | 342 083, 4.9% |
| E3 | 123, **23.6%** | 21 734, 10.3% | 187, 80.2% | 333 952, 4.9% |
| D2 | 330, **11.5%** | 21 409, 9.3% | 292, 79.5% | 369 770, 5.0% |
| E1, brake limit 2.0 | 1 263, 13.5% | 20 358, 10.2% | 858, 64.9% | 333 682, 5.1% |

Erasure after a calm pass is 11 to 24% (13.5% with the looser definition), above the 10% line of the rule, and above both the fade alone (5%) and passes that were not calm (9 to 10%).
The pass is rare, though: calm passes over flagged slippery cells are 0.6 to 3.3% of the passes over flagged slippery cells.
Cells that had dried are unflagged after a calm pass 60 to 86% of the time, which is the intended behaviour.

| Map driven by | slippery stretches coming into view | not flagged (missed) | of the missed: flagged earlier in the same wet episode of that cell and lost | of the missed: lost after a calm pass that erased it | skill of the map after 200 s |
|---|---|---|---|---|---|
| E1 | 4106 | 64.4% | 12.1% | **0.4%** | 0.473 |
| E2 | 4100 | 63.2% | 12.5% | **0.3%** | 0.459 |
| E3 | 4129 | 64.4% | 14.3% | **0.0%** | 0.468 |
| D2 | 3907 | 62.1% | 12.9% | **0.2%** | 0.478 |
| E1, brake limit 2.0 | 4106 | 64.4% | 12.1% | 0.6% | 0.473 |

(Entries and misses are counted after 200 s; the cell is the one under the first slippery route point, flagged status sampled every 2 s.)

## Causes of all misses
The split by cause does not depend on what counts as calm (`runs/mapfix/causes_*.txt`; share of the missed stretches):

| Map driven by | no robot there since it became wet | first robot there less than 3 s ago | a robot was there, never flagged | flagged, then erased by any pass | flagged, then lost otherwise |
|---|---|---|---|---|---|
| E1 | **66.9%** | 1.9% | 19.2% | 5.3% | 6.8% |
| E2 | **67.4%** | 2.3% | 17.7% | 5.2% | 7.3% |
| E3 | **65.9%** | 2.1% | 17.7% | 6.2% | 8.1% |
| D2 | **70.1%** | 1.9% | 15.1% | 4.9% | 8.0% |

("There" is within one cell of the cell under the first slippery route point. A report needs 2.2 to 3 s to arrive.)

## Decision by the rule
"If erasure is below 10%, or explains less than a tenth of the misses, it is not worth fixing." Calm passes erase 11 to 24% of the marks they cross but explain at most 0.6% of the misses,
and passes of every kind together 5 to 6%. Both are below a tenth: stop. Calm passes are rare here because the task tests the brakes on every slippery stretch, so nearly every crossing
contains a stop. In a hall with fewer stops they would be more common; that was not measured.

**What limits the map is that two thirds of the missed stretches had not been visited by any robot since they became wet.** No better sensor or fusion can report a place nobody has been to. That information would have
to come from whoever made the floor wet, which is the question of phase 6 (`docs/PHASE6.md`).

## What was not done
Steps 2 to 4 of the specification. The code that had been prepared for weighting "dry" evidence was removed again, as no driver uses it; the measuring tool and a test that pins the maps of phase 5 stay.

## Notes
- The calm limits (1.0 m/s2, 0.5 rad/s) were set before the results; with 2.0 m/s2 the conclusion is the same.
- One cell per stretch (under the first slippery point) represents the miss; the flagged state is sampled every 2 s.
