# Fixing the map's weak spot (before phase 6)

**Outcome: stopped at step 1.** Calm passes explain at most 0.6% of what the map misses, see
`results/mapfix/RESULTS.md`.

## The problem
In film shot 12 one robot slides on a wet stretch and marks it. The next one crosses it calmly, feels
nothing, reports "dry", and most of the mark is gone although the floor is still wet (grip 0.20).
`SHARED_MAP.md` asked for the opposite ("a steady drive over a wet floor feels nothing and must not
count as dry"). The first attempt at that (subtracting what the driving situation alone says) made the
map worse, so phase 5 used a constant base rate, and with it every calm pass counts as evidence for dry.
Two more suspects: the hindsight sensor and the fusion were fitted on drivers that do not read a map,
while a warned robot drives gently and therefore feels even less.

So far this was seen in one run. Measure first, then fix.

## Steps
1. **Measure** on training worlds, map driven by E1 to E3 at their settings (groups of 10) and by D2:
   - *erasure*: of the cells that are flagged (P > 0.5) and truly slippery when a robot crosses them without a
     hard brake or turn, the share no longer flagged 5 s later while the floor is still slippery;
   - the same for the true change: cells that have dried, share no longer flagged after such a pass;
   - how much of the missed slippery stretches coming into view were flagged before and erased.
   **If erasure is below 10%, or explains less than a tenth of the misses, it is not worth fixing: report and stop.**
2. **Fix.** Candidates: (a) a smaller weight for evidence of "dry"; (b) weight of "dry" evidence by how hard
   the tyres were worked in the window (force or current against what dry floor allows), learned or fitted;
   (c) hindsight sensor and fusion fitted on drives of E as well; combinations. Chosen on training worlds by
   the skill of the map (score of phase 5) under E's own driving, confirmed once on validation worlds.
   **Go on only if on validation the skill is not lower than now and erasure is at least halved.**
3. **Train** the driver again with the new map, seeds 1 to 3, everything else as for E. Call it E+.
4. **Score on fresh test worlds**: `Split::Test` from index 200 000 (the worlds from 100 000 have been looked at).
   D, E-own, E and E+ (groups of 10 and of 1), 3 seeds, 64 worlds, 20 000 trips per run, protocol of phase 5.
   Also the first metre by who was there before, and the robustness runs "always dry" and "always slippery".

## How it is decided, fixed before any result
- The fix helps if the 95% interval of E+ minus E (groups of 10, equal 1% incidents, fresh test worlds) lies above
  zero. Then E+ becomes the driver of the project. If not: "no measurable gain", and E stays.
- First metre: stops where only others had been before, E+ against E, difference with interval. Reported either way.
- E against E-own and D on the fresh worlds is a repetition of the phase 5 claim and is reported either way.
- One round. No second fix after the test worlds have been looked at.

## Expectation, written before any result
E* (a perfect map) is 0.03 m/s above E, so the fix can bring at most that; 0.005 to 0.015 m/s is likely,
which may be too little to show. Failures where only others had been should fall.
