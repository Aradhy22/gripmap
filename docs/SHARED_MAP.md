# Phase 5: does it help when robots warn each other? (drivers E and A+)

The project's question: **can robots that share what they feel about the floor drive faster at the
same safety than robots that do not?** Task, score and worlds are those of phases 3 and 4
(`TASK.md`, frozen): about 10 robots share a hall and its floor, mopped stretches last for many
trips, robots do not touch each other.

Starting point at 1% incidents on test worlds: D 1.075 m/s (feels the floor, no map), F 1.146 (knows
everything). D fails 5.9% of protective stops in the first metre of a slippery stretch and 1.2%
later in it: it has not felt anything yet. A robot that was there before has.

## Comparisons, fixed before any result

| Driver | Own sensor | Map | Tells us |
|---|---|---|---|
| D (phase 4) | yes | none | starting point |
| **E-own** | yes | **only its own reports** | is it just remembering places? |
| **E** | yes | **reports of all robots in the hall** | |
| A+ | yes | reports of all robots | is learning needed, or is the map enough with rules? |
| E* | yes | true grip of every place any robot visited lately | the most a map could bring |
| F | | true grip everywhere | upper limit |

- **Main claim: E is faster than E-own at 1% incidents.** That difference is sharing, nothing else.
- E against D: what a map brings in total.
- E with 1, 2, 5 and 10 robots sharing: does every further robot help?
- Stop failures in the first metre, D against E-own against E, split by whether this robot was there
  before.

**How the claim is decided.** The expected difference is small (at most 0.07 m/s between D and F)
while seeds differ by about 0.014. So: the same test worlds for all drivers, at least 60 000 trips per
driver, differences paired by world, 95% interval by bootstrap over worlds and seeds, 3 seeds (5
if the interval then still contains zero and its width is the reason). Sharing helps if the
interval of E minus E-own lies above zero. If not, the result is "no measurable gain", and that is
what will be reported. Nothing is chosen on test worlds.

One policy serves E and E-own: in training each hall's robots are split into sharing groups of 1,
2, 5 or 10 at random, so that the policy learns to use maps of every quality, and the only
difference in the test is whose reports arrive.

## The map

Grid of 0.25 m cells. Each cell holds the belief that the floor there is slippery (grip below 0.3 for
soft rubber) and how much is known.

- **Reports.** A robot reports for places it has passed. It may wait: a *hindsight* sensor looks at the
  readings from 2 s before until 2 s after it passed, which should say much more than the live
  sensor of D (it braked one metre later and slid, so it was slippery here too).
- **Evidence, not opinion.** A steady drive over a wet floor feels nothing and must not count as "dry":
  a report adds the log-odds of the estimate minus the log-odds of knowing nothing in that driving
  situation. Readings overlap in time, so one pass over a cell counts once.
- **Fusion.** Log-odds add up across passes and robots, spread a little to neighbouring cells, and fade
  towards "unknown" because floors dry and are mopped again. Fade time, spread and weights are
  fitted on training worlds.
- **Real-world dirt, in training and test:** position error 3 cm, reports arrive 0.2 to 1 s after they are
  made, 5% are lost.

Map quality is measured by itself before any driver is trained: how much of the floor ahead is
known, calibration, share of slippery stretches known before a robot enters, false alarms.

## Driver E

D plus, at the 12 points of the route ahead: the map's probability and how much is known there.
A+ is the tuned rules of F0 with the map's expected grip in place of the true one, cautious
where nothing is known, with the same tuning budget as before.

## Order and checkpoints

1. Hindsight sensor, map, quality of the map.
2. E* (one seed). If E* is less than 0.02 m/s above D, no map can help in this task: say so, train E once
   for the record, and stop.
3. A+ tuned; E with seeds 1 to 3.
4. Test scores of the comparisons above, fleet size, first metre.
5. Robustness of E without retraining: position error 10 and 20 cm, half of all reports lost, delay 5 s,
   one robot of ten that always reports "dry", or always "slippery".
6. Afterwards: the map in the viewer and shot 12 of `FILM.md`.

## Expectation, written before any result

E lands between D and F, around 1.10 m/s; most of the gain in the first metre; E-own in between,
because each robot also comes back to places itself; a second and fifth robot help more than the
tenth.
