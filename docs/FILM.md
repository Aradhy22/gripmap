# Footage for the project video

At the end of the project there will be a motion graphics video that explains it. This file says
what is filmed and how, so that every clip can be made again, also with later drivers.

## How

`gripmap-viewer --film SHOT` renders offline: simulated time advances by exactly one frame at a time,
however long a frame takes, so motion is perfectly smooth. Frames go straight to `ffmpeg`.

- 2560 x 1440, 60 frames per second, highest quality; H.264, visually lossless (CRF 14), yuv420p.
- Always two versions: **clean** (no panels, no text, for graphics on top) and, where it helps,
  **panels** (with the dashboard).
- Beside each clip a `.json` with one entry per frame: time, camera position and projection, each
  robot's pose, speed, commanded speed, true grip, the sensor's P(slippery), stop state and
  distance. With it, labels and lines can be pinned to things in the picture exactly.
- Slow motion by rendering more simulated frames, never by stretching.
- Clips in `media/clips/` (not in git), list with a still of each in `media/README.md`. One script,
  `scripts/film.sh`, renders all or one.
- Nothing staged: robots drive with the real trained models and physics. Places, routes, start times
  and cameras may be chosen; outcomes may not be faked. Each clip notes its driver, seed and
  whether it shows a typical or a rare event, with the rate from the results.

## The stage

The approved warehouse (24 x 16 m) with the phase 3 task in it: a fixed route down the main
aisle and around a corner, one freshly mopped stretch, a wet-floor sign, protective stops.
Same floor, robot, start and stop for every driver, so that clips can be put side by side.

A protective stop needs to be understood without words: a person stepping into the aisle. If no
good freely licensed (CC0) figure is available, use a clearly stylised one (a plain matt
mannequin or a red light curtain with the 0.70 m line on the floor), never a bad human.

## Shots

| # | Shot | Shows | Cameras |
|---|---|---|---|
| 01 | Hero | the robot, slow orbit, lidar turning, light strip | orbit; wheel close-up; low front; deck from above |
| 02 | Warehouse | empty hall, mopped floor, lamps reflected | slow dolly along the aisle; high wide; low across the wet stretch |
| 03 | The problem | same robot at 1.5 m/s, person steps out: stops on dry floor, slides past on wet | side tracking; overhead with distance; wheel close-up, slow motion |
| 04 | Blind and careful (A) | slow everywhere | chase; overhead |
| 05 | Learned, no floor knowledge (C) | fast, then fails or scrapes by at the wet stretch | chase; side |
| 06 | Feels the floor (D) | fast, notices, slows, speeds up again; light strip and P(slippery) | chase; low front; overhead; wheel close-up |
| 07 | Knows everything (F) | slows before the stretch | chase; overhead |
| 08 | Race | A, C, D, F on the same route, same camera, for a split screen | overhead; side |
| 09 | Fleet | 12 robots working | overview; chase through traffic; timelapse from above |
| 10 | Learning | the same route with a policy after 1, 5, 20 and 150 million steps | overhead; chase |
| 11 | First metre | D enters the wet stretch, person steps out at once: what phase 5 is about | side; overhead |
| 12 | Shared map | one robot feels, a robot that has not been there slows before the stretch; D, E-own and E side by side | chase (follows the newcomer), overhead and fixed side as in 06 and 08 |

Camera moves are slow and simple with eased starts and ends. Every shot runs 1 to 2 s longer at both
ends than needed, for cutting.

## Shot 12, the shared map (phase 5)

Two robots on the stage: the *scout* meets the person 0.8 m into the mopped stretch (mop age 160 s), slides and
feels it; the *newcomer* stands at the far end of the aisle for 6 s and then drives the same route, so that it has
never been on the stretch. Drivers: E1 with robots in groups of two (reports shared, caution 0.396), the same
policy with a group of one (E-own, same caution, so that sharing is the only difference), and D1 for the split
screen. The map is drawn on the floor (key L in the viewer; always on in `12_shared_*` and the E clips): blue is
believed dry, amber to red slippery, clear nothing known, and it fades as the map does. It is the driver's real
map, made from reports, never the true floor. Clips: `12_shared_chase|overhead|side` (clean, `chase` and `overhead`
also with panels), `12_split_D|Eown|E_overhead|side` for a split screen.

How the example was picked and what it is worth: world seed from the 40 validation worlds (`Split::Test`
indices 0 to 39, none of the test worlds), the one with the largest difference in entry speed between E and E-own
(0.40 m/s; over all 40: 0.24 to 0.40, median 0.30; nobody had an incident). Mop age and the scout's stop place were
chosen by hand (a fresh mop made E fail its own stop in every seed). It is an illustration of the mechanism on one
stage, not a statistic: the statistic is in `docs/results/phase5/RESULTS.md` (E is 0.041 m/s faster than E-own at
equal 1% incidents). Sharing does **not** make the first metre safer (RESULTS.md); these clips show a robot slowing
before a place that another robot has already felt, nothing else. No person steps in for the newcomer.
`gripmap-viewer --film-probe12` repeats the search; `gripmap-viewer --stage d|e|e-own [--seed IDX]` runs the same pair live.
