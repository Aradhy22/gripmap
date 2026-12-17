#!/usr/bin/env python3
"""Write media/README.md from the clips in media/clips and the viewer's clip table."""
import json, subprocess, os, glob
BIN = "target/release/gripmap-viewer"
info = {}
for line in subprocess.check_output([BIN, "--film-info"], text=True).splitlines():
    n, shot, drv, what, rate = line.split("\t")
    info[n] = (shot, drv, what, rate)
rows = []
for mp4 in sorted(glob.glob("media/clips/*.mp4")):
    b = os.path.basename(mp4)[:-4]
    base = b[:-7] if b.endswith("_panels") else b
    if base not in info:
        continue
    shot, drv, what, rate = info[base]
    d = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp4], text=True))
    outcome = ""
    try:
        j = json.load(open(mp4[:-4] + ".json"))
        t = j.get("trip")
        if j.get("trigger"):
            outcome = f"stop {j['stop_distance_m']:.2f} m of 0.70 ({'FAILED' if j['stop_failed'] else 'ok'})"
        if t and j.get("trigger"):
            outcome += f"; trip {t['incident']}"
    except Exception:
        pass
    still = f"stills/{b}.jpg"
    rows.append(f"| `{b}.mp4` | {d:.1f} s | {drv} | 1 | {what} {('Outcome: ' + outcome + '.') if outcome else ''} | {rate} | ![]({still}) |")
head = """# Footage for the project video

Rendered by `scripts/film.sh` (see `docs/FILM.md`): 2560 x 1440, 60 fps, H.264 CRF 14, drawn at 1.5x (the first three hero clips at 2x) and
scaled down. Clips are in `media/clips/` (not in git), each with a `.json` of per-frame telemetry
(camera, robot, sensor, stop, pixel positions). Stills are 640 px jpgs. `_panels` files have the dashboard.
Outcomes are not faked: the real trained models drive the real physics; places and cameras are chosen.
Seed: the stage is fixed (no random draws); every clip is the same each time it is rendered.

The stage: the approved warehouse, a 3.2 m stretch of the aisle mopped at time zero (soft rubber tyres,
20 kg payload), the route down the aisle and left round a corner, a person stepping into the aisle
2.3 m into the stretch (shot 11: 0.25 m before it). Overhead versions show the task's limit: the
robot's front must be at rest within 0.70 m of where it was when the person stepped in. Stop distances are
measured to where the robot really comes to rest, also when that is beyond the limit.

| File | Length | Driver | Seed | What it shows | Typical or rare | Still |
|---|---|---|---|---|---|---|
"""
tail = """
## Shot 12: how the example was picked

The clips `12_*` show two robots on the stage with the real drivers and the real shared map (the map on the floor is
the drivers' own belief, made from the reports of the robots, never the true floor). **They are an illustration of the
mechanism on one stage and one seed, not a statistic.**

- Scout: meets the person 0.8 m into the mopped stretch (mop age 160 s), slides, feels it, reports. Newcomer: starts 6 s
  later from further back, has never been on the stretch. For the newcomer no person steps in.
- World seed: one of the 40 validation worlds (`Split::Test` indices 0 to 39, none of the test worlds), chosen as the one
  where the newcomer of E-own entered the stretch fastest compared with the newcomer of E: 0.40 m/s faster; over all 40
  seeds the difference was 0.24 to 0.40 m/s, median 0.30; nobody had an incident in any of them
  (`runs/film/shot12_seeds.txt`, `gripmap-viewer --film-probe12`). Mop age and stop place were chosen by hand: with a fresh mop
  E failed its own protective stop in every seed (that stage is harder than the average task trip).
- Same policy for E and E-own (E1, caution 0.396, groups of 2 against a group of one), so that sharing is the only
  difference. D1 (caution 0.577) for the left half of the split screen.
- Newcomer entering the stretch (x = 0): E 1.05 m/s, E-own 1.46, D 1.46 (D slows to 1.06 on average inside the stretch after it
  feels it). The test statistic is smaller: E is 0.041 m/s faster than E-own at equal 1% incidents
  (`docs/results/phase5/RESULTS.md`). Sharing does not make the first metre safer (same file), and these clips do not show that.
- Why a robot that slows here is faster on average: told where the floor is slippery, the same policy reaches 1% incidents at a
  lower caution setting (0.396, 0.503 and 0.398 with 10 robots sharing against 0.880, 0.596 and 0.594 alone, seeds 1 to 3), so it may drive
  faster everywhere else.
- Seen in the E clips: after the newcomer has crossed the wet stretch calmly, most of the amber mark has turned blue. Calm driving on wet floor
  feels like dry floor, and the map believes it. That is how the map really behaves, not a drawing fault; it is rare in the task
  (`docs/results/mapfix/RESULTS.md`).
"""
open("media/README.md", "w").write(head + "\n".join(rows) + "\n" + tail)
