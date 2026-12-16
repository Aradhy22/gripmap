#!/usr/bin/env python3
"""Write media/README.md from the clips in media/clips and the viewer's clip table."""
import json, subprocess, os, glob
BIN = "target/release/fleet-viewer"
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
open("media/README.md", "w").write(head + "\n".join(rows) + "\n")
