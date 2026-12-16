#!/bin/bash
# Render the footage of docs/FILM.md.
#   scripts/film.sh            all clips (clean, and with panels where a clip has them)
#   scripts/film.sh NAME...    only these clips (e.g. 03_problem_wet_side)
#   NOPANELS=1 / ONLYPANELS=1 scripts/film.sh   only the clean or only the panels versions
#   scripts/film.sh --stills   also write the 640 px jpg stills of media/stills
# Clips go to media/clips (not in git), stills to media/stills (in git).
# Needs: cargo, ffmpeg, a GPU. Drivers: models/*.policy; shot 10 needs runs/film/policies (see runs/film/README.md).
set -e
cd "$(dirname "$0")/.."
. ~/.cargo/env 2>/dev/null || true
cargo build --release -p fleet-viewer
BIN=target/release/fleet-viewer
OUT=media/clips
mkdir -p "$OUT" media/stills
STILLS=0
NAMES=()
for a in "$@"; do
  if [ "$a" = "--stills" ]; then STILLS=1; else NAMES+=("$a"); fi
done
if [ ${#NAMES[@]} -eq 0 ]; then
  mapfile -t LIST < <($BIN --film-list)
else
  LIST=()
  for n in "${NAMES[@]}"; do LIST+=("$($BIN --film-list | awk -v n="$n" '$1==n')"); done
fi
for line in "${LIST[@]}"; do
  name=$(echo "$line" | cut -f1); panels=$(echo "$line" | cut -f2)
  # A finished clip has its telemetry file; FORCE=1 renders it again.
  if [ -z "$ONLYPANELS" ] && { [ ! -f "$OUT/$name.json" ] || [ -n "$FORCE" ]; }; then
    $BIN --film "$name" --out "$OUT" 2>&1 | grep -v "INFO\|WARN" | grep -i "frames in\|error\|inside\|camera on\|panick" || true
    [ -f "$OUT/$name.json" ] || echo "FAILED $name" >> runs/film/failed.txt
  fi
  if [ -z "$NOPANELS" ] && [ "$panels" = "panels" ] && { [ ! -f "$OUT/${name}_panels.json" ] || [ -n "$FORCE" ]; }; then
    $BIN --film "$name" --panels --out "$OUT" 2>&1 | grep -v "INFO\|WARN" | grep -i "frames in\|error\|inside\|camera on\|panick" || true
    [ -f "$OUT/${name}_panels.json" ] || echo "FAILED ${name}_panels" >> runs/film/failed.txt
  fi
done
if [ $STILLS = 1 ] || [ ${#NAMES[@]} -eq 0 ]; then
  for f in "$OUT"/*.mp4; do
    b=$(basename "$f" .mp4)
    d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")
    ffmpeg -y -loglevel error -ss "$(python3 -c "print($d*0.5)")" -i "$f" -frames:v 1 -vf scale=640:-1 -q:v 3 media/stills/$b.jpg
  done
fi
python3 scripts/film_readme.py
