#!/bin/bash
# check_clips.sh NAME... : decode each clip completely (errors), compare the frame count with its json,
# look for black frames and for frozen stretches. Prints one line per clip.
cd "$(dirname "$0")/.."
for n in "$@"; do
  f=media/clips/$n.mp4
  err=$(ffmpeg -v error -i "$f" -f null - 2>&1 | head -3)
  frames=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$f")
  jf=$(python3 -c "import json;print(json.load(open('media/clips/$n.json'))['frames'])")
  black=$(ffmpeg -v info -i "$f" -vf blackdetect=d=0.05:pix_th=0.05 -an -f null - 2>&1 | grep -c black_start)
  frozen=$(ffmpeg -v info -i "$f" -vf freezedetect=n=0.0005:d=1.0 -an -f null - 2>&1 | grep -c freeze_start)
  echo "$n decode_errors=[${err}] frames=$frames json_frames=$jf black_segments=$black frozen_segments=$frozen"
done
