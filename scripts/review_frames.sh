#!/bin/bash
# review_frames.sh NAME... : four frames (start, third, two thirds, end) of each clip as one contact sheet /tmp/review/NAME.jpg
mkdir -p /tmp/review
for n in "$@"; do
  f=media/clips/$n.mp4
  d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $f)
  i=0; imgs=()
  for t in 0.05 $(python3 -c "d=$d; print(d/3, 2*d/3, d-0.1)"); do
    ffmpeg -y -loglevel error -ss $t -i $f -frames:v 1 /tmp/review/${n}_$i.png; imgs+=(/tmp/review/${n}_$i.png); i=$((i+1))
  done
  python3 scripts/montage.py /tmp/review/$n.jpg 2 "${imgs[@]}"
done
