#!/usr/bin/env python3
"""Contact sheet of still images: montage.py OUT.jpg COLS IMG..."""
import sys
from PIL import Image
out, cols, imgs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
ims = [Image.open(p).convert("RGB") for p in imgs]
w = 640
ims = [i.resize((w, int(i.height * w / i.width))) for i in ims]
h = ims[0].height
rows = (len(ims) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * h))
for k, i in enumerate(ims):
    sheet.paste(i, ((k % cols) * w, (k // cols) * h))
sheet.save(out, quality=88)
