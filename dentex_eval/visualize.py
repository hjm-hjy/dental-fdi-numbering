#!/usr/bin/env python3
"""Side-by-side a_raw vs d_arch panels for mined examples (after evaluate.py)."""
import os, json
import numpy as np
from PIL import Image, ImageDraw
import evaluate as E  # reuses methods/priors; prints tables on import

HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, "results.json")))
picks = [e["file"] for e in res["examples_best_gain"][:3]] + \
        [e["file"] for e in res["examples_worst"][-2:]]

def draw(fn, method):
    img = Image.open(os.path.join(HERE, "xrays", fn)).convert("RGB")
    W, H = img.size
    boxes, scores = E.dets(fn)
    pred = E.METHODS[method](boxes, scores)
    dr = ImageDraw.Draw(img)
    seen = {}
    for box, fdi, cf in pred:
        dup = fdi in seen; seen[fdi] = True
        x1, y1, x2, y2 = box[0]*W, box[1]*H, box[2]*W, box[3]*H
        col = (255, 60, 60) if dup else (60, 255, 120)
        dr.rectangle([x1, y1, x2, y2], outline=col, width=max(2, W//700))
        dr.text((x1+2, y1+2), str(fdi), fill=(255, 255, 0))
    img.thumbnail((1100, 600))
    return img

os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
for fn in picks:
    a, d = draw(fn, "a_raw"), draw(fn, "d_arch")
    canvas = Image.new("RGB", (a.width, a.height + d.height + 30), (20, 20, 20))
    canvas.paste(a, (0, 30)); canvas.paste(d, (0, 30 + a.height))
    ImageDraw.Draw(canvas).text((6, 6), f"{fn}  top=a_raw (red=dup FDI)  bottom=d_arch",
                                fill=(255, 255, 255))
    out = os.path.join(HERE, "figures", fn.replace(".png", "_a_vs_d.png"))
    canvas.save(out); print(out)
