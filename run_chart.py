#!/usr/bin/env python3
"""Single-image demo: panoramic X-ray -> structured dental chart.
Usage: python3 run_chart.py [image]   (default sample_pano.png)
Outputs: <stem>_chart.json, <stem>_chart.png, <stem>_annotated.png
"""
import os, sys, json
import numpy as np
from PIL import Image, ImageDraw
import onnxruntime as ort
import chart as C

HERE = os.path.dirname(os.path.abspath(__file__))
IN_W, IN_H = 1024, 512

def nms(boxes, scores, thr=0.45):
    idx = scores.argsort()[::-1]; keep = []
    while len(idx):
        i = idx[0]; keep.append(i)
        if len(idx) == 1: break
        rest = idx[1:]
        xx1 = np.maximum(boxes[i,0], boxes[rest,0]); yy1 = np.maximum(boxes[i,1], boxes[rest,1])
        xx2 = np.minimum(boxes[i,2], boxes[rest,2]); yy2 = np.minimum(boxes[i,3], boxes[rest,3])
        inter = np.maximum(0, xx2-xx1)*np.maximum(0, yy2-yy1)
        ai = (boxes[i,2]-boxes[i,0])*(boxes[i,3]-boxes[i,1])
        ar = (boxes[rest,2]-boxes[rest,0])*(boxes[rest,3]-boxes[rest,1])
        idx = rest[inter/(ai+ar-inter+1e-9) < thr]
    return keep

def detect(img_path):
    sess = ort.InferenceSession(os.path.join(HERE, "yolo26s-seg-teeth.onnx"),
                                providers=["CPUExecutionProvider"])
    img = Image.open(img_path).convert("RGB")
    x = np.asarray(img.resize((IN_W, IN_H)), dtype=np.float32)/255.0
    out0, _ = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2,0,1)[None]})
    pred = out0[0].T; nc = 32
    bw, scores = pred[:, :4], pred[:, 4:4+nc]
    cls, conf = scores.argmax(1), scores.max(1)
    m = conf > 0.10
    bw, scores, cls, conf = bw[m], scores[m], cls[m], conf[m]
    boxes = np.empty_like(bw)
    boxes[:,0] = bw[:,0]-bw[:,2]/2; boxes[:,1] = bw[:,1]-bw[:,3]/2
    boxes[:,2] = bw[:,0]+bw[:,2]/2; boxes[:,3] = bw[:,1]+bw[:,3]/2
    keep = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        keep += [idx[i] for i in nms(boxes[idx], conf[idx])]
    keep = np.array(sorted(keep, key=lambda i: -conf[i]))
    nb = boxes[keep]/np.array([IN_W, IN_H, IN_W, IN_H], dtype=np.float32)
    return img, nb.astype(np.float32), scores[keep].astype(np.float32)

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "sample_pano.png")  # bring your own image
    img, boxes, scores = detect(path)
    builder = C.ChartBuilder()
    ch = builder.build(boxes, scores, image_name=os.path.basename(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    json.dump(ch, open(os.path.join(HERE, stem+"_chart.json"), "w"), indent=1)
    C.render_chart(ch, os.path.join(HERE, stem+"_chart.png"),
                   title=f"Dental chart  {os.path.basename(path)}  "
                         f"P={ch['summary']['present']} A={ch['summary']['absent']} "
                         f"?={ch['summary']['uncertain']}")
    W, H = img.size; dr = ImageDraw.Draw(img)
    for t in ch["teeth"]:
        if not t["box"]: continue
        x1, y1, x2, y2 = t["box"][0]*W, t["box"][1]*H, t["box"][2]*W, t["box"][3]*H
        col = (255, 170, 40) if t["state"] == "uncertain" else (60, 230, 120)
        dr.rectangle([x1, y1, x2, y2], outline=col, width=max(2, W//600))
        dr.text((x1+3, y1+3), str(t["fdi"]) + ("?" if t["state"] == "uncertain" else ""),
                fill=(255, 255, 0))
    img.save(os.path.join(HERE, stem+"_annotated.png"))
    print(json.dumps(ch["summary"], indent=1))
    print("review:", [(t["fdi"], t["proposed_state"], t["confidence"], t["p_error"])
                      for t in ch["teeth"] if t["needs_review"]])
