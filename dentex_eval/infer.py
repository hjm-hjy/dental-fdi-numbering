#!/usr/bin/env python3
"""Cache raw detections (boxes + full 32-class scores) for prior+eval images."""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IN_W, IN_H = 1024, 512
_sess = None

def init():
    global _sess
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    _sess = ort.InferenceSession(os.path.join(ROOT, "yolo26s-seg-teeth.onnx"),
                                 sess_options=so, providers=["CPUExecutionProvider"])

def nms(boxes, scores, thr=0.45):
    idx = scores.argsort()[::-1]; keep = []
    while len(idx):
        i = idx[0]; keep.append(i)
        if len(idx) == 1: break
        rest = idx[1:]
        xx1 = np.maximum(boxes[i,0], boxes[rest,0]); yy1 = np.maximum(boxes[i,1], boxes[rest,1])
        xx2 = np.minimum(boxes[i,2], boxes[rest,2]); yy2 = np.minimum(boxes[i,3], boxes[rest,3])
        inter = np.maximum(0, xx2-xx1) * np.maximum(0, yy2-yy1)
        ai = (boxes[i,2]-boxes[i,0])*(boxes[i,3]-boxes[i,1])
        ar = (boxes[rest,2]-boxes[rest,0])*(boxes[rest,3]-boxes[rest,1])
        idx = rest[inter/(ai+ar-inter+1e-9) < thr]
    return keep

def work(fn):
    from PIL import Image
    img = Image.open(os.path.join(HERE, "xrays", fn)).convert("RGB")
    x = np.asarray(img.resize((IN_W, IN_H)), dtype=np.float32) / 255.0
    out0, _proto = _sess.run(None, {_sess.get_inputs()[0].name: x.transpose(2,0,1)[None]})
    pred = out0[0].T
    nc = 32
    boxes_xywh, scores = pred[:, :4], pred[:, 4:4+nc]
    cls, conf = scores.argmax(1), scores.max(1)
    m = conf > 0.10   # cache low; methods apply their own thresholds
    boxes_xywh, scores, cls, conf = boxes_xywh[m], scores[m], cls[m], conf[m]
    boxes = np.empty_like(boxes_xywh)
    boxes[:,0] = boxes_xywh[:,0]-boxes_xywh[:,2]/2; boxes[:,1] = boxes_xywh[:,1]-boxes_xywh[:,3]/2
    boxes[:,2] = boxes_xywh[:,0]+boxes_xywh[:,2]/2; boxes[:,3] = boxes_xywh[:,1]+boxes_xywh[:,3]/2
    keep = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        keep += [idx[i] for i in nms(boxes[idx], conf[idx])]
    keep = np.array(sorted(keep, key=lambda i: -conf[i]))
    # normalise boxes to [0,1]
    nb = boxes[keep] / np.array([IN_W, IN_H, IN_W, IN_H], dtype=np.float32)
    return fn, nb.astype(np.float32), scores[keep].astype(np.float32)

if __name__ == "__main__":
    split = json.load(open(os.path.join(HERE, "split.json")))
    files = split["prior"] + split["eval"]
    cache = os.path.join(HERE, "detections.npz")
    done = {}
    if os.path.exists(cache):
        z = np.load(cache)
        done = {k[:-6]: (z[k], z[k[:-6]+"_scores"]) for k in z.files if k.endswith("_boxes")}
        print("cached", len(done))
    todo = [f for f in files if f not in done]
    print("to infer", len(todo))
    t0 = time.time()
    if todo:
        with Pool(4, initializer=init) as pool:
            for i, (fn, boxes, scores) in enumerate(pool.imap_unordered(work, todo, chunksize=4)):
                done[fn] = (boxes, scores)
                if (i+1) % 50 == 0:
                    print(i+1, "elapsed", round(time.time()-t0,1), flush=True)
                    out = {}
                    for f2, (b2, s2) in done.items():
                        out[f2+"_boxes"] = b2; out[f2+"_scores"] = s2
                    np.savez_compressed(cache, **out)  # checkpoint
    out = {}
    for fn, (boxes, scores) in done.items():
        out[fn+"_boxes"] = boxes; out[fn+"_scores"] = scores
    np.savez_compressed(cache, **out)
    print("saved", cache, len(done), "images, total sec", round(time.time()-t0,1))
