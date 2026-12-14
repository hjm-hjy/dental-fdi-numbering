#!/usr/bin/env python3
"""Ablation evaluation per protocol.md. All methods share cached raw detections."""
import os, json, collections
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))

def universal_to_fdi(u):  # u: 1..32 model class index+1
    if u <= 8:  return 19 - u
    if u <= 16: return 20 + (u - 8)
    if u <= 24: return 39 - (u - 16)
    return 40 + (u - 24)
FDI_LIST = [universal_to_fdi(u) for u in range(1, 33)]  # index = model class
FDI_SET = sorted(FDI_LIST)

split = json.load(open(os.path.join(HERE, "split.json")))
z = np.load(os.path.join(HERE, "detections.npz"))
def dets(fn):
    return z[fn+"_boxes"], z[fn+"_scores"]  # boxes normalised xyxy, scores (n,32)

# ---- priors ----
def median_prior(centres_by_fdi):
    return {fdi: np.median(np.array(pts), axis=0) for fdi, pts in centres_by_fdi.items() if pts}

gt_centres = collections.defaultdict(list)
for fn in split["prior"]:
    for g in split["gt"][fn]:
        b = g["box"]; gt_centres[g["fdi"]].append([(b[0]+b[2])/2, (b[1]+b[3])/2])
prior_gt = median_prior(gt_centres)

pred_centres = collections.defaultdict(list)
for fn in split["prior"]:
    boxes, scores = dets(fn)
    cls, conf = scores.argmax(1), scores.max(1)
    for b, c, cf in zip(boxes, cls, conf):
        if cf > 0.5:
            pred_centres[FDI_LIST[c]].append([(b[0]+b[2])/2, (b[1]+b[3])/2])
prior_pred = median_prior(pred_centres)
print("prior FDI coverage gt/pred:", len(prior_gt), len(prior_pred))
json.dump({str(k): v.tolist() for k, v in prior_gt.items()},
          open(os.path.join(HERE, "arch_prior_dentex_gt.json"), "w"))
json.dump({str(k): v.tolist() for k, v in prior_pred.items()},
          open(os.path.join(HERE, "arch_prior_dentex_pred.json"), "w"))

# ---- methods: return list of (box, fdi, conf) ----
def argmax_dets(boxes, scores, thr):
    cls, conf = scores.argmax(1), scores.max(1)
    return [(boxes[i], FDI_LIST[cls[i]], float(conf[i]))
            for i in range(len(boxes)) if conf[i] >= thr]

def hungarian(boxes, scores, prior, lam):
    cls, conf = scores.argmax(1), scores.max(1)
    keep = [i for i in range(len(boxes)) if conf[i] >= 0.25]
    if not keep: return []
    boxes_k, scores_k = boxes[keep], scores[keep]
    n = len(keep)
    centres = np.stack([(boxes_k[:,0]+boxes_k[:,2])/2, (boxes_k[:,1]+boxes_k[:,3])/2], 1)
    SIG_X, SIG_Y = 0.045, 0.09
    cost = np.zeros((n, 32 + n))
    for j, fdi in enumerate(FDI_LIST):
        px, py = prior[fdi]
        d2 = ((centres[:,0]-px)/SIG_X)**2 + ((centres[:,1]-py)/SIG_Y)**2
        cost[:, j] = -np.log(scores_k[:, j] + 1e-9) + lam * d2
    cost[:, 32:] = -np.log(0.25) + 3.5
    rows, cols = linear_sum_assignment(cost)
    return [(boxes_k[r], FDI_LIST[c], float(scores_k[r, c]))
            for r, c in zip(rows, cols) if c < 32]

METHODS = {
    "a_raw":           lambda b, s: argmax_dets(b, s, 0.25),
    "b_conf60":        lambda b, s: argmax_dets(b, s, 0.60),
    "c_top1":          lambda b, s: list({fdi: (box, fdi, cf) for box, fdi, cf in
                            sorted(argmax_dets(b, s, 0.25), key=lambda t: t[2])}.values()),
    "d_arch":          lambda b, s: hungarian(b, s, prior_gt, 1.0),
    "e_arch_predprior":lambda b, s: hungarian(b, s, prior_pred, 1.0),
    "f_hung_nopos":    lambda b, s: hungarian(b, s, prior_gt, 0.0),
}

def iou_matrix(pred_boxes, gt_boxes):
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)))
    p = np.array(pred_boxes); g = np.array(gt_boxes)
    xx1 = np.maximum(p[:,None,0], g[None,:,0]); yy1 = np.maximum(p[:,None,1], g[None,:,1])
    xx2 = np.minimum(p[:,None,2], g[None,:,2]); yy2 = np.minimum(p[:,None,3], g[None,:,3])
    inter = np.maximum(0, xx2-xx1) * np.maximum(0, yy2-yy1)
    ap = (p[:,2]-p[:,0])*(p[:,3]-p[:,1]); ag = (g[:,2]-g[:,0])*(g[:,3]-g[:,1])
    return inter / (ap[:,None] + ag[None,:] - inter + 1e-9)

def per_image_counts(pred, gt_list, iou_thr=0.5):
    """Sufficient statistics per image for aggregate metrics + bootstrap."""
    gt_fdi = [g["fdi"] for g in gt_list]
    pred_fdi = [f for _, f, _ in pred]
    ious = iou_matrix([b for b, _, _ in pred], [g["box"] for g in gt_list])
    matched = correct = 0
    if ious.size:
        r, c = linear_sum_assignment(-ious)
        for i, j in zip(r, c):
            if ious[i, j] >= iou_thr:
                matched += 1
                if pred_fdi[i] == gt_fdi[j]:
                    correct += 1
    slot_agree = sum(1 for f in FDI_SET if (f in pred_fdi) == (f in gt_fdi))
    return dict(n_pred=len(pred), n_unique=len(set(pred_fdi)), n_gt=len(gt_list),
                matched=matched, correct=correct, slot_agree=slot_agree,
                has_dup=int(len(pred) > len(set(pred_fdi))))

def aggregate(rows):
    n_pred = sum(r["n_pred"] for r in rows); n_gt = sum(r["n_gt"] for r in rows)
    matched = sum(r["matched"] for r in rows); correct = sum(r["correct"] for r in rows)
    prec = correct / n_pred if n_pred else 0; rec = correct / n_gt if n_gt else 0
    return dict(
        n_images=len(rows), n_pred=n_pred, n_gt=n_gt,
        dup_rate=(n_pred - sum(r["n_unique"] for r in rows)) / n_pred if n_pred else 0,
        dup_image_frac=sum(r["has_dup"] for r in rows) / len(rows) if rows else 0,
        numbering_acc=correct / matched if matched else 0,
        correct_recall=rec, correct_precision=prec,
        correct_f1=2*prec*rec/(prec+rec) if prec+rec else 0,
        slot_agree=sum(r["slot_agree"] for r in rows) / (32*len(rows)) if rows else 0,
    )

results = {}
per_image = {}
for iou_thr, tag in [(0.5, "iou50"), (0.3, "iou30")]:
    results[tag] = {}
    for name, fn_method in METHODS.items():
        rows = []
        for fn in split["eval"]:
            boxes, scores = dets(fn)
            pred = fn_method(boxes, scores)
            rows.append(per_image_counts(pred, split["gt"][fn], iou_thr))
        if tag == "iou50":
            per_image[name] = rows
        results[tag][name] = aggregate(rows)
        # strata by missing count
        for lo, hi, label in [(0,0,"miss0"), (1,3,"miss1_3"), (4,32,"miss4p")]:
            srows = [r for r, fn in zip(rows, split["eval"])
                     if lo <= 32 - len(split["gt"][fn]) <= hi]
            results[tag][name+"_"+label] = aggregate(srows)

# paired bootstrap (iou50): d vs c, d vs a on key metrics
rng = np.random.default_rng(20261214)
N = len(split["eval"])
boot = {}
for other in ["c_top1", "a_raw", "f_hung_nopos"]:
    diffs = collections.defaultdict(list)
    for _ in range(2000):
        idx = rng.integers(0, N, N)
        for metric in ["dup_rate", "numbering_acc", "correct_recall", "correct_f1", "slot_agree"]:
            d = aggregate([per_image["d_arch"][i] for i in idx])[metric]
            o = aggregate([per_image[other][i] for i in idx])[metric]
            diffs[metric].append(d - o)
    boot[f"d_arch_minus_{other}"] = {
        m: dict(mean=float(np.mean(v)), ci95=[float(np.percentile(v,2.5)), float(np.percentile(v,97.5))])
        for m, v in diffs.items()}
results["bootstrap"] = boot

# failure / example mining: images where d fixes duplicates, and where d still errs
examples = []
for i, fn in enumerate(split["eval"]):
    a, d = per_image["a_raw"][i], per_image["d_arch"][i]
    examples.append(dict(file=fn, gt=len(split["gt"][fn]),
        a_pred=a["n_pred"], a_dup=a["n_pred"]-a["n_unique"], a_correct=a["correct"],
        d_pred=d["n_pred"], d_correct=d["correct"], d_matched=d["matched"]))
examples_sorted = sorted(examples, key=lambda e: (e["d_correct"]-e["a_correct"]), reverse=True)
results["examples_best_gain"] = examples_sorted[:10]
results["examples_worst"] = examples_sorted[-10:]

json.dump(results, open(os.path.join(HERE, "results.json"), "w"), indent=1)

def fmt(m):
    return (f"dup% {m['dup_rate']*100:5.2f} | dupImg% {m['dup_image_frac']*100:5.1f} | "
            f"numAcc% {m['numbering_acc']*100:5.2f} | corrRec% {m['correct_recall']*100:5.2f} | "
            f"corrPrec% {m['correct_precision']*100:5.2f} | F1% {m['correct_f1']*100:5.2f} | "
            f"slot% {m['slot_agree']*100:5.2f} | pred {m['n_pred']}")
for tag in ["iou50", "iou30"]:
    print(f"\n=== {tag} overall (eval {len(split['eval'])} imgs) ===")
    for name in METHODS:
        print(f"{name:18s}", fmt(results[tag][name]))
    for label in ["miss0", "miss1_3", "miss4p"]:
        print(f"--- {label} ---")
        for name in METHODS:
            m = results[tag][name+"_"+label]
            print(f"{name:18s} n={m['n_images']:3d}", fmt(m))
print("\n=== bootstrap d minus other (pp) ===")
for k, v in boot.items():
    for m, s in v.items():
        print(k, m, f"{s['mean']*100:+.2f} [{s['ci95'][0]*100:+.2f}, {s['ci95'][1]*100:+.2f}]")
print("\nbest gain examples", examples_sorted[:5])
print("worst examples", examples_sorted[-5:])
