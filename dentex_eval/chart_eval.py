#!/usr/bin/env python3
"""Export Gaussian prior params; calibrate uncertainty margin threshold on
prior-split out-of-fold assignments; validate chart + uncertainty flags
on the 300-image eval split."""
import os, sys, json, collections
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chart as C

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
split = json.load(open(os.path.join(HERE, "split.json")))
z = np.load(os.path.join(HERE, "detections.npz"))
def dets(fn): return z[fn+"_boxes"], z[fn+"_scores"]

def gauss_params(files):
    cent = collections.defaultdict(list)
    for fn in files:
        for g in split["gt"][fn]:
            b = g["box"]; cent[g["fdi"]].append([(b[0]+b[2])/2, (b[1]+b[3])/2])
    slots = {}
    for fdi, pts in cent.items():
        pts = np.array(pts); cov = np.cov(pts.T)
        cov = np.diag(np.diag(cov)) + 1e-5*np.eye(2)  # diag: CV-selected config
        slots[str(fdi)] = dict(mean=pts.mean(0).tolist(),
                               inv_cov=np.linalg.inv(cov).tolist(), n=len(pts))
    return dict(lambda_=0.25, slots=slots)

def write_prior(files, path):
    p = gauss_params(files)
    json.dump(dict(**{"lambda": p["lambda_"]}, slots=p["slots"]), open(path, "w"))
    return path

def iou_matrix(pb, gb):
    if len(pb) == 0 or len(gb) == 0: return np.zeros((len(pb), len(gb)))
    p = np.array(pb); g = np.array(gb)
    xx1 = np.maximum(p[:,None,0], g[None,:,0]); yy1 = np.maximum(p[:,None,1], g[None,:,1])
    xx2 = np.minimum(p[:,None,2], g[None,:,2]); yy2 = np.minimum(p[:,None,3], g[None,:,3])
    inter = np.maximum(0, xx2-xx1)*np.maximum(0, yy2-yy1)
    ap = (p[:,2]-p[:,0])*(p[:,3]-p[:,1]); ag = (g[:,2]-g[:,0])*(g[:,3]-g[:,1])
    return inter/(ap[:,None]+ag[None,:]-inter+1e-9)

def assigned_records(builder, files):
    """per assigned tooth: margin, confidence, correct? ; per absent slot: flagged, gt_present"""
    recs, absent = [], []
    for fn in files:
        boxes, scores = dets(fn)
        bk, sk, centres, cost, assigned = builder.assign(boxes, scores)
        gt = split["gt"][fn]; gt_fdi = [g["fdi"] for g in gt]
        pred = [(bk[i], C.FDI_LIST[j]) for i, j in assigned]
        ious = iou_matrix([b for b, _ in pred], [g["box"] for g in gt])
        correct = [False]*len(pred)
        if ious.size:
            r, c = linear_sum_assignment(-ious)
            for i, j in zip(r, c):
                if ious[i, j] >= 0.5 and pred[i][1] == gt_fdi[j]:
                    correct[i] = True
        assigned_fdi = set()
        for k, (i, j) in enumerate(assigned):
            fdi = C.FDI_LIST[j]; assigned_fdi.add(fdi)
            margin = float(min(np.delete(cost[i, :32], j).min(), C.DUMMY_COST) - cost[i, j])
            recs.append(dict(file=fn, fdi=fdi, margin=margin,
                             confidence=float(sk[i, j]), correct=correct[k]))
        for fdi in C.UPPER + C.LOWER:
            if fdi not in assigned_fdi:
                j = C.FDI_LIST.index(fdi)
                cand = float(cost[:, j].min()) if len(bk) else float("inf")
                absent.append(dict(file=fn, fdi=fdi, flagged=cand < C.DUMMY_COST,
                                   gt_present=fdi in gt_fdi))
    return recs, absent

# ---- OOF calibration on prior split ----
prior_files = split["prior"]; folds = [prior_files[i::5] for i in range(5)]
oof = []
for k in range(5):
    train = [f for i, fo in enumerate(folds) if i != k for f in fo]
    tmp = write_prior(train, os.path.join(HERE, "_prior_fold.json"))
    b = C.ChartBuilder(tmp)
    recs, _ = assigned_records(b, folds[k]); oof += recs
margins = np.array([r["margin"] for r in oof])
thr = float(np.percentile(margins, 10))  # pre-defined: flag ~10% of assigned
print(f"OOF assigned {len(oof)}, margin 10th pct = {thr:.3f}, "
      f"OOF error rate overall {1-np.mean([r['correct'] for r in oof]):.3f}")

# ---- final prior + eval validation ----
write_prior(prior_files, os.path.join(ROOT, "prior_gauss.json"))
builder = C.ChartBuilder(os.path.join(ROOT, "prior_gauss.json"), margin_thr=thr)
recs, absent = assigned_records(builder, split["eval"])
flagged = [r for r in recs if r["margin"] < thr]
unflagged = [r for r in recs if r["margin"] >= thr]
errors = [r for r in recs if not r["correct"]]
# comparison: flag by lowest confidence at same count
by_conf = sorted(recs, key=lambda r: r["confidence"])[:len(flagged)]
abs_flag = [a for a in absent if a["flagged"]]; abs_unflag = [a for a in absent if not a["flagged"]]
res = dict(
    margin_threshold=thr,
    eval_assigned=len(recs), eval_errors=len(errors),
    flag_rate=len(flagged)/len(recs),
    error_rate_flagged=1-np.mean([r["correct"] for r in flagged]),
    error_rate_unflagged=1-np.mean([r["correct"] for r in unflagged]),
    error_capture=sum(not r["correct"] for r in flagged)/len(errors),
    error_capture_by_confidence=sum(not r["correct"] for r in by_conf)/len(errors),
    absent_slots=len(absent), absent_flagged=len(abs_flag),
    absent_flagged_gt_present_rate=np.mean([a["gt_present"] for a in abs_flag]) if abs_flag else None,
    absent_unflagged_gt_present_rate=np.mean([a["gt_present"] for a in abs_unflag]) if abs_unflag else None,
)
# decided-slot accuracy: present(unflagged)+absent(unflagged) slots correct?
decided_correct = decided_total = 0
for fn in split["eval"]:
    ch = builder.build(*dets(fn), image_name=fn)
    gt_fdi = {g["fdi"] for g in split["gt"][fn]}
    for t in ch["teeth"]:
        if t["state"] == "uncertain": continue
        decided_total += 1
        decided_correct += (t["state"] == "present") == (t["fdi"] in gt_fdi)
res["decided_slot_accuracy"] = decided_correct/decided_total
res["decided_slot_coverage"] = decided_total/(32*len(split["eval"]))
res = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in res.items()}
json.dump(res, open(os.path.join(HERE, "chart_eval.json"), "w"), indent=1)
for k, v in res.items(): print(k, round(v, 4) if isinstance(v, float) else v)

# ---- combined uncertainty: logistic P(error) on OOF, threshold OOF ----
X = np.array([C.uncertainty_features(r["margin"], r["confidence"]) for r in oof])
y = np.array([0.0 if r["correct"] else 1.0 for r in oof])
mu, sd = X.mean(0), X.std(0); Xs = (X - mu) / sd
w = np.zeros(3)
for _ in range(2000):
    zz = w[0] + Xs @ w[1:]; p = 1/(1+np.exp(-zz))
    grad = np.array([np.mean(p-y), *(Xs.T @ (p-y)/len(y) + 1e-3*w[1:])])
    w -= 0.5 * grad
p_oof = 1/(1+np.exp(-(w[0] + Xs @ w[1:])))
thr_p = float(np.percentile(p_oof, 90))
print("logistic coef", w, "thr_p", round(thr_p,3),
      "OOF capture@10%", round(y[p_oof>=thr_p].sum()/y.sum(),3))
prior = json.load(open(os.path.join(ROOT, "prior_gauss.json")))
prior["uncertainty"] = dict(coef=w.tolist(), feat_mean=mu.tolist(),
                            feat_std=sd.tolist(), threshold=thr_p,
                            note="logistic P(error) on [-log(conf), sigmoid(-margin)], "
                                 "trained+thresholded on prior-split OOF only")
json.dump(prior, open(os.path.join(ROOT, "prior_gauss.json"), "w"), indent=1)

builder2 = C.ChartBuilder(os.path.join(ROOT, "prior_gauss.json"))
for r in recs: r["p_error"] = builder2.p_error(r["margin"], r["confidence"])
flag2 = [r for r in recs if r["p_error"] > thr_p]
unflag2 = [r for r in recs if r["p_error"] <= thr_p]
res2 = dict(
    combined_flag_rate=len(flag2)/len(recs),
    combined_error_rate_flagged=1-np.mean([r["correct"] for r in flag2]),
    combined_error_rate_unflagged=1-np.mean([r["correct"] for r in unflag2]),
    combined_error_capture=sum(not r["correct"] for r in flag2)/len(errors),
    threshold_p_error=thr_p)
decided_correct = decided_total = 0
for fn in split["eval"]:
    ch = builder2.build(*dets(fn), image_name=fn)
    gt_fdi = {g["fdi"] for g in split["gt"][fn]}
    for t in ch["teeth"]:
        if t["state"] == "uncertain": continue
        decided_total += 1
        decided_correct += (t["state"] == "present") == (t["fdi"] in gt_fdi)
res2["combined_decided_slot_accuracy"] = decided_correct/decided_total
res2["combined_decided_slot_coverage"] = decided_total/(32*len(split["eval"]))
res.update({k: float(v) for k, v in res2.items()})
json.dump(res, open(os.path.join(HERE, "chart_eval.json"), "w"), indent=1)
for k, v in res2.items(): print(k, round(float(v), 4))
