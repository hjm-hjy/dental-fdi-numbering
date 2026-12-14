#!/usr/bin/env python3
"""v2: Gaussian-covariance prior + arch order constraint. See protocol_v2.md.
Hyper-parameters selected by 5-fold CV inside the 150-image prior split only;
eval split (300) touched once with frozen configs."""
import os, json, collections, itertools, time
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))

def universal_to_fdi(u):
    if u <= 8:  return 19 - u
    if u <= 16: return 20 + (u - 8)
    if u <= 24: return 39 - (u - 16)
    return 40 + (u - 24)
FDI_LIST = [universal_to_fdi(u) for u in range(1, 33)]
FDI_SET = sorted(FDI_LIST)
UPPER = list(range(18, 10, -1)) + list(range(21, 29))
LOWER = list(range(48, 40, -1)) + list(range(31, 39))
POS = {f: i for i, f in enumerate(UPPER)}; POS.update({f: i for i, f in enumerate(LOWER)})
JAW = {f: 0 for f in UPPER}; JAW.update({f: 1 for f in LOWER})

split = json.load(open(os.path.join(HERE, "split.json")))
z = np.load(os.path.join(HERE, "detections.npz"))
def dets(fn): return z[fn+"_boxes"], z[fn+"_scores"]

# ---------- priors ----------
def gt_centres(files):
    c = collections.defaultdict(list)
    for fn in files:
        for g in split["gt"][fn]:
            b = g["box"]; c[g["fdi"]].append([(b[0]+b[2])/2, (b[1]+b[3])/2])
    return c

def median_prior(files):
    return {f: np.median(np.array(p), axis=0) for f, p in gt_centres(files).items()}

def gauss_prior(files, shrink, diag_only):
    out = {}
    for fdi, pts in gt_centres(files).items():
        pts = np.array(pts); mean = pts.mean(0)
        cov = np.cov(pts.T) if len(pts) > 2 else np.diag([0.02**2, 0.05**2])
        if diag_only: cov = np.diag(np.diag(cov))
        cov_s = (1-shrink)*cov + shrink*np.diag(np.diag(cov)) + 1e-5*np.eye(2)
        out[fdi] = (mean, np.linalg.inv(cov_s), float(np.log(np.linalg.det(cov_s))))
    return out

# ---------- assignment ----------
def base_cost(boxes, scores, cost_fn):
    """keep conf>=0.25 dets; return kept boxes/scores, cost matrix (n, 32+n)"""
    cls, conf = scores.argmax(1), scores.max(1)
    keep = [i for i in range(len(boxes)) if conf[i] >= 0.25]
    if not keep: return None
    bk, sk = boxes[keep], scores[keep]
    centres = np.stack([(bk[:,0]+bk[:,2])/2, (bk[:,1]+bk[:,3])/2], 1)
    n = len(keep)
    cost = np.zeros((n, 32 + n))
    for j, fdi in enumerate(FDI_LIST):
        cost[:, j] = -np.log(sk[:, j] + 1e-9) + cost_fn(centres, fdi)
    cost[:, 32:] = -np.log(0.25) + 3.5
    return bk, sk, centres, cost

def solve(bk, sk, cost):
    rows, cols = linear_sum_assignment(cost)
    return [(bk[r], FDI_LIST[c], float(sk[r, c]), r, c) for r, c in zip(rows, cols) if c < 32]

def strip(assigned): return [(b, f, cf) for b, f, cf, _, _ in assigned]

def method_median(boxes, scores, prior):
    def cf(centres, fdi):
        px, py = prior[fdi]
        return ((centres[:,0]-px)/0.045)**2 + ((centres[:,1]-py)/0.09)**2
    r = base_cost(boxes, scores, cf)
    return [] if r is None else strip(solve(r[0], r[1], r[3]))

def gauss_cost_fn(gp, lam, use_logdet):
    def cf(centres, fdi):
        mean, inv, logdet = gp[fdi]
        d = centres - mean
        maha = np.einsum('ni,ij,nj->n', d, inv, d)
        v = 0.5 * maha
        if use_logdet: v = v + 0.5 * logdet
        return lam * v
    return cf

def method_gauss(boxes, scores, gp, lam, use_logdet):
    r = base_cost(boxes, scores, gauss_cost_fn(gp, lam, use_logdet))
    return [] if r is None else strip(solve(r[0], r[1], r[3]))

def count_violations(assigned, centres, margin):
    v = []
    for a in range(len(assigned)):
        for b in range(len(assigned)):
            fa, fb = assigned[a][1], assigned[b][1]
            if JAW[fa] == JAW[fb] and POS[fa] < POS[fb]:
                if centres[assigned[a][3], 0] > centres[assigned[b][3], 0] + margin:
                    v.append((a, b))
    return v

def method_order(boxes, scores, cost_fn, margin, step, max_iter=25):
    r = base_cost(boxes, scores, cost_fn)
    if r is None: return [], 0, 0, 0
    bk, sk, centres, cost = r
    penalty = np.zeros_like(cost)
    assigned = solve(bk, sk, cost + penalty)
    v0 = len(count_violations(assigned, centres, margin))
    it = 0
    while it < max_iter:
        viol = count_violations(assigned, centres, margin)
        if not viol: break
        for a, b in viol:
            penalty[assigned[a][3], assigned[a][4]] += step
            penalty[assigned[b][3], assigned[b][4]] += step
        assigned = solve(bk, sk, cost + penalty)
        it += 1
    v1 = len(count_violations(assigned, centres, margin))
    return strip(assigned), v0, v1, it

# ---------- metrics (same as evaluate.py) ----------
def iou_matrix(pb, gb):
    if len(pb) == 0 or len(gb) == 0: return np.zeros((len(pb), len(gb)))
    p = np.array(pb); g = np.array(gb)
    xx1 = np.maximum(p[:,None,0], g[None,:,0]); yy1 = np.maximum(p[:,None,1], g[None,:,1])
    xx2 = np.minimum(p[:,None,2], g[None,:,2]); yy2 = np.minimum(p[:,None,3], g[None,:,3])
    inter = np.maximum(0, xx2-xx1) * np.maximum(0, yy2-yy1)
    ap = (p[:,2]-p[:,0])*(p[:,3]-p[:,1]); ag = (g[:,2]-g[:,0])*(g[:,3]-g[:,1])
    return inter / (ap[:,None] + ag[None,:] - inter + 1e-9)

def per_image_counts(pred, gt_list, iou_thr=0.5):
    gt_fdi = [g["fdi"] for g in gt_list]; pred_fdi = [f for _, f, _ in pred]
    ious = iou_matrix([b for b, _, _ in pred], [g["box"] for g in gt_list])
    matched = correct = 0
    if ious.size:
        r, c = linear_sum_assignment(-ious)
        for i, j in zip(r, c):
            if ious[i, j] >= iou_thr:
                matched += 1
                if pred_fdi[i] == gt_fdi[j]: correct += 1
    slot = sum(1 for f in FDI_SET if (f in pred_fdi) == (f in gt_fdi))
    return dict(n_pred=len(pred), n_unique=len(set(pred_fdi)), n_gt=len(gt_list),
                matched=matched, correct=correct, slot_agree=slot,
                has_dup=int(len(pred) > len(set(pred_fdi))))

def aggregate(rows):
    n_pred = sum(r["n_pred"] for r in rows); n_gt = sum(r["n_gt"] for r in rows)
    matched = sum(r["matched"] for r in rows); correct = sum(r["correct"] for r in rows)
    prec = correct/n_pred if n_pred else 0; rec = correct/n_gt if n_gt else 0
    return dict(n_images=len(rows), n_pred=n_pred, n_gt=n_gt,
        dup_rate=(n_pred-sum(r["n_unique"] for r in rows))/n_pred if n_pred else 0,
        numbering_acc=correct/matched if matched else 0,
        correct_recall=rec, correct_precision=prec,
        correct_f1=2*prec*rec/(prec+rec) if prec+rec else 0,
        slot_agree=sum(r["slot_agree"] for r in rows)/(32*len(rows)) if rows else 0)

def eval_method(files, fn):
    return [per_image_counts(fn(*dets(f)), split["gt"][f]) for f in files]

# ---------- CV inside prior split ----------
prior_files = split["prior"]
folds = [prior_files[i::5] for i in range(5)]  # prior order already randomised
t0 = time.time()
cv = []
for shrink, lam, logdet, diag in itertools.product(
        [0, 0.25, 0.5, 0.75], [0.125, 0.25, 0.5, 1, 2], [False, True], [False, True]):
    rows = []
    for k in range(5):
        train = [f for i, fo in enumerate(folds) if i != k for f in fo]
        gp = gauss_prior(train, shrink, diag)
        rows += eval_method(folds[k], lambda b, s, gp=gp: method_gauss(b, s, gp, lam, logdet))
    m = aggregate(rows)
    cv.append(dict(shrink=shrink, lam=lam, logdet=logdet, diag=diag,
                   f1=m["correct_f1"], numacc=m["numbering_acc"], rec=m["correct_recall"]))
cv.sort(key=lambda d: (d["f1"], d["numacc"]), reverse=True)
print(f"CV gauss done {time.time()-t0:.0f}s; top5:")
for d in cv[:5]: print(" ", d)
best = cv[0]

# CV reference: d_arch / c_top1 on same folds
ref = {}
for name, maker in [
    ("d_arch", lambda train: (lambda b, s: method_median(b, s, median_prior(train)))),
]:
    rows = []
    for k in range(5):
        train = [f for i, fo in enumerate(folds) if i != k for f in fo]
        rows += eval_method(folds[k], maker(train))
    ref[name] = aggregate(rows)
def c_top1(b, s):
    cls, conf = s.argmax(1), s.max(1)
    cand = [(b[i], FDI_LIST[cls[i]], float(conf[i])) for i in range(len(b)) if conf[i] >= 0.25]
    return list({f: t for t in sorted(cand, key=lambda t: t[2]) for f in [t[1]]}.values())
ref["c_top1"] = aggregate(eval_method(prior_files, c_top1))
print("CV refs:", {k: round(v["correct_f1"]*100, 2) for k, v in ref.items()})

# CV order params on best gauss
cv_order = []
for margin, step in itertools.product([0, 0.003, 0.01], [0.5, 1, 2, 4]):
    rows = []; v0s = v1s = 0
    for k in range(5):
        train = [f for i, fo in enumerate(folds) if i != k for f in fo]
        gp = gauss_prior(train, best["shrink"], best["diag"])
        cf = gauss_cost_fn(gp, best["lam"], best["logdet"])
        for f in folds[k]:
            pred, v0, v1, _ = method_order(*dets(f), cf, margin, step)
            rows.append(per_image_counts(pred, split["gt"][f])); v0s += v0; v1s += v1
    m = aggregate(rows)
    cv_order.append(dict(margin=margin, step=step, f1=m["correct_f1"],
                         numacc=m["numbering_acc"], viol_before=v0s, viol_after=v1s))
cv_order.sort(key=lambda d: (d["f1"], d["numacc"]), reverse=True)
print("CV order top3:")
for d in cv_order[:3]: print(" ", d)
best_order = cv_order[0]

# ---------- frozen final eval ----------
gp_full = gauss_prior(prior_files, best["shrink"], best["diag"])
gp_diag = gauss_prior(prior_files, best["shrink"], True)
med_full = median_prior(prior_files)
def median_cf(centres, fdi):
    px, py = med_full[fdi]
    return ((centres[:,0]-px)/0.045)**2 + ((centres[:,1]-py)/0.09)**2

viol_stats = {}
def wrap_order(cf, tag):
    def fn(b, s):
        pred, v0, v1, it = method_order(b, s, cf, best_order["margin"], best_order["step"])
        st = viol_stats.setdefault(tag, [0, 0, 0]); st[0] += v0; st[1] += v1; st[2] += it
        return pred
    return fn

FINAL = {
    "c_top1": c_top1,
    "d_arch": lambda b, s: method_median(b, s, med_full),
    "g_gauss": lambda b, s: method_gauss(b, s, gp_full, best["lam"], best["logdet"]),
    "g_diag": lambda b, s: method_gauss(b, s, gp_diag, best["lam"], best["logdet"]),
    "h_gauss_order": wrap_order(gauss_cost_fn(gp_full, best["lam"], best["logdet"]), "h"),
    "i_arch_order": wrap_order(median_cf, "i"),
}
per_image, results = {}, {"cv_gauss_top10": cv[:10], "cv_refs": ref,
                          "cv_order": cv_order, "best_gauss": best,
                          "best_order": best_order, "final": {}}
for name, fn in FINAL.items():
    rows = eval_method(split["eval"], fn)
    per_image[name] = rows
    results["final"][name] = aggregate(rows)
    for lo, hi, label in [(0,0,"miss0"), (1,3,"miss1_3"), (4,32,"miss4p")]:
        srows = [r for r, f in zip(rows, split["eval"]) if lo <= 32-len(split["gt"][f]) <= hi]
        results["final"][name+"_"+label] = aggregate(srows)
results["viol_stats"] = {k: dict(before=v[0], after=v[1], total_iters=v[2],
                                 per_image_before=v[0]/300, per_image_after=v[1]/300)
                         for k, v in viol_stats.items()}

rng = np.random.default_rng(20261214); N = len(split["eval"]); boot = {}
for new, old in [("h_gauss_order","d_arch"), ("h_gauss_order","c_top1"),
                 ("g_gauss","d_arch"), ("h_gauss_order","g_gauss"),
                 ("i_arch_order","d_arch"), ("g_gauss","c_top1")]:
    diffs = collections.defaultdict(list)
    for _ in range(2000):
        idx = rng.integers(0, N, N)
        for metric in ["numbering_acc", "correct_recall", "correct_f1", "slot_agree"]:
            diffs[metric].append(
                aggregate([per_image[new][i] for i in idx])[metric] -
                aggregate([per_image[old][i] for i in idx])[metric])
    boot[f"{new}_minus_{old}"] = {m: dict(mean=float(np.mean(v)),
        ci95=[float(np.percentile(v,2.5)), float(np.percentile(v,97.5))])
        for m, v in diffs.items()}
results["bootstrap"] = boot
json.dump(results, open(os.path.join(HERE, "results_v2.json"), "w"), indent=1)

print("\n=== FINAL eval 300 (frozen configs) ===")
for name in FINAL:
    m = results["final"][name]
    print(f"{name:16s} pred {m['n_pred']} dup% {m['dup_rate']*100:.2f} "
          f"numAcc% {m['numbering_acc']*100:.2f} rec% {m['correct_recall']*100:.2f} "
          f"prec% {m['correct_precision']*100:.2f} F1% {m['correct_f1']*100:.2f} "
          f"slot% {m['slot_agree']*100:.2f}")
for label in ["miss0", "miss1_3", "miss4p"]:
    print(f"--- {label} F1% ---", {n: round(results['final'][n+'_'+label]['correct_f1']*100,2)
                                   for n in FINAL})
print("violations:", results["viol_stats"])
print("\n=== bootstrap (pp) ===")
for k, v in boot.items():
    for m, s in v.items():
        print(k, m, f"{s['mean']*100:+.2f} [{s['ci95'][0]*100:+.2f}, {s['ci95'][1]*100:+.2f}]")
print("total sec", round(time.time()-t0))
