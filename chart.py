#!/usr/bin/env python3
"""Structured dental chart output.

Input: raw detections (normalised xyxy boxes, (n,32) class scores in
Universal order) + Gaussian arch prior params (prior_gauss.json).
Pipeline: Hungarian assignment (class score + Gaussian position prior)
+ arch order constraint (iterative penalty), then per-FDI-slot chart:
present / absent / uncertain (needs human review).

Uncertainty for an assigned tooth = cost margin to the best alternative
FDI slot (and to rejection). Small margin => numbering is contestable.
Uncertainty for an absent slot = a kept detection whose cost for that
slot beats the rejection (dummy) cost but lost the assignment.
"""
import json, os
import numpy as np
from scipy.optimize import linear_sum_assignment

def universal_to_fdi(u):
    if u <= 8:  return 19 - u
    if u <= 16: return 20 + (u - 8)
    if u <= 24: return 39 - (u - 16)
    return 40 + (u - 24)
FDI_LIST = [universal_to_fdi(u) for u in range(1, 33)]
UPPER = list(range(18, 10, -1)) + list(range(21, 29))   # image left->right
LOWER = list(range(48, 40, -1)) + list(range(31, 39))
POS = {f: i for i, f in enumerate(UPPER)}; POS.update({f: i for i, f in enumerate(LOWER)})
JAW = {f: 0 for f in UPPER}; JAW.update({f: 1 for f in LOWER})
DUMMY_COST = -np.log(0.25) + 3.5

def uncertainty_features(margin, confidence):
    return np.array([-np.log(max(confidence, 1e-9)),
                     1.0/(1.0 + np.exp(np.clip(margin, -30, 30)))])

class ChartBuilder:
    def __init__(self, prior_path=None, margin_thr=0.5):
        here = os.path.dirname(os.path.abspath(__file__))
        prior_path = prior_path or os.path.join(here, "prior_gauss.json")
        p = json.load(open(prior_path))
        self.lam = p["lambda"]; self.margin_thr = margin_thr
        self.prior = {int(k): (np.array(v["mean"]), np.array(v["inv_cov"]))
                      for k, v in p["slots"].items()}
        self.unc = p.get("uncertainty")  # logistic P(error) model, OOF-trained

    def p_error(self, margin, confidence):
        if not self.unc: return None
        x = (uncertainty_features(margin, confidence)
             - np.array(self.unc["feat_mean"])) / np.array(self.unc["feat_std"])
        z = self.unc["coef"][0] + float(np.dot(self.unc["coef"][1:], x))
        return float(1.0/(1.0 + np.exp(-z)))

    def cost_matrix(self, boxes, scores):
        cls, conf = scores.argmax(1), scores.max(1)
        keep = [i for i in range(len(boxes)) if conf[i] >= 0.25]
        bk, sk = boxes[keep], scores[keep]
        centres = np.stack([(bk[:,0]+bk[:,2])/2, (bk[:,1]+bk[:,3])/2], 1) if len(bk) \
            else np.zeros((0, 2))
        n = len(keep)
        cost = np.zeros((n, 32 + n))
        for j, fdi in enumerate(FDI_LIST):
            mean, inv = self.prior[fdi]
            d = centres - mean
            maha = np.einsum('ni,ij,nj->n', d, inv, d) if n else np.zeros(0)
            cost[:, j] = -np.log(sk[:, j] + 1e-9) + self.lam * 0.5 * maha
        if n: cost[:, 32:] = DUMMY_COST
        return bk, sk, centres, cost

    def assign(self, boxes, scores, order_margin=0.0, order_step=4.0, max_iter=25):
        bk, sk, centres, cost = self.cost_matrix(boxes, scores)
        if len(bk) == 0:
            return bk, sk, centres, cost, []
        penalty = np.zeros_like(cost)
        def solve():
            r, c = linear_sum_assignment(cost + penalty)
            return [(int(i), int(j)) for i, j in zip(r, c) if j < 32]
        assigned = solve()
        for _ in range(max_iter):
            viol = []
            for a in range(len(assigned)):
                for b in range(len(assigned)):
                    fa, fb = FDI_LIST[assigned[a][1]], FDI_LIST[assigned[b][1]]
                    if JAW[fa] == JAW[fb] and POS[fa] < POS[fb] and \
                       centres[assigned[a][0], 0] > centres[assigned[b][0], 0] + order_margin:
                        viol.append((a, b))
            if not viol: break
            for a, b in viol:
                penalty[assigned[a]] += order_step
                penalty[assigned[b]] += order_step
            assigned = solve()
        return bk, sk, centres, cost, assigned

    def build(self, boxes, scores, image_name=""):
        bk, sk, centres, cost, assigned = self.assign(boxes, scores)
        by_fdi = {FDI_LIST[j]: (i, j) for i, j in assigned}
        teeth = []
        for fdi in UPPER + LOWER:
            j = FDI_LIST.index(fdi)
            if fdi in by_fdi:
                i, _ = by_fdi[fdi]
                others = np.delete(cost[i, :32], j)
                margin = float(min(others.min(), DUMMY_COST) - cost[i, j])
                pe = self.p_error(margin, float(sk[i, j]))
                uncertain = (pe > self.unc["threshold"]) if pe is not None \
                    else margin < self.margin_thr
                teeth.append(dict(
                    fdi=fdi, state="uncertain" if uncertain else "present",
                    proposed_state="present",
                    confidence=round(float(sk[i, j]), 3),
                    margin=round(margin, 3),
                    p_error=round(pe, 3) if pe is not None else None,
                    box=[round(float(v), 4) for v in bk[i]],
                    centre=[round(float(v), 4) for v in centres[i]],
                    needs_review=bool(uncertain),
                    review_reason="high predicted error probability (low confidence / small margin)"
                                  if uncertain else None))
            else:
                # strongest rejected/losing candidate for this slot
                if len(bk):
                    i = int(np.argmin(cost[:, j]))
                    cand_cost, cand_score = float(cost[i, j]), float(sk[i, j])
                else:
                    cand_cost, cand_score = float("inf"), 0.0
                uncertain = cand_cost < DUMMY_COST
                teeth.append(dict(
                    fdi=fdi, state="uncertain" if uncertain else "absent",
                    proposed_state="absent", confidence=None, margin=None, p_error=None,
                    box=None, centre=None,
                    candidate_score=round(cand_score, 3),
                    needs_review=bool(uncertain),
                    review_reason="candidate detection lost assignment; tooth may be present"
                                  if uncertain else None))
        summary = dict(
            present=sum(t["state"] == "present" for t in teeth),
            absent=sum(t["state"] == "absent" for t in teeth),
            uncertain=sum(t["state"] == "uncertain" for t in teeth),
            review_list=[t["fdi"] for t in teeth if t["needs_review"]])
        return dict(schema="dental-chart/v1", image=image_name,
                    method="gaussian arch prior + Hungarian + order constraint",
                    uncertainty_threshold=(self.unc["threshold"] if self.unc
                                           else self.margin_thr),
                    teeth=teeth, summary=summary)

def render_chart(chart, out_path, title=""):
    from PIL import Image, ImageDraw
    cell_w, cell_h, pad = 64, 76, 16
    W = pad*2 + cell_w*16; H = pad*2 + cell_h*2 + 34
    img = Image.new("RGB", (W, H), (18, 20, 24)); dr = ImageDraw.Draw(img)
    dr.text((pad, 8), title or f"Dental chart  {chart['image']}", fill=(235, 235, 235))
    colours = {"present": (46, 160, 90), "absent": (70, 74, 82), "uncertain": (215, 155, 40)}
    by_fdi = {t["fdi"]: t for t in chart["teeth"]}
    for row, seq in enumerate([UPPER, LOWER]):
        for col, fdi in enumerate(seq):
            t = by_fdi[fdi]
            x, y = pad + col*cell_w, 34 + pad + row*cell_h
            dr.rounded_rectangle([x+3, y+3, x+cell_w-3, y+cell_h-3], radius=8,
                                 fill=colours[t["state"]])
            dr.text((x+cell_w/2-9, y+10), str(fdi), fill=(255, 255, 255))
            if t["state"] == "present": label = f"{t['confidence']:.2f}"
            elif t["state"] == "absent": label = "absent"
            else: label = "? " + ("P" if t["proposed_state"] == "present" else "A")
            dr.text((x+cell_w/2-12, y+38), label, fill=(255, 255, 255))
    img.save(out_path)
    return out_path
