# Structure-aware decoding for FDI tooth numbering on panoramic radiographs

Personal project (Dec 2026). Reproduction of an open-source tooth
segmentation model, failure analysis of FDI numbering, and a
structure-aware post-processing fix.

![before and after structure-aware decoding](examples/before_after.svg)

*Same many-missing-teeth case, before and after. Top: raw model output
assigns FDI 12, 14, 37 and 47 twice each (red). Bottom: structure-aware
decoding gives one tooth per FDI slot; orange boxes are flagged by
uncertainty triage for human review.*

## Problem

Open-source YOLO tooth segmentation (Waheed007/dental-teeth-yolo26s-seg,
ONNX) segments teeth well, but in missing-tooth regions it assigns the
same FDI number to two teeth. Raising the confidence threshold does not
fix the duplicates (it drops true teeth instead), and keeping only the
highest-confidence box per FDI number converts duplicates into
misnumbering (e.g. 47/48 stacked on one molar, the true 47 deleted).
The root cause: per-box independent decisions ignore dental-arch anatomy.

## Method

Dental-arch position prior + Hungarian global assignment:

- Prior: median centre of each FDI slot, estimated on a separate
  prior split (never on evaluation images).
- Cost(det, FDI) = -log(class score) + lambda * position deviation,
  with anisotropic sigma (sigma_x=0.045, sigma_y=0.09), lambda=1.
- One-to-one assignment; weak matches fall to dummy slots and are rejected.

## Evaluation (DENTEX)

Dataset: DENTEX quadrant-enumeration subset (634 panoramic X-rays with
FDI ground truth, CC BY-NC-SA 4.0). Images with duplicate ground-truth
FDI / >32 annotations excluded. Deterministic split (seed 20261214):
150 prior / 300 evaluation, strictly disjoint. All methods share the
same cached raw detections; only post-processing differs. Protocol was
fixed before running: `dentex_eval/protocol.md`.

Main results (IoU≥0.5, 300 held-out images, 8,586 ground-truth teeth;
full report: `dentex_eval/REPORT.md`):

| Method | n_pred | Dup % | Dup-img % | Numbering acc % | Correct recall % | Correct precision % | Correct F1 % | Slot agreement % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a_raw (argmax, conf≥0.25) | 9656 | 10.29 | 91.3 | 89.21 | 80.81 | 71.85 | 76.07 | 93.23 |
| b_conf60 (conf≥0.60) | 7524 | 1.17 | 25.3 | 93.78 | 75.55 | 86.22 | 80.53 | 83.77 |
| c_top1 (per-FDI top-1) | 8662 | 0.00 | 0.0 | 93.06 | 82.65 | 81.92 | 82.28 | 93.23 |
| **d_arch (arch prior + Hungarian)** | 8681 | 0.00 | 0.0 | 93.13 | 82.89 | 81.98 | 82.43 | 93.41 |
| e_arch_predprior (prior from predictions) | 8690 | 0.00 | 0.0 | 93.12 | 82.93 | 81.93 | 82.43 | 93.46 |
| f_hung_nopos (Hungarian, no position) | 8720 | 0.00 | 0.0 | 92.72 | 82.62 | 81.35 | 81.98 | 93.48 |
| g_gauss (Gaussian covariance prior) | 8705 | 0.00 | 0.0 | 93.15 | 83.10 | 81.96 | 82.53 | 93.49 |
| **h_gauss_order (Gaussian + arch order constraint)** | 8612 | 0.00 | 0.0 | 93.60 | 83.34 | 83.09 | **83.22** | 93.25 |
| i_arch_order (v1 prior + order constraint) | 8574 | 0.00 | 0.0 | 93.77 | 83.22 | 83.33 | 83.28 | 93.06 |

Honest reading: d_arch clearly beats the raw output (duplicate rate
10.29%→0, numbering accuracy 89.21%→93.13%, correct-numbering F1
76.07%→82.43%; paired-bootstrap 95% CIs exclude 0), but is only
comparable to naive per-FDI deduplication (c_top1): F1 +0.15pp
(95% CI [−0.22, +0.51], crosses 0), with slightly better 32-slot
presence/absence agreement (+0.18pp, [+0.02, +0.34]). The position
prior itself adds +0.41pp numbering accuracy over position-free
Hungarian assignment (f_hung_nopos, CI [+0.05, +0.80]).
The gain does not grow with missing-tooth count (d−c F1: +0.82pp at
0 missing, −0.06pp at 1–3, +0.10pp at ≥4).

v2 (hyper-parameters chosen by 5-fold CV inside the prior split only,
eval touched once): replacing the fixed-sigma prior with a per-FDI
Gaussian covariance prior adds little (g−d F1 +0.10pp, CI crosses 0;
full vs diagonal covariance identical). Adding an arch order
constraint (same-jaw FDI sequence must be monotonic in image x;
iterative penalty re-solving) is the real gain: h−d F1 +0.79pp
([+0.49, +1.10]) and h−c F1 +0.93pp ([+0.57, +1.28]) — the first
configuration with evidence of beating naive deduplication. Cost:
slightly lower slot agreement (borderline assignments get rejected).

## Quick start (structured chart)

```bash
pip install -r requirements.txt
python3 fetch_model.py          # downloads the AGPL-3.0 base model from Hugging Face
python3 run_chart.py your_panoramic.png
```

Example structured-chart output for the case above:

![sample chart](examples/sample_chart.svg)

## Reproduce the DENTEX evaluation

```bash
cd dentex_eval
python3 prepare.py    # range-download only needed images from the 10.9GB archive
python3 infer.py      # cache raw detections (CPU ONNX)
python3 evaluate.py   # v1 ablation table + paired bootstrap CIs
python3 upgrade.py    # v2 Gaussian prior + order constraint (CV-selected)
python3 visualize.py  # a_raw vs d_arch example panels
```

## Attribution & limits

- Base model: Waheed007/dental-teeth-yolo26s-seg (open-source, ONNX).
  This project did not train the segmentation model; the contribution
  is failure analysis + structure-aware decoding.
- Data: DENTEX (Hamamci et al., MICCAI 2023 challenge), CC BY-NC-SA 4.0,
  non-commercial research use. Evaluation images are not redistributed
  here; scripts fetch them from the official release. The single
  annotated example image above is derived from a DENTEX validation
  image (via the liodon-ai/dental-panoramic-xray-yolo dataset) and
  remains CC BY-NC-SA 4.0, not MIT.
- Single base model, single dataset, hand-set prior hyper-parameters
  (inherited from the original case study, not tuned on the eval set).
  Not a clinical device; numbering output requires human review.

## Structured dental chart

`python3 run_chart.py [image]` outputs a per-FDI-slot chart
(present/absent/uncertain + confidence + predicted error probability
+ review list) as JSON and PNG, plus an annotated image.
Uncertainty is a logistic P(error) model on confidence and assignment
margin, trained and thresholded on prior-split out-of-fold assignments
only. On the 300-image eval set, flagging 9.2% of assigned teeth for
review captures 25.8% of numbering errors (flagged error rate 47.3%
vs 13.8% unflagged); decided-slot agreement is 95.12% at 89.1%
coverage. See REPORT.md v3 section.

## License

Code in this repository: MIT (see LICENSE). The base segmentation model
(Waheed007/dental-teeth-yolo26s-seg) is AGPL-3.0 and is **not**
redistributed here; `fetch_model.py` downloads it from Hugging Face.
DENTEX data is CC BY-NC-SA 4.0 (non-commercial); evaluation images and
annotations are not redistributed here — scripts fetch the official
release. The one annotated example image
(`examples/before_after.svg`, also kept as
`examples/sample_annotated.svg`) is a DENTEX-derived image under
CC BY-NC-SA 4.0 with attribution above. `prior_gauss.json` contains aggregate statistics
(per-FDI centre mean/covariance) derived from the DENTEX prior split.
