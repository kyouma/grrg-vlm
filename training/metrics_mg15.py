"""Metrics for MedGemma-1.5 SFT predictions on PadChest-GR (GPU for text metrics, CPU with --no_text).

Union-IoU over reports with GT boxes, CXRFEScore, CheXbert F1, PG IoU,
and box P/R/F1 @IoU>=0.5 with maximum-cardinality matching followed by maximum IoU
and the share of box-free GT reports that got predicted boxes.

  python metrics_mg15.py --data PREPARED_GR --master MASTER_CSV --pred_dir PRED_DIR --split validation
  --dedup: repeated identical boxes of a sentence count once (greedy loops "same box again and again"; text unchanged)
"""
import argparse
import json
import os
import sys
from pathlib import Path

from common import box1000_to_orig, objs_to_report, parse_objs

p = argparse.ArgumentParser()
p.add_argument("--pred_dir", nargs="+", required=True)
p.add_argument("--split", default="validation")
p.add_argument("--data", required=True, help="prepared GR dataset directory")
p.add_argument("--master", required=True, help="original GR master_table.csv")
p.add_argument("--cache-dir", default=str(Path(__file__).resolve().parent/"cache"))
p.add_argument("--device", default="cuda")
p.add_argument("--no_text", action="store_true", help="skip CXRFEScore/CheXbert (fast box-only pass)")
p.add_argument("--dedup", action="store_true", help="drop repeated identical boxes of a sentence (greedy repetition loops)")
args = p.parse_args()
from asset_paths import configure
cache_root = configure(args.cache_dir)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent/"vendor"))
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from vlm_research_kit.utils.bbox_utils import calculate_bbox_union_iou
rng = np.random.default_rng(42)

rows = {r["image_id"]: r for r in map(json.loads, open(f"{args.data}/annotations.jsonl")) if r["split"] == args.split}
mt = pd.read_csv(args.master)
label_group = dict(zip(mt.label, mt.label_group))


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def matched_tp(gt, pr, thr=0.5):
    if not gt or not pr:
        return 0
    m = np.array([[box_iou(g, q) for q in pr] for g in gt])
    valid = m >= thr
    # An additional valid pair outweighs every possible IoU tie-break contribution.
    weights = np.where(valid, 1.0 + m / (min(m.shape) + 1), 0.0)
    r, c = linear_sum_assignment(-weights)
    return int(valid[r, c].sum())


def boot(x, n=1000):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (n, len(x)))
    return float(x.mean()), float(x[idx].mean(1).std())


def report_of(d):
    r = rows[d["image_id"]]
    rep = objs_to_report(parse_objs(d["prediction"]))
    if args.dedup:
        rep = [(s, [list(b) for b in dict.fromkeys(map(tuple, bs))]) for s, bs in rep]
    return [(s, [box1000_to_orig(b, r) for b in bs]) for s, bs in rep]


# ---------- per-study GRG records: gt_text, gt_boxes (orig xyxy), pred_text, pred_boxes ----------
def load_grg_predictions(path):
    recs, n_parsed = {}, 0
    for d in map(json.loads, open(path)):
        if d['image_id'] in recs:
            raise ValueError('duplicate GRG prediction')
        rep = report_of(d)
        n_parsed += bool(rep)
        recs[d["image_id"]] = dict(pred_text=". ".join(s for s, _ in rep), pred_boxes=[b for _, bs in rep for b in bs])
    return recs, n_parsed / max(len(recs), 1)


def gt_of(image_id):
    r = rows[image_id]
    return ". ".join(f["text"] for f in r["findings"]), [b for f in r["findings"] for b in f["boxes_orig"]]


_text = None


def text_metrics(hyps, refs):
    global _text
    if _text is None:
        if not (cache_root/"chexbert/chexbert.pth").is_file():
            raise RuntimeError("Run download_assets.py --group evaluation explicitly before neural validation")
        from vlm_research_kit.metrics.biomedical.chexbert import F1CheXbertBatch
        from vlm_research_kit.metrics.biomedical.cxrfescore import CXRFEScore
        _text = (F1CheXbertBatch(device=args.device), CXRFEScore(device=args.device))
    ch, fe = _text
    cx = np.array(fe(hyps=hyps, refs=refs)["per_pair_similarity"])
    c = ch(hyps=hyps, refs=refs)
    yt, yp = np.array(c["ref_labels"]), np.array(c["hyp_labels"])
    from vlm_research_kit.metrics.biomedical.chexbert import CHEXBERT_SHORT_CLASS_NAMES
    assert yt.shape[1] == len(CHEXBERT_SHORT_CLASS_NAMES)
    for m in _text:
        m.save_cache()
    return cx, yt, yp


def grg_metrics(recs, keys):
    out = {}
    gts = {k: gt_of(k) for k in keys}
    with_boxes = [k for k in keys if gts[k][1]]
    no_boxes = [k for k in keys if not gts[k][1]]
    out["union_iou"] = boot([calculate_bbox_union_iou(gts[k][1], recs[k]["pred_boxes"]) for k in with_boxes])
    counts = np.array([(matched_tp(gts[k][1], recs[k]["pred_boxes"]), len(recs[k]["pred_boxes"]), len(gts[k][1]))
                       for k in keys])
    tp, npred, ngt = counts.sum(0)
    P, R = tp / max(npred, 1), tp / max(ngt, 1)
    out.update(box_P=P, box_R=R, box_F1=2 * P * R / max(P + R, 1e-9))
    out["fp_on_boxfree"] = float(np.mean([len(recs[k]["pred_boxes"]) > 0 for k in no_boxes]))
    out["mean_pred_boxes"] = npred / len(keys)
    if not args.no_text:
        cx, yt, yp = text_metrics([recs[k]["pred_text"] for k in keys], [gts[k][0] for k in keys])
        out["cxrfescore"] = boot(cx)
        out["chexbert_f1_micro"] = f1_score(yt, yp, average="micro", zero_division=0)
        out["chexbert_f1_macro"] = f1_score(yt, yp, average="macro", zero_division=0)
    return out


def pg_metrics(path):
    ious, groups, seen = [], [], set()
    for d in map(json.loads, open(path)):
        key = (d['image_id'], d['finding_idx'])
        if key in seen: raise ValueError('duplicate PG prediction')
        seen.add(key)
        r = rows[d["image_id"]]
        f = r["findings"][d["finding_idx"]]
        gt = f["boxes_orig"]
        pred = [b for _, bs in report_of(d) for b in bs]
        grp = label_group.get(f["labels"][0], "unknown") if f["labels"] else "unknown"
        ious.append(calculate_bbox_union_iou(gt, pred))
        groups.append(grp)
    expected = {(iid, i) for iid, r in rows.items() for i, f in enumerate(r['findings']) if f['boxes']}
    if seen != expected: raise ValueError('PG predictions must cover the selected GR split')
    ious, groups = np.array(ious), np.array(groups)
    return {"pg_micro_iou": float(ious.mean()),
            "pg_macro_iou": float(np.mean([ious[groups == g].mean() for g in np.unique(groups)])), "n": len(ious)}


def fmt(v):
    return f"{v[0]:.3f}±{v[1]:.3f}" if isinstance(v, tuple) else (f"{v:.3f}" if isinstance(v, float) else str(v))


results = {}
for d in args.pred_dir:
    metrics_path = Path(d, f"metrics_{args.split}.json")
    if metrics_path.exists():
        raise FileExistsError(f"refuse to overwrite {metrics_path}")
    recs, parse_rate = load_grg_predictions(f"{d}/grg_{args.split}.jsonl")
    keys = sorted(recs)
    if set(keys) != set(rows):
        raise ValueError("GRG predictions must cover the entire selected data split")
    m = grg_metrics(recs, keys)
    m["json_parse_rate"] = parse_rate
    m["split"] = args.split
    m["n_images"] = len(keys)
    m.update(pg_metrics(f"{d}/pg_{args.split}.jsonl"))
    results[d] = m
    metrics_path.write_text(json.dumps(m, indent=1, default=str), encoding="utf-8")

cols = ["union_iou", "box_P", "box_R", "box_F1", "fp_on_boxfree", "mean_pred_boxes", "cxrfescore",
        "chexbert_f1_micro", "chexbert_f1_macro", "pg_micro_iou", "pg_macro_iou", "json_parse_rate"]
for name, m in results.items():
    print(f"== {name} ({args.split})")
    print("   " + " | ".join(f"{c}={fmt(m[c])}" for c in cols if c in m))
