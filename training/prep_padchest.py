"""PadChest-GR -> 1024px centered-square 8-bit PNGs + annotations.jsonl (boxes in padded-square coords).

CPU preprocessing (Linux):
  python prep_padchest.py --src DATASET_DIR --out work/data/padchest_gr_1024
"""
import argparse
import json
import os
import time
from pathlib import Path
from multiprocessing import Pool
p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--out", required=True)
p.add_argument("--size", type=int, default=1024)
p.add_argument("--workers", type=int, default=8)
args = p.parse_args()
if Path(args.out).exists():
    p.error("output directory exists; choose a fresh destination")
import cv2
import numpy as np
import pandas as pd
cv2.setNumThreads(1)
os.makedirs(f"{args.out}/images", exist_ok=True)


def clean(s):
    s = " ".join((s or "").split())
    return s[:-1] if s.endswith(".") else s


def to_pad(b, H, W, top, left, side):
    x1, y1, x2, y2 = b
    return [(x1 * W + left) / side, (y1 * H + top) / side, (x2 * W + left) / side, (y2 * H + top) / side]


def process(item):
    study, split, patient = item
    img = cv2.imread(f"{args.src}/PadChest_GR/{study['ImageID']}", cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)  # same as CURE's loader
    H, W = img.shape
    side = max(H, W)
    top, left = (side - H) // 2, (side - W) // 2
    sq = np.zeros((side, side), np.uint8)
    sq[top:top + H, left:left + W] = img
    sq = cv2.resize(sq, (args.size, args.size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{args.out}/images/{study['ImageID']}", sq, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    findings = []
    for f in study["findings"]:
        boxes = f.get("boxes") or []
        extra = f.get("extra_boxes") or []
        findings.append({
            "text": clean(f["sentence_en"]),
            "abnormal": bool(f.get("abnormal")),
            "labels": f.get("labels") or [],
            "boxes_orig": boxes,  # reader 1, original-image normalized xyxy (= GT used for eval, as in CURE)
            "boxes": [to_pad(b, H, W, top, left, side) for b in boxes],
            "extra_boxes": [to_pad(b, H, W, top, left, side) for b in extra],  # reader 2
        })
    return {"study_id": study["StudyID"], "image_id": study["ImageID"], "patient_id": patient, "split": split,
            "H": H, "W": W, "top": top, "left": left, "side": side, "findings": findings}


if __name__ == "__main__":
    reports = json.load(open(f"{args.src}/grounded_reports_20240819.json"))
    mt = pd.read_csv(f"{args.src}/master_table.csv")
    split = dict(zip(mt.StudyID, mt.split))
    patient = dict(zip(mt.StudyID, mt.PatientID))
    items = [(r, split[r["StudyID"]], patient[r["StudyID"]]) for r in reports]
    rows, start = [], time.monotonic()
    with Pool(args.workers) as pool:
        for k, row in enumerate(pool.imap(process, items, chunksize=16), 1):
            rows.append(row)
            if k % 100 == 0 or k == len(items):
                elapsed = time.monotonic() - start
                print(f"prepared {k}/{len(items)} elapsed={elapsed:.1f}s ETA={elapsed/k*(len(items)-k):.1f}s", flush=True)
    with open(f"{args.out}/annotations.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print("studies per split:", Counter(r["split"] for r in rows))
    print("sentences with boxes:", Counter(r["split"] for r in rows for x in r["findings"] if x["boxes"]))
