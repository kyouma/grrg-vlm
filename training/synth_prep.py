"""PadChest-GR-synth (Qwen-relabelled PadChest manual part, see relabel/) -> mg15 training data, boxes from a teacher.

images (CPU): 896px centered-square 8-bit PNGs (same processing as prep_padchest.py) into a NEW dir,
        the original PadChest PNGs are only read; annotations.jsonl rows as in padchest_gr_1024 (split="train").
        Abnormal findings get to_box=True when their label is boxed in >= half of the GR-train findings with that label
        (labels never seen in GR: boxed). Leak checks vs PadChest-GR: no shared study / image, no GR val/test patient.
check   (CPU): GR studies are also in the manual part -> process the same image from both copies, pixel difference.
pseudo  (cluster): teacher PG predictions for the to_box findings -> boxes; writes padchest_synth_s1/annotations.jsonl
        (images/ = symlink to the 896 dir).

  See README.md for complete commands with explicit source paths.
  python synth_prep.py pseudo --data work/data --preds work/predictions/teacher_pg.jsonl
"""
import argparse
import json
import os
import time
from pathlib import Path
from collections import Counter

p = argparse.ArgumentParser()
p.add_argument("step", choices=["images", "check", "pseudo"])
p.add_argument("--synth", help="assembled Qwen reports directory")
p.add_argument("--src", help="original PadChest images directory")
p.add_argument("--gr", help="original PadChest-GR directory")
p.add_argument("--gr_ann", help="prepared GR annotations.jsonl")
p.add_argument("--out", help="new images-stage output directory")
p.add_argument("--csv", help="original PadChest metadata, required for check")
p.add_argument("--size", type=int, default=896)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--data", help="parent of padchest_synth_896, used by pseudo")
p.add_argument("--preds", help="teacher PG predictions, used by pseudo")
args = p.parse_args()
required = {"images": ["synth", "src", "gr", "gr_ann", "out"],
            "pseudo": ["data", "preds"], "check": ["src", "gr", "csv"]}[args.step]
for key in required:
    if not getattr(args, key):
        p.error(f"--{key} is required for {args.step}")
if args.step == "images" and Path(args.out).exists():
    p.error("images output exists; choose a fresh destination")
if args.step == "pseudo" and (Path(args.data)/"padchest_synth_s1").exists():
    p.error("pseudo output exists; choose a fresh data parent")


def clean(s):
    s = " ".join((s or "").split())
    return s[:-1] if s.endswith(".") else s


def square(path):
    """16-bit PNG -> min-max 8-bit -> zero-padded centered square -> size x size; returns image and geometry"""
    import cv2
    import numpy as np
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    H, W = img.shape
    side = max(H, W)
    top, left = (side - H) // 2, (side - W) // 2
    sq = np.zeros((side, side), np.uint8)
    sq[top:top + H, left:left + W] = img
    return cv2.resize(sq, (args.size, args.size), interpolation=cv2.INTER_AREA), dict(H=H, W=W, top=top, left=left, side=side)


def convert(job):
    import cv2
    cv2.setNumThreads(1)
    image_id, image_dir = job
    sq, geo = square(f"{args.src}/{image_dir}/{image_id}")
    cv2.imwrite(f"{args.out}/images/{image_id}", sq, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return image_id, geo


if args.step == "images":
    from multiprocessing import Pool

    import pandas as pd
    reports = json.load(open(f"{args.synth}/grounded_reports_synth.json"))
    mt = pd.read_csv(f"{args.synth}/master_table_synth.csv", usecols=["StudyID", "ImageID", "PatientID", "ImageDir"])
    meta = mt.drop_duplicates("StudyID").set_index("StudyID")
    gr = pd.read_csv(f"{args.gr}/master_table.csv", usecols=["StudyID", "ImageID", "PatientID", "split"])
    # leak checks
    sids, iids = {r["StudyID"] for r in reports}, {r["ImageID"] for r in reports}
    pids = set(meta.PatientID.astype(str))
    assert not sids & set(gr.StudyID), "synth study in PadChest-GR"
    assert not iids & set(gr.ImageID), "synth image in PadChest-GR"
    assert not pids & set(gr[gr.split != "train"].PatientID.astype(str)), "synth patient in GR validation/test"
    print(f"leak checks ok: {len(reports)} studies, {len(pids)} patients; none in GR, no GR val/test patient; "
          f"{len(pids & set(gr[gr.split == 'train'].PatientID.astype(str)))} patients also have GR-train studies")
    # which abnormal findings get boxes: GR-train frequency per label
    st = {}
    for r in map(json.loads, open(args.gr_ann)):
        if r["split"] == "train":
            for f in r["findings"]:
                for lab in f["labels"] if f["abnormal"] else []:
                    st.setdefault(lab, []).append(bool(f["boxes"]))
    boxed = {lab: sum(v) / len(v) >= 0.5 for lab, v in st.items()}
    print("labels not boxed (GR-train majority):", sorted(lab for lab, b in boxed.items() if not b))

    os.makedirs(f"{args.out}/images", exist_ok=True)
    jobs = [(r["ImageID"], int(meta.loc[r["StudyID"], "ImageDir"])) for r in reports]
    jobs = [j for j in jobs if not os.path.exists(f"{args.out}/images/{j[0]}")]
    geo = {}
    if os.path.exists(f"{args.out}/geometry.jsonl"):
        geo = {d["image_id"]: d for d in map(json.loads, open(f"{args.out}/geometry.jsonl"))}
    print(f"converting {len(jobs)} images ({len(reports) - len(jobs)} done)", flush=True)
    started = time.monotonic()
    with Pool(args.workers) as pool, open(f"{args.out}/geometry.jsonl", "a") as g:
        for k, (iid, gm) in enumerate(pool.imap_unordered(convert, jobs, chunksize=8)):
            geo[iid] = {"image_id": iid, **gm}
            g.write(json.dumps(geo[iid]) + "\n")
            if k % 1000 == 0:
                elapsed = time.monotonic() - started
                print(f"  {k+1}/{len(jobs)} elapsed={elapsed:.1f}s ETA={elapsed/(k+1)*(len(jobs)-k-1):.1f}s", flush=True)
    c = Counter()
    with open(f"{args.out}/annotations.jsonl", "w") as f:
        for r in reports:
            fs = []
            for x in r["findings"]:
                tb = bool(x["abnormal"]) and any(boxed.get(lab, True) for lab in x.get("labels") or [])
                fs.append({"text": clean(x["sentence_en"]), "abnormal": bool(x["abnormal"]), "labels": x.get("labels") or [],
                           "boxes_orig": [], "boxes": [], "extra_boxes": [], "to_box": tb})
                c["abnormal"] += bool(x["abnormal"]); c["to_box"] += tb
            gm = {k: v for k, v in geo[r["ImageID"]].items() if k != "image_id"}
            f.write(json.dumps({"study_id": r["StudyID"], "image_id": r["ImageID"],
                                "patient_id": str(meta.loc[r["StudyID"], "PatientID"]), "split": "train", **gm,
                                "findings": fs}) + "\n")
    print(f"annotations: {len(reports)} studies, {c['abnormal']} abnormal findings, {c['to_box']} to box")

elif args.step == "check":
    import numpy as np
    import pandas as pd
    mt = pd.read_csv(args.csv, usecols=["ImageID", "ImageDir"]).set_index("ImageID")
    gr = json.load(open(f"{args.gr}/grounded_reports_20240819.json"))[:20]
    for s in gr:
        a, ga = square(f"{args.gr}/PadChest_GR/{s['ImageID']}")
        b, gb = square(f"{args.src}/{int(mt.loc[s['ImageID'], 'ImageDir'])}/{s['ImageID']}")
        d = np.abs(a.astype(int) - b.astype(int))
        print(f"{s['ImageID'][:30]} GR {ga['H']}x{ga['W']} manual {gb['H']}x{gb['W']} | mean |diff| {d.mean():.2f} p99 {np.percentile(d, 99):.0f}")

else:  # pseudo
    from common import objs_to_report, parse_objs, pseudo_boxes

    pseudo = {}
    for d in map(json.loads, open(args.preds)):
        bs = [b for _, boxes in objs_to_report(parse_objs(d["prediction"])) for b in boxes]  # [y0,x0,y1,x1] 0-1000
        pseudo[(d["image_id"], d["finding_idx"])] = bs
    src = f"{args.data}/padchest_synth_896"
    out, c = [], Counter()
    for r in map(json.loads, open(f"{src}/annotations.jsonl")):
        fs = []
        for i, f in enumerate(r["findings"]):
            if f["to_box"]:
                pb, orig = pseudo_boxes(pseudo[(r["image_id"], i)], r)
                f = {**f, "boxes": pb, "boxes_orig": orig}
                c["boxed"] += 1; c["boxes"] += len(pb); c["no_box"] += not pb
            fs.append(f)
        out.append({**r, "findings": fs})
    d = f"{args.data}/padchest_synth_s1"
    os.makedirs(d, exist_ok=True)
    if not os.path.lexists(f"{d}/images"):
        os.symlink(str(Path(src, "images").resolve()), f"{d}/images")
    with open(f"{d}/annotations.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    print(f"{d}: {len(out)} studies, {c['boxed']} findings boxed by the teacher ({c['boxes']} boxes, "
          f"{c['no_box']} with no box parsed)")
