"""Relabelled PadChest studies -> files in the PadChest-GR layout, boxes empty (CPU preprocessing).

grounded_reports_synth.json: [{StudyID, ImageID, PreviousStudyID, PreviousImageID, findings}] as grounded_reports_20240819.json;
  abnormal findings carry labels, locations (the physician localizations of the statements holding the label), boxes = [].
master_table_synth.csv: GR master_table columns, one row per (abnormal finding, label), one "Normal" row per normal-only
  study; split = "synth"; plus ImageDir (image under the original PadChest images/<ImageDir>/<ImageID>).
Records marked valid=false are excluded after input coverage checks.

  python relabel/build_synth.py --relabel RESULTS_JSONL --items ITEMS_JSONL --csv METADATA_CSV --gr GR_DIRECTORY --out OUTPUT_DIRECTORY
"""
import argparse
import json
import os
from collections import Counter

from pathlib import Path
from relabel_io import records_by_study, validate_result


def load_inputs(items_path, results_path):
    items, results = records_by_study(items_path), records_by_study(results_path)
    if set(items) != set(results):
        raise ValueError('results must cover exactly the input studies: '
                         f'missing={len(set(items)-set(results))}, unexpected={len(set(results)-set(items))}')
    image_ids = [item['image_id'] for item in items.values()]
    if len(set(image_ids)) != len(image_ids):
        raise ValueError('duplicate image ID in input studies')
    checked = [validate_result(results[sid], items[sid]) for sid in items]
    if not any(record['valid'] for record in checked):
        raise ValueError('results contain no valid studies')
    return items, checked


p = argparse.ArgumentParser()
p.add_argument("--relabel", required=True)
p.add_argument("--items", required=True)
p.add_argument("--out", required=True)
p.add_argument("--csv", required=True, help="original PadChest metadata CSV")
p.add_argument("--gr", required=True, help="original PadChest-GR directory")
args = p.parse_args()
if Path(args.out).exists():
    p.error("output directory exists; choose a fresh destination")
import pandas as pd

items, rel = load_inputs(args.items, args.relabel)
meta = pd.read_csv(args.csv, low_memory=False, usecols=["ImageID", "ImageDir", "PatientID", "PatientBirth", "PatientSex_DICOM",
                                                          "StudyDate_DICOM"]).set_index("ImageID")
grmt = pd.read_csv(f"{args.gr}/master_table.csv", usecols=["label", "label_group"]).drop_duplicates("label")
label_group = dict(zip(grmt.label, grmt.label_group))

reports, rows, stat = [], [], Counter()
for d in rel:
    it = items[str(d['study_id'])]
    if not d["valid"]:
        stat["dropped_invalid"] += 1
        continue
    findings = []
    for f in d["findings"]:
        if not f["abnormal"]:
            findings.append({"sentence_en": f["en"], "sentence_es": f["es"], "abnormal": False})
            continue
        locs = list(dict.fromkeys(l for g in it["groups"] if set(g["labels"]) & set(f["labels"]) for l in g["locs"]))
        findings.append({"sentence_en": f["en"], "sentence_es": f["es"], "abnormal": True, "boxes": [], "extra_boxes": [],
                         "labels": f["labels"], "locations": locs, "progression": None})
    reports.append({"StudyID": it["study_id"], "ImageID": it["image_id"], "PreviousStudyID": None, "PreviousImageID": None,
                    "findings": findings})
    m = meta.loc[it["image_id"]]
    year = int(str(m.StudyDate_DICOM)[:4])
    base = {"StudyID": it["study_id"], "ImageID": it["image_id"], "boxes_count": 0, "extra_boxes_count": 0,
            "prior_study": False, "progression_status": None, "prior_imageID": None, "study_is_benchmark": False,
            "study_is_validation": False, "split": "synth", "PatientID": str(m.PatientID), "patient_is_benchmark": False,
            "PatientBirth": int(m.PatientBirth) if pd.notna(m.PatientBirth) else None, "PatientSex_DICOM": m.PatientSex_DICOM,
            "StudyDate_DICOM": m.StudyDate_DICOM, "StudyDate": year,
            "PatientAge": int(year - m.PatientBirth) if pd.notna(m.PatientBirth) else None, "Year": year,
            "ImageDir": int(m.ImageDir)}
    ab = [f for f in findings if f["abnormal"]]
    for f in ab:
        for lab in f["labels"]:
            rows.append({**base, "label": lab, "locations": str(f["locations"]), "sentence_en": f["sentence_en"],
                         "sentence_es": f["sentence_es"], "label_group": label_group.get(lab, "other")})
            stat["labels_outside_gr_vocab"] += lab not in label_group
    if not ab:
        rows.append({**base, "label": "Normal", "locations": "[]", "sentence_en": None, "sentence_es": None, "label_group": "Normal"})
    stat["studies"] += 1; stat["normal_only"] += not ab
    stat["abnormal_findings"] += len(ab); stat["normal_findings"] += len(findings) - len(ab)

os.makedirs(args.out, exist_ok=True)
with open(f"{args.out}/grounded_reports_synth.json", "w", encoding='utf-8') as stream:
    json.dump(reports, stream, ensure_ascii=False)
cols = ["StudyID", "ImageID", "label", "boxes_count", "extra_boxes_count", "locations", "prior_study", "progression_status",
        "prior_imageID", "sentence_en", "sentence_es", "study_is_benchmark", "study_is_validation", "split", "PatientID",
        "patient_is_benchmark", "PatientBirth", "PatientSex_DICOM", "StudyDate_DICOM", "StudyDate", "PatientAge",
        "label_group", "Year", "ImageDir"]
pd.DataFrame(rows)[cols].to_csv(f"{args.out}/master_table_synth.csv", index=False, encoding='utf-8')
print(dict(stat), "| relabelled", len(rel), "of", len(items), "items")
print("top labels:", Counter(r["label"] for r in rows).most_common(12))
