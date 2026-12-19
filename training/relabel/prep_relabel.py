"""PadChest (manual / Physician part) -> inputs for LLM relabelling into the PadChest-GR sentence format (CPU preprocessing).

PadChest reports are public only as Spanish stems ("aort elong . engros pleural apical bilateral .") with physician labels
per sentence (LabelsLocalizationsBySentence, order not aligned with the report). PadChest-GR has one sentence per finding
(es + en), abnormal findings carry exactly the PadChest labels minus diagnosis-level ones (COPD signs, pneumonia, ...).
All 4555 GR studies come from the manual part, so GR doubles as a parallel corpus (stems + labels -> GR findings).

GR selection, inferred from the data: no 'unchanged' / 'suboptimal study' / 'exclude' studies, no studies whose only
labels are diagnoses (0 in GR, 617 among the new ones), adults only, one frontal image per study, years 2014-2017
(the year is kept as a field, not filtered).

  python prep_relabel.py --csv PADCHEST_METADATA --gr GR_DIRECTORY --out work/relabel
  -> items_gr.jsonl (4555, with GR gold findings), items_new.jsonl (manual frontal studies outside GR), labels.json
"""
import argparse
import json
import os
import re
from collections import Counter

from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--csv", required=True, help="original PadChest metadata CSV")
p.add_argument("--gr", required=True, help="original PadChest-GR directory")
p.add_argument("--out", required=True, help="new output directory")
args = p.parse_args()
if Path(args.out).exists():
    p.error("output directory exists; choose a fresh destination")
import pandas as pd

# PadChest "differential diagnosis" labels: never kept as GR findings (the GR study keeps the other labels)
DIAG = {"COPD signs", "pneumonia", "atypical pneumonia", "heart insufficiency", "emphysema", "tuberculosis",
        "tuberculosis sequelae", "lung metastasis", "bone metastasis", "pulmonary edema", "pulmonary fibrosis",
        "post radiotherapy changes", "pulmonary hypertension", "pulmonary artery hypertension",
        "pulmonary venous hypertension", "lepidic adenocarcinoma", "asbestosis signs", "respiratory distress",
        "lymphangitis carcinomatosa"}
RENAME = {"hypoexpansion basal": "hypoexpansion"}
STUDY_EXCLUDE = {"unchanged", "suboptimal study", "exclude"}
FRONTAL = ["PA", "AP", "AP_horizontal"]

q = lambda s: [x.strip() for x in re.findall(r"'([^']*)'", str(s))]  # tolerant list-of-strings parser (some cells hold nan)


def groups_of(s):
    """LabelsLocalizationsBySentence -> deduplicated [{labels, locs, kind}] (kind: finding | normal | diagnosis)"""
    out, seen = [], set()
    for g in re.findall(r"\[([^\[\]]*)\]", str(s)[1:-1]) if isinstance(s, str) else []:
        xs = q(g)
        locs = [x[4:] for x in xs if x.startswith("loc ")]
        labs = [RENAME.get(x, x) for x in xs if x and not x.startswith("loc ")]
        key = (tuple(labs), tuple(locs))
        if key in seen or not labs:
            continue
        seen.add(key)
        keep = [x for x in labs if x not in DIAG and x != "normal"]
        kind = "finding" if keep else ("normal" if "normal" in labs else "diagnosis")
        out.append({"labels": keep, "locs": locs, "kind": kind, "diagnosis": [x for x in labs if x in DIAG]})
    return out


def stems_of(report):
    t = re.sub(r"(\d) \. (\d)", r"\1.\2", str(report if isinstance(report, str) else ""))  # "2 . 6 x 1 . 8 cm" = 2.6 x 1.8
    return [s.strip() for s in t.split(" .") if s.strip(" .")]


def target_of(labels):
    return sorted({RENAME.get(x, x) for x in q(labels)} - DIAG - {"normal", ""} - STUDY_EXCLUDE)


df = pd.read_csv(args.csv, low_memory=False)
df = df[df.MethodLabel == "Physician"]
df["year"] = pd.to_numeric(df.StudyDate_DICOM.astype(str).str[:4], errors="coerce")
df["age"] = df.year - pd.to_numeric(df.PatientBirth, errors="coerce")
fr = df[df.Projection.isin(FRONTAL)]
nfront = fr.StudyID.value_counts()

gr = json.load(open(f"{args.gr}/grounded_reports_20240819.json"))
mt = pd.read_csv(f"{args.gr}/master_table.csv", usecols=["StudyID", "split", "PatientID"]).drop_duplicates("StudyID")
gr_split = dict(zip(mt.StudyID, mt.split))
held_out_patients = set(mt[mt.split != "train"].PatientID)  # GR validation + test patients
gr_studies = set(mt.StudyID)
row_of = fr.set_index("ImageID")


def item(r, image_id):
    return {"study_id": r.StudyID, "image_id": image_id, "patient_id": r.PatientID, "projection": r.Projection,
            "year": None if pd.isna(r.year) else int(r.year), "stems": stems_of(r.Report),
            "groups": groups_of(r.LabelsLocalizationsBySentence), "target": target_of(r.Labels),
            "labels_raw": q(r.Labels)}


os.makedirs(args.out, exist_ok=True)
n_gr, mism = 0, Counter()
with open(f"{args.out}/items_gr.jsonl", "w") as f:
    for s in gr:
        r = row_of.loc[s["ImageID"]]
        it = item(r, s["ImageID"])
        gold = [{"labels": [RENAME.get(x, x) for x in (g.get("labels") or [])], "abnormal": bool(g.get("abnormal")),
                 "es": g["sentence_es"], "en": g["sentence_en"]} for g in s["findings"]]
        gl = sorted({x for g in gold if g["abnormal"] for x in g["labels"]})
        mism[gl == it["target"]] += 1
        f.write(json.dumps({**it, "split": gr_split[s["StudyID"]], "gold": gold}) + "\n")
        n_gr += 1
print(f"items_gr: {n_gr} | target label set == GR abnormal label set: {mism[True]} / {n_gr}")

why = Counter()
new = []
for sid, g in fr.groupby("StudyID"):
    r = g.iloc[0]
    labs = set(q(r.Labels))
    reason = ("in_gr" if sid in gr_studies else "gr_val_test_patient" if r.PatientID in held_out_patients
              else "multi_frontal" if nfront[sid] > 1 else "excluded_label" if labs & STUDY_EXCLUDE
              else "diagnosis_only" if labs & DIAG and not target_of(r.Labels)
              else "pediatric" if r.Pediatric == "PED" or (not pd.isna(r.age) and r.age < 18)
              else "empty_report" if not stems_of(r.Report) else "ok")
    why[reason] += 1
    if reason == "ok":
        new.append(item(r, r.ImageID))
with open(f"{args.out}/items_new.jsonl", "w") as f:
    f.writelines(json.dumps(x) + "\n" for x in new)
print("manual frontal studies:", dict(why.most_common()))
print(f"items_new: {len(new)} | years 2014-2017: {sum(1 for x in new if x['year'] and x['year'] >= 2014)} | "
      f"normal-only: {sum(not x['target'] for x in new) / len(new):.3f}")
gv = Counter(x for s in gr for g in s["findings"] if g.get("abnormal") for x in (g.get("labels") or []))
json.dump({"diagnosis": sorted(DIAG), "rename": RENAME, "study_exclude": sorted(STUDY_EXCLUDE), "gr_vocab": sorted(gv),
           "new_labels_outside_gr_vocab": Counter(x for it in new for x in it["target"] if x not in gv).most_common()},
          open(f"{args.out}/labels.json", "w"), indent=1)
