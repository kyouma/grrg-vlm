"""Prompt for stemmed PadChest report + physician labels -> PadChest-GR findings (es + en). Few-shot answers are GR gold."""
import json
import random
import re

SYSTEM = """You convert chest X-ray reports from the PadChest dataset into the sentence-level format of PadChest-GR.

Input: a Spanish report that was preprocessed into lowercase word STEMS (endings, accents and most stop words are cut: "aort elong" = "aorta elongada", "engros pleural apical bilateral" = "engrosamiento pleural apical bilateral", "sin hallazg signific" = "sin hallazgos significativos"), plus the labels a physician assigned to each report statement.

Output: the report as a list of findings, each one short sentence in proper Spanish ("es") and its English translation ("en").

Rules:
1. Reconstruct the statement's OWN words in correct, natural Spanish (full words, accents, articles), staying as close as possible to the stems. The labels are only tags: never replace the report's wording by the label name or a synonym ("hipoventilacion bibasal" stays "hipoventilación bibasal", "espondilosis" stays "espondilosis", "calcificacion cay" = "calcificación del cayado"). Keep every descriptive detail of the statement: qualifiers, size, side, location, cause or attribution ("a expensas del VI", "atribuible a cambios degenerativos"), comparison with previous studies and dates. Never add information that is not in the stems.
2. Each abnormal finding sentence carries exactly one label. When a statement holds several labels, split it into one sentence per label and repeat the shared qualifiers and location in each ("atelectasi infiltr camp medi derech" -> "Atelectasia en campo medio derecho." / "Infiltrados en campo medio derecho."; an "infiltrado intersticio-alveolar" with labels interstitial pattern + alveolar pattern -> two sentences).
3. Every label listed under "Labels to cover" goes into the "labels" of exactly one finding, spelled exactly as given; use no other labels.
4. Remove only the words that state a diagnosis marked "omit" (COPD signs = "signos radiológicos de EPOC", pneumonia, heart insufficiency, pulmonary hypertension, ...); keep everything else of that statement ("cardiomegali expens vi hipertension pulmon" -> "Cardiomegalia a expensas del VI.").
5. Statements of normality or absence of findings ("sin hallazg signific", "no se apreci infiltr ni condens") become findings with "labels": []. Keep each such statement once.
6. Keep the order of the report. Drop requests, recommendations and clinical context, they are not findings ("cit complet estudi con tc torax", "control posterior", "valor context clinic", "motiv consult").
7. Abbreviations: keep standard ones as written in uppercase (LSD, LSI, LM, LID, LII = lung lobes; VI, VD = ventricles; SNG = nasogastric tube; TET = endotracheal tube; TC = CT) and expand them in English (LSD -> right upper lobe). An abbreviation you cannot resolve stays as written in both languages.
8. Frequent stems: ingurgit = ingurgitado (engorged), pinzamient = pinzamiento (blunting), sen costofren = seno costofrénico, tram = trama, acun = acuñamiento (wedging), libr = libres (clear), cay = cayado (aortic arch), vertic = vértice (apex), hili = hilio(s), aument densid = aumento de densidad, engros = engrosamiento, dentr limit normal = dentro de límites normales.
9. "en" is a faithful, concise English translation of "es" in radiology style.

Answer with JSON only: {"findings": [{"labels": [...], "es": "...", "en": "..."}, ...]}"""


def query(it):
    lines = ["Report (stemmed Spanish, one statement per line):"]
    lines += [f"{i + 1}. {s}" for i, s in enumerate(it["stems"])]
    lines.append("\nPhysician labels per statement (the order may differ from the report):")
    for g in it["groups"]:
        if g["kind"] == "normal":
            s = "normal"
        elif g["kind"] == "diagnosis":
            s = "diagnosis only, omit: " + ", ".join(g["diagnosis"])
        else:
            s = "; ".join(g["labels"])
            if g["diagnosis"]:
                s += " [diagnosis, omit: " + ", ".join(g["diagnosis"]) + "]"
        if g["locs"]:
            s += " (location: " + ", ".join(g["locs"]) + ")"
        lines.append("- " + s)
    lines.append("\nLabels to cover: " + ("; ".join(it["target"]) if it["target"] else "none (normal study)"))
    return "\n".join(lines)


def answer(it):
    return json.dumps({"findings": [{"labels": g["labels"], "es": g["es"], "en": g["en"]} for g in it["gold"]]},
                      ensure_ascii=False)


def training_pool(pool):
    """Select training studies for demonstration retrieval."""
    pool = list(pool)
    if any(c.get('split') not in ('train', 'validation', 'test') for c in pool):
        raise ValueError('few-shot examples require an explicit dataset split')
    selected = [c for c in pool if c['split'] == 'train']
    if not selected:
        raise ValueError('few-shot pool must contain training studies')
    return selected


def pick_fewshot(train, n=10, seed=0):
    """deterministic, diverse: normal study, diagnosis to omit, statement split, abbreviation, the rest random"""
    rng = random.Random(seed)
    pool = [it for it in training_pool(train) if len(it["gold"]) <= 7 and len(it["stems"]) <= 8]
    rng.shuffle(pool)
    cats = [lambda it: not it["target"],
            lambda it: any(g["diagnosis"] for g in it["groups"]) and it["target"],
            lambda it: any(g["diagnosis"] for g in it["groups"]) and it["target"],
            lambda it: any(len(g["labels"]) >= 2 for g in it["groups"]),
            lambda it: any(len(g["labels"]) >= 2 for g in it["groups"]),
            lambda it: any("lsd" in st or " vi" in st or "lid" in st for st in it["stems"]) and it["target"]]
    shots = []
    for c in cats:
        shots.append(next(it for it in pool if c(it) and it not in shots))
    shots += [it for it in pool if it not in shots and it["target"]][: n - len(shots)]
    rng.shuffle(shots)
    return shots


def _toks(it):
    return {w for st in it["stems"] for w in st.split()}


def _study_order(sid):
    # Keep numeric ties ordered numerically and text ties lexicographically.
    return (0, sid) if isinstance(sid, int) else (1, sid)


def knn_fewshot(it, pool, k=10):
    """the k pool studies closest to `it`: Jaccard of stem words + 0.5 * Jaccard of labels; most similar last"""
    if "_toks" not in it:
        it["_toks"] = _toks(it)
    a, la = it["_toks"], set(it["target"])
    J = lambda x, y: len(x & y) / len(x | y) if x | y else 1.0
    scored = []
    for c in training_pool(pool):
        if str(c["study_id"]) == str(it["study_id"]):
            continue
        if "_toks" not in c:
            c["_toks"] = _toks(c)
        scored.append((J(a, c["_toks"]) + 0.5 * J(la, set(c["target"])), c["study_id"], c))
    scored.sort(key=lambda x: (x[0], _study_order(x[1])))
    return [c for _, _, c in scored[-k:]]


class Cover:
    """few-shot that covers the query statement by statement: for every stem sentence the pool studies holding the most
    similar stem sentence (Jaccard of words, inverted index, very common words skipped), then study-level kNN fill"""

    def __init__(self, pool, max_df=1500):
        self.pool, self.sents, idx = training_pool(pool), [], {}
        for c in self.pool:
            for st in c["stems"]:
                w = frozenset(st.split())
                for t in w:
                    idx.setdefault(t, []).append(len(self.sents))
                self.sents.append((w, c))
        self.idx = {t: v for t, v in idx.items() if len(v) <= max_df}

    def __call__(self, it, k=16, per_sentence=2):
        picked, ids = [], {str(it["study_id"])}
        for st in it["stems"]:
            q = frozenset(st.split())
            cand = {j for t in q for j in self.idx.get(t, ())}
            best = sorted(((len(q & self.sents[j][0]) / len(q | self.sents[j][0]), _study_order(self.sents[j][1]["study_id"]), j)
                           for j in cand), reverse=True)
            n = 0
            for _, _, j in best:
                sid = str(self.sents[j][1]["study_id"])
                if n == per_sentence:
                    break
                if sid not in ids:
                    ids.add(sid); picked.append(self.sents[j][1]); n += 1
        fill = [c for c in reversed(knn_fewshot(it, self.pool, k)) if str(c["study_id"]) not in ids][: max(k - len(picked), 0)]
        return list(reversed(fill)) + picked[:k]  # coverage shots last (closest to the query)


TRANSLATE_SYSTEM = """You translate Spanish chest X-ray report sentences (PadChest-GR) into English.
Each sentence gets a faithful, concise translation in radiology style; keep every detail, add nothing.
Answer with JSON only: {"en": ["...", ...]} with exactly one translation per input sentence, in order."""


def tquery(it):
    return json.dumps({"es": [g["es"] for g in it["gold"]]}, ensure_ascii=False)


def tanswer(it):
    return json.dumps({"en": [g["en"] for g in it["gold"]]}, ensure_ascii=False)


def tparse(content, it):
    """translation ceiling: gold structure and Spanish, only "en" from the model"""
    s = (content or "").strip()
    try:
        en = json.loads(s[s.index("{"): s.rindex("}") + 1])["en"]
        assert len(en) == len(it["gold"]), f"{len(en)} translations for {len(it['gold'])} sentences"
    except Exception as e:
        return None, [f"parse: {str(e)[:100]}"]
    return [{**g, "en": str(e).strip()} for g, e in zip(it["gold"], en)], []


def parse(content, it):
    """-> (findings, errors). findings: [{labels, abnormal, es, en}]"""
    s = (content or "").strip()
    m = re.search(r"```(?:json)?(.*?)(```|$)", s, re.S)
    if m:
        s = m.group(1).strip()
    try:
        if s.startswith("["):  # a bare list of findings instead of {"findings": [...]}
            fs = json.loads(s[: s.rindex("]") + 1])
        else:
            fs = json.loads(s[s.index("{"): s.rindex("}") + 1])["findings"]
        out = [{"labels": [y.strip() for x in (f.get("labels") or []) for y in str(x).split(";") if y.strip()],
                "es": str(f["es"]).strip(), "en": str(f["en"]).strip()} for f in fs]
    except Exception as e:
        return None, [f"parse: {str(e)[:100]}"]
    canon = {}
    for x in it["target"]:
        canon[x.lower()] = canon[x.lower().rstrip("s")] = x
    for f in out:  # "Bulla" / "bulla" for target "bullas" -> the target spelling
        f["labels"] = [x if x in it["target"] else canon.get(x.lower(), canon.get(x.lower().rstrip("s"), x)) for x in f["labels"]]
        f["abnormal"] = bool(f["labels"])
    merged = []  # a split that produced the same sentence twice -> one finding with both labels (as GR does)
    for f in out:
        twin = next((g for g in merged if g["abnormal"] and f["abnormal"] and g["en"].lower() == f["en"].lower()), None)
        if twin:
            twin["labels"] += [x for x in f["labels"] if x not in twin["labels"]]
        else:
            merged.append(f)
    out = merged
    errs = []
    used = [x for f in out for x in f["labels"]]
    if set(used) != set(it["target"]):
        errs.append(f"labels: missing {sorted(set(it['target']) - set(used))} extra {sorted(set(used) - set(it['target']))}")
    if any(not f["es"] or not f["en"] for f in out):
        errs.append("empty sentence")
    if not out:
        errs.append("no findings")
    return out, errs
