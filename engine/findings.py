"""English typing, anatomical localization and sample consensus."""
import re
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Finding:
    id: str                 # description element id: d1, d2, ...
    text_en: str
    boxes: list             # [[x1, y1, x2, y2]] input-image pixels
    kind: str               # category | normal | other
    categories: list = field(default_factory=list)  # matched category ids, first = type
    loc: dict = field(default_factory=dict)
    text: str = ""          # Russian
    confidence: float | None = None  # share of sampled answers with the same finding (None: not estimated)


class Typer:
    def __init__(self, cfg):
        self.cats = [(c.id, [re.compile(p, re.I) for p in c.patterns]) for c in cfg.categories]
        self.neg = re.compile(cfg.report.negation, re.I)
        self.normal = [re.compile(p, re.I) for p in cfg.report.normal_patterns]

    def __call__(self, text: str) -> tuple[str, list[str]]:
        if self.neg.search(text):
            return "normal", []
        if hit := [cid for cid, ps in self.cats if any(p.search(text) for p in ps)]:
            return "category", hit
        return ("normal" if any(p.search(text) for p in self.normal) else "other"), []


class Localizer:
    def __init__(self, cfg):
        self.a = cfg.anatomy
        self.side_re = {k: re.compile(v, re.I) for k, v in self.a.side_words.items()}
        self.zone_re = {k: re.compile(v, re.I) for k, v in self.a.zone_words.items()}

    def side(self, text, boxes, W, midline=False):
        hits = [k for k, r in self.side_re.items() if r.search(text)]
        if "bilateral" in hits or {"left", "right"} <= set(hits):
            return "bilateral"
        if hits:
            return hits[0]
        if not boxes:
            return None
        # frontal view: the left half of the image is the patient's right side; for generic regions (devices, sternotomy)
        # boxes centred on the midline get no side
        cs = [(x1 + x2) / 2 / W for x1, _, x2, _ in boxes]
        if midline and all(abs(c - 0.5) < 0.05 for c in cs):
            return None
        r, l = any(c < 0.5 for c in cs), any(c >= 0.5 for c in cs)
        wide = any(x1 < 0.4 * W and x2 > 0.6 * W for x1, _, x2, _ in boxes)
        return "bilateral" if (r and l) or wide else ("right" if r else "left")

    def zone(self, text, boxes, H):
        if hits := [k for k, r in self.zone_re.items() if r.search(text)]:
            return hits[0] if len(hits) == 1 else None
        if not boxes:
            return None
        u, l = self.a.zone_bounds
        yc = sum((y1 + y2) / 2 for _, y1, _, y2 in boxes) / len(boxes) / H
        return "upper" if yc < u else "middle" if yc < l else "lower"

    def __call__(self, text, boxes, region, W, H) -> dict:
        side = self.side(text, boxes, W, midline=region not in self.a.zoned) if region in self.a.sided else None
        zone = self.zone(text, boxes, H) if region in self.a.zoned else None
        parts = [self.a.regions[region]] + ([self.a.sides[side]] if side else []) + ([self.a.zones[zone]] if zone else [])
        return dict(region=region, side=side, zone=zone, text=", ".join(parts))


def union_iou(a, b, W, H, grid=512):
    """IoU of the unions of two box sets ([[x1, y1, x2, y2]] in pixels of a W x H image), on a coarse grid."""
    if not a or not b:
        return 0.0
    ms = []
    for bs in (a, b):
        m = np.zeros((grid, grid), bool)
        for x1, y1, x2, y2 in bs:
            r0, c0 = int(y1 / H * grid), int(x1 / W * grid)
            m[r0:max(r0 + 1, int(np.ceil(y2 / H * grid))), c0:max(c0 + 1, int(np.ceil(x2 / W * grid)))] = True
        ms.append(m)
    u = (ms[0] | ms[1]).sum()
    return float((ms[0] & ms[1]).sum() / u) if u else 0.0


def normal_finding(cfg, W, H) -> Finding:
    f = Finding("d1", cfg.report.normal_text_en, [], "normal", [], {}, cfg.report.normal_text)
    f.loc = Localizer(cfg)("", [], cfg.report.other_region, W, H)
    return f


def build(raw, cfg, W, H) -> list[Finding]:
    """raw: [(sentence_en, boxes)] from the VLM -> typed and localized findings; an empty answer -> one 'normal' element."""
    typer, loc = Typer(cfg), Localizer(cfg)
    region = {c.id: c.region for c in cfg.categories}
    drop = [re.compile(p, re.I) for p in cfg.report.drop_normal_patterns]
    out = []
    for s, boxes in raw:
        kind, cats = typer(s)
        if kind == "normal" and any(p.search(s) for p in drop):  # e.g. "No changes compared to the study of 21/10/15"
            continue
        r = region[cats[0]] if cats else cfg.report.other_region
        out.append(Finding(f"d{len(out) + 1}", s, boxes, kind, cats, loc(s, boxes, r, W, H)))
    return out or [normal_finding(cfg, W, H)]


STOP = frozenset("the of a an in and with is are at to on both right left bilateral there no signs sign which this that "
                 "be as by for from its it or than".split())


def _words(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2}


def same(f: Finding, g: Finding) -> bool:
    """Same finding in two answers: a shared category (sentences without one: >= half of the content words in common)
    and no contradicting side."""
    if f.kind != g.kind or f.kind == "normal":
        return False
    if f.kind == "category":
        if not set(f.categories) & set(g.categories):
            return False
    else:
        a, b = _words(f.text_en), _words(g.text_en)
        if not a or not b or len(a & b) / len(a | b) < 0.5:
            return False
    s1, s2 = f.loc.get("side"), g.loc.get("side")
    return not (s1 and s2 and s1 != s2 and "bilateral" not in (s1, s2))


def consolidate(greedy: list[Finding], samples: list[list[Finding]], cfg, W, H) -> tuple[list[Finding], dict]:
    """Self-consistency. Confidence of a finding = share of the sampled answers that have the same finding.
    Greedy findings with confidence < keep are dropped; findings the greedy answer missed are added when >= add of the
    samples report them.
    -> (findings numbered d1, d2, ..., {target category id: share of samples reporting it})"""
    c, n = cfg.vlm.consistency, len(samples)
    if not n:
        return greedy, {}
    out = []
    for f in greedy:
        if f.kind != "normal":
            f.confidence = round(sum(any(same(f, h) for h in s) for s in samples) / n, 3)
            if f.confidence < c.keep:
                continue
        out.append(f)
    clusters = []  # sampled findings absent from the greedy answer, grouped across samples
    for k, s in enumerate(samples):
        for h in s:
            if h.kind == "normal" or any(same(f, h) for f in greedy):
                continue
            if cl := next((cl for cl in clusters if same(cl[0][1], h)), None):
                cl.append((k, h))
            else:
                clusters.append([(k, h)])
    for cl in clusters:
        conf = len({k for k, _ in cl}) / n
        if conf < c.add:
            continue
        boxed = [h for _, h in cl if h.boxes]  # representative: the boxed member that overlaps the others most
        rep = max(boxed, key=lambda h: sum(union_iou(h.boxes, o.boxes, W, H) for o in boxed)) if boxed else cl[0][1]
        rep.confidence = round(conf, 3)
        out.append(rep)
    if any(f.kind != "normal" for f in out) and all(f.kind == "normal" for f in greedy):  # "no abnormalities" + an added finding
        normal = [re.compile(p, re.I) for p in cfg.report.normal_patterns]
        out = [f for f in out if f.kind != "normal" or not any(p.search(f.text_en) for p in normal)]
    for i, f in enumerate(out, 1):
        f.id = f"d{i}"
    scores = {x.id: round(sum(any(x.id in h.categories for h in s) for s in samples) / n, 3) for x in cfg.categories if x.target}
    return out or [normal_finding(cfg, W, H)], scores
