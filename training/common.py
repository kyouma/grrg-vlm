"""Prompt/answer format (MedGemma 1.5 native box format) and parsing, shared by train / generate / metrics.

Images are padded to a centered square (as in Google's MedGemma 1.5 localization notebook).
Boxes are [y0, x0, y1, x1] ints in [0, 1000] of that padded square.
Grounded report = JSON list in ```json...```: one {"box_2d", "label"} object per box (label = the sentence),
sentences without boxes are {"label": sentence}.
"""
import json
import re

# MedGemma 1.5 notebook instruction (the "reasoning" request is dropped)
INSTR = (
    "Instructions:\n"
    "The following user query will require outputting bounding boxes. The format of bounding boxes coordinates is "
    "[y0, x0, y1, x1] where (y0, x0) must be top-left corner and (y1, x1) the bottom-right corner. This implies that "
    "x0 < x1 and y0 < y1. Always normalize the x and y coordinates the range [0, 1000], meaning that a bounding box "
    "starting at 15% of the image width would be associated with an x coordinate of 150. You MUST output a single "
    "parseable json list of objects enclosed into ```json...``` brackets, for instance "
    '```json[{"box_2d": [800, 3, 840, 471], "label": "car"}, {"box_2d": [400, 22, 600, 73], "label": "dog"}]``` '
    "is a valid output. Now answer to the user query.\n\n"
    'Remember "left" refers to the patient\'s left side where the heart is and sometimes underneath an L in the '
    "upper right corner of the image.\n\n"
    "Query:\n"
)
GRG_QUERY = (
    "Write the findings of a radiology report for this chest X-ray, one finding per sentence. "
    'Output each sentence as an object whose "label" is the sentence. For every region that supports a positive '
    'finding, output an object with that sentence as "label" and the region as "box_2d"; sentences without '
    'regions have no "box_2d".'
)


def grg_prompt():
    return INSTR + GRG_QUERY


def pg_prompt(phrase):
    return INSTR + f"Where is the {phrase}?"


def to_1000(b):
    """padded-square normalized [x1, y1, x2, y2] -> MedGemma [y0, x0, y1, x1] ints in [0, 1000]"""
    c = lambda v: int(round(min(max(float(v), 0.0), 1.0) * 1000))
    x1, y1, x2, y2 = b
    return [c(y1), c(x1), c(y2), c(x2)]


def wrap(objs):
    return "```json" + json.dumps(objs) + "```"


def grg_target(findings):
    """findings: list of (sentence, [padded xyxy boxes])"""
    objs = []
    for text, boxes in findings:
        if boxes:
            objs += [{"box_2d": to_1000(b), "label": text} for b in boxes]
        else:
            objs.append({"label": text})
    return wrap(objs)


def pg_target(phrase, boxes):
    return wrap([{"box_2d": to_1000(b), "label": phrase} for b in boxes])


# ---------------- parsing ----------------
OBJ_RE = re.compile(r"\{[^{}]*\}")


def parse_objs(text):
    """Model output -> list of dicts. Tolerant to missing fences / truncated json."""
    text = text or ""
    if "<unused95>" in text:  # drop an (unrequested) thinking trace
        text = text.split("<unused95>", 1)[1]
    m = re.search(r"```json(.*?)(```|$)", text, re.S)
    s = (m.group(1) if m else text).strip()
    try:
        objs = json.loads(s)
        if isinstance(objs, dict):
            objs = [objs]
        return [o for o in objs if isinstance(o, dict)]
    except Exception:
        out = []
        for o in OBJ_RE.findall(s):  # salvage complete objects from truncated output
            try:
                out.append(json.loads(o))
            except Exception:
                pass
        return out


def valid_box(b):
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return None
    try:
        y0, x0, y1, x1 = [float(v) for v in b]
    except (TypeError, ValueError):
        return None
    return [y0, x0, y1, x1] if (y0 < y1 and x0 < x1) else None


def objs_to_report(objs):
    """-> list of (sentence, [box_2d ...]) in order of first appearance"""
    order, boxes = [], {}
    for o in objs:
        label = str(o.get("label", "")).strip().rstrip(".").strip()
        if not label:
            continue
        if label not in boxes:
            order.append(label)
            boxes[label] = []
        b = valid_box(o.get("box_2d"))
        if b:
            boxes[label].append(b)
    return [(s, boxes[s]) for s in order]


def box1000_to_orig(b, meta):
    """MedGemma [y0,x0,y1,x1] in padded square -> original-image normalized [x1,y1,x2,y2]"""
    y0, x0, y1, x1 = [v / 1000.0 * meta["side"] for v in b]
    c = lambda v: min(max(v, 0.0), 1.0)
    return [c((x0 - meta["left"]) / meta["W"]), c((y0 - meta["top"]) / meta["H"]),
            c((x1 - meta["left"]) / meta["W"]), c((y1 - meta["top"]) / meta["H"])]


def pseudo_boxes(boxes, meta):
    """Intersect teacher boxes with the image before emitting either coordinate system."""
    side, left, top, w, h = (meta[k] for k in ('side', 'left', 'top', 'W', 'H'))
    padded, original = [], []
    for box in boxes:
        y0, x0, y1, x1 = [v / 1000 * side for v in box]
        x0, y0 = max(x0, left), max(y0, top)
        x1, y1 = min(x1, left + w), min(y1, top + h)
        if x0 < x1 and y0 < y1:
            padded.append([x0 / side, y0 / side, x1 / side, y1 / side])
            original.append([(x0 - left) / w, (y0 - top) / h, (x1 - left) / w, (y1 - top) / h])
    return padded, original
