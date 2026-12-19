"""Training prompt, square preparation, tolerant parser and original-pixel geometry."""
import json
import math
import re
from dataclasses import dataclass, field
import cv2
import numpy as np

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
OBJ_RE = re.compile(r"\{[^{}]*\}")


@dataclass
class Geometry:  # input image inside the padded square
    W: int
    H: int
    side: int
    top: int
    left: int


@dataclass
class Answer:
    raw: str                # greedy answer (the report)
    geometry: Geometry
    samples: list[str] = field(default_factory=list)  # sampled answers for self-consistency


def geometry(W, H) -> Geometry:
    side = max(H, W)
    return Geometry(W, H, side, (side - H) // 2, (side - W) // 2)


def square(u8: np.ndarray, size: int) -> np.ndarray:
    """Centered zero padding to a square, resized as in training (1024 px stored PNG, then `size`)."""
    g = geometry(u8.shape[1], u8.shape[0])
    sq = np.zeros((g.side, g.side), np.uint8)
    sq[g.top:g.top + g.H, g.left:g.left + g.W] = u8
    sq = cv2.resize(sq, (1024, 1024), interpolation=cv2.INTER_AREA)
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)


def parse(text: str) -> list[dict]:
    """Model answer -> list of objects. Tolerant to a missing fence and to truncated JSON."""
    m = re.search(r"```json(.*?)(```|$)", text or "", re.S)
    s = (m.group(1) if m else text or "").strip()
    try:
        objs = json.loads(s)
        objs = [objs] if isinstance(objs, dict) else objs
        return [o for o in objs if isinstance(o, dict)]
    except Exception:
        out = []
        for o in OBJ_RE.findall(s):  # salvage complete objects
            try:
                out.append(json.loads(o))
            except Exception:
                pass
        return [o for o in out if isinstance(o, dict)]


def to_findings(objs: list[dict], g: Geometry) -> list[tuple[str, list[list[int]]]]:
    """-> [(sentence, [[x1, y1, x2, y2] input-image pixels, ...])] in order of first appearance, duplicate boxes dropped."""
    order, boxes = [], {}
    for o in objs:
        s = " ".join(str(o.get("label", "")).split()).rstrip(".").strip()
        if not s:
            continue
        if s not in boxes:
            order.append(s)
            boxes[s] = []
        try:
            y0, x0, y1, x1 = (float(v) / 1000 * g.side for v in o.get("box_2d"))
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            continue
        b = [round(min(max(x0 - g.left, 0), g.W)), round(min(max(y0 - g.top, 0), g.H)),
             round(min(max(x1 - g.left, 0), g.W)), round(min(max(y1 - g.top, 0), g.H))]
        if b[2] - b[0] >= 2 and b[3] - b[1] >= 2 and b not in boxes[s]:
            boxes[s].append(b)
    return [(s + ".", boxes[s]) for s in order]


