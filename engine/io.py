"""Small JSON/path/output helpers. No model imports or implicit network access."""
import json
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f'duplicate JSON key: {key}')
        out[key] = value
    return out


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=_pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'non-finite number: {x}')))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def relative(base, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('path must be a non-empty string')
    p = Path(value).expanduser()
    return (p if p.is_absolute() else Path(base) / p).resolve()


def number(value, name, low=0, high=None, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name}: expected a finite number')
    if value < low or (high is not None and value > high) or (integer and not isinstance(value, int)):
        raise ValueError(f'{name}: value outside the permitted range')
    return value


def config(path, allowed):
    p = Path(path).resolve()
    d = read_json(p)
    if not isinstance(d, dict) or set(d) != set(allowed):
        raise ValueError(f'config requires exactly these keys: {sorted(allowed)}')
    return p, d


def rules(path):
    import re
    d = read_json(path)
    if not isinstance(d, dict) or set(d) != {'categories', 'anatomy', 'report'}:
        raise ValueError('rules require categories, anatomy and report')
    a, r = d['anatomy'], d['report']
    cs = []
    ids = set()
    for c in d['categories']:
        c = dict(c)
        c.setdefault('target', True)
        if not isinstance(c['id'], str) or not c['id'] or c['id'] in ids | {'normal', 'other'}:
            raise ValueError('category IDs must be unique non-empty strings')
        if not isinstance(c['target'], bool) or c['region'] not in a['regions']:
            raise ValueError('invalid category target/region')
        if not isinstance(c['patterns'], list) or not c['patterns']:
            raise ValueError('category patterns must be non-empty')
        ids.add(c['id'])
        cs.append(SimpleNamespace(**c))
    if not cs or r['other_region'] not in a['regions']:
        raise ValueError('empty categories or unknown other_region')
    for fields, names in [('sided', 'regions'), ('zoned', 'regions'), ('side_words', 'sides'), ('zone_words', 'zones')]:
        if set(a[fields]) - set(a[names]):
            raise ValueError(f'unknown anatomy key: {fields}')
    u, l = a['zone_bounds']
    if not 0 <= u < l <= 1:
        raise ValueError('zone_bounds must satisfy 0 <= upper < lower <= 1')
    pats = [p for c in cs for p in c.patterns] + [r['negation']] + r['normal_patterns'] + r['drop_normal_patterns']
    pats += list(a['side_words'].values()) + list(a['zone_words'].values())
    for p in pats:
        re.compile(p, re.I)
    return SimpleNamespace(categories=cs, anatomy=SimpleNamespace(**a), report=SimpleNamespace(**r))


def findings_document(d):
    """Validate the common interchange format without modifying the input."""
    if not isinstance(d, dict) or set(d) != {'image_size', 'findings'}:
        raise ValueError('findings JSON requires image_size and findings')
    size = d['image_size']
    if not isinstance(size, list) or len(size) != 2:
        raise ValueError('image_size must be [width, height]')
    W, H = [number(x, 'image size', low=1, integer=True) for x in size]
    if not isinstance(d['findings'], list) or not d['findings']:
        raise ValueError('findings must be a non-empty list')
    seen = set()
    for f in d['findings']:
        if not isinstance(f, dict) or set(f) != {'id', 'text_en', 'kind', 'categories', 'localization', 'support', 'boxes'}:
            raise ValueError('unexpected/missing finding fields')
        fid = f['id']
        if not isinstance(fid, str) or not fid.isascii() or not fid or len(fid) > 40 or not all(c.isalnum() or c in '_-' for c in fid) or fid in seen:
            raise ValueError('finding IDs must be unique ASCII letters/digits/_/- (up to 40 characters)')
        seen.add(fid)
        if not isinstance(f['text_en'], str) or not f['text_en'].strip():
            raise ValueError(f'{fid}: empty English text')
        if f['kind'] not in ('category', 'normal', 'other'):
            raise ValueError(f'{fid}: invalid kind')
        cats = f['categories']
        if not isinstance(cats, list) or any(not isinstance(c, str) or not c for c in cats) or len(set(cats)) != len(cats):
            raise ValueError(f'{fid}: invalid categories')
        if bool(cats) != (f['kind'] == 'category'):
            raise ValueError(f'{fid}: categories contradict kind')
        loc = f['localization']
        if not isinstance(loc, dict) or set(loc) != {'region', 'side', 'zone'}:
            raise ValueError(f'{fid}: localization requires region, side, zone')
        if not isinstance(loc['region'], str) or not loc['region'] or loc['side'] not in (None, 'left', 'right', 'bilateral') or loc['zone'] not in (None, 'upper', 'middle', 'lower'):
            raise ValueError(f'{fid}: invalid localization')
        if f['support'] is not None:
            number(f['support'], 'support', high=1)
        if not isinstance(f['boxes'], list):
            raise ValueError(f'{fid}: boxes must be a list')
        for b in f['boxes']:
            if not isinstance(b, list) or len(b) != 4:
                raise ValueError(f'{fid}: box must be [x0,y0,x1,y1]')
            x0, y0, x1, y1 = [number(x, 'pixel coordinate', integer=True) for x in b]
            if not 0 <= x0 < x1 <= W or not 0 <= y0 < y1 <= H:
                raise ValueError(f'{fid}: box outside image bounds')
    return d


def check_outputs(paths, inputs=(), overwrite=False, *, protected_dirs=()):
    paths = [Path(p).absolute() for p in paths]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError('output paths must differ')
    protected = {Path(p).resolve() for p in inputs if p is not None}
    directories = [Path(d).resolve() for d in protected_dirs]
    for p in paths:
        if any(p.resolve().is_relative_to(d) for d in directories):
            raise ValueError('output cannot be inside the model directory')
        if p.resolve() in protected:
            raise ValueError('output cannot replace an input/configuration file')
        if p.is_symlink() or (p.exists() and not p.is_file()):
            raise ValueError(f'output must be a regular file: {p}')
        if p.exists() and not overwrite:
            raise FileExistsError(f'output exists; use --overwrite: {p}')
    return paths


def write_outputs(values, inputs=(), overwrite=False, *, protected_dirs=()):
    """Stage all files, then atomically publish each file. No in-place writes."""
    paths = check_outputs(values, inputs, overwrite, protected_dirs=protected_dirs)
    stages = []
    try:
        for p, data in zip(paths, values.values()):
            p.parent.mkdir(parents=True, exist_ok=True)
            fd, temp = tempfile.mkstemp(prefix='.cxr-', suffix='.tmp', dir=p.parent)
            stages.append((p, Path(temp)))
            with os.fdopen(fd, 'wb') as out:
                out.write(data)
                out.flush()
                os.fsync(out.fileno())
        check_outputs(paths, inputs, overwrite, protected_dirs=protected_dirs)
        for p, temp in stages:
            if overwrite:
                os.replace(temp, p)
            else:
                os.link(temp, p)  # exclusive publication, including against a concurrent writer
                temp.unlink()
    finally:
        for _, temp in stages:
            temp.unlink(missing_ok=True)
