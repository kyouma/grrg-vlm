#!/usr/bin/env python3
"""CPU preflight of prepared SFT data and synthetic/GR split separation."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f'duplicate JSON key: {key}')
        out[key] = value
    return out


def check_dataset(root):
    root = Path(root).resolve()
    images, studies, patients, splits = set(), set(), defaultdict(set), Counter()
    with (root/'annotations.jsonl').open(encoding='utf-8') as stream:
        for n, line in enumerate(stream, 1):
            def invalid(value): raise ValueError(f'nonfinite JSON value: {value}')
            row = json.loads(line, object_pairs_hook=unique_object, parse_constant=invalid)
            iid, sid, split = row['image_id'], str(row['study_id']), row['split']
            if not isinstance(iid, str) or not iid or iid in ('.', '..') or '/' in iid or '\\' in iid or ':' in iid:
                raise ValueError(f'unsafe image filename at row {n}')
            if iid in images or sid in studies:
                raise ValueError(f'duplicate image/study at row {n}')
            if split not in ('train', 'validation', 'test'):
                raise ValueError(f'invalid split at row {n}')
            if not (root/'images'/iid).is_file():
                raise FileNotFoundError(root/'images'/iid)
            for key in ('W', 'H', 'side'):
                if not isinstance(row[key], (int, float)) or not math.isfinite(row[key]) or row[key] <= 0:
                    raise ValueError(f'invalid geometry: {key} at row {n}')
            if row['side'] != max(row['W'], row['H']) or min(row['top'], row['left']) < 0:
                raise ValueError(f'invalid square geometry at row {n}')
            if not isinstance(row['findings'], list) or not row['findings']:
                raise ValueError(f'empty findings at row {n}')
            for finding in row['findings']:
                if not isinstance(finding['text'], str) or not finding['text'].strip():
                    raise ValueError(f'empty finding text at row {n}')
                for key in ('boxes', 'boxes_orig', 'extra_boxes'):
                    if not isinstance(finding[key], list): raise ValueError(f'invalid {key}')
                    for box in finding[key]:
                        if (len(box) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                               or not math.isfinite(v) or not 0 <= v <= 1 for v in box)
                                or not box[0] < box[2] or not box[1] < box[3]):
                            raise ValueError(f'invalid {key} box at row {n}')
            images.add(iid); studies.add(sid); splits[split] += 1
            patient = row['patient_id']
            if isinstance(patient, bool) or not isinstance(patient, (str, int)) or not str(patient).strip():
                raise ValueError(f'invalid patient ID at row {n}')
            patients[split].add(str(patient))
    if not images: raise ValueError(f'empty dataset: {root}')
    for first, second in combinations(('train', 'validation', 'test'), 2):
        if patients[first] & patients[second]:
            raise ValueError(f'patient overlap between {first} and {second}')
    return dict(images=images, studies=studies, patients=patients, splits=dict(splits))


def check_separation(gr, synth):
    if gr['images'] & synth['images'] or gr['studies'] & synth['studies']:
        raise ValueError('synthetic image/study overlaps PadChest-GR')
    heldout = gr['patients']['validation'] | gr['patients']['test']
    if heldout & set().union(*synth['patients'].values()):
        raise ValueError('synthetic patient overlaps GR validation/test')
    if set(synth['splits']) != {'train'}:
        raise ValueError('synthetic dataset must be train-only')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gr-data', type=Path, required=True)
    parser.add_argument('--synth-data', type=Path)
    args = parser.parse_args()
    gr = check_dataset(args.gr_data)
    print('GR split counts:', gr['splits'])
    if args.synth_data:
        synth = check_dataset(args.synth_data)
        check_separation(gr, synth)
        print('Synthetic split counts:', synth['splits'])
        print('PASS: no shared GR study/image and no shared GR validation/test patient')


if __name__ == '__main__': main()
