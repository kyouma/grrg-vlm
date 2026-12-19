#!/usr/bin/env python3
"""Choose on validation only by mean(CXRFEScore, untyped box F1@0.5). No test refit."""
import argparse
import json
import math
from pathlib import Path


def choose(candidates, expected_images):
    if not candidates: raise ValueError('no candidates')
    ranked = []
    for checkpoint, metrics_path in candidates:
        m = json.loads(Path(metrics_path).read_text(encoding='utf-8'))
        if m.get('split') != 'validation' or m.get('n_images') != expected_images:
            raise ValueError('requires complete validation metrics with the expected number of images')
        cxrfe = m['cxrfescore'][0]  # original metric writes [mean, bootstrap std]
        f1 = m['box_F1']
        if any(isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) for v in [cxrfe,f1]):
            raise ValueError('invalid validation metric')
        ranked.append(dict(checkpoint=str(checkpoint), score=(cxrfe+f1)/2,
                           cxrfescore=cxrfe, box_F1=f1))
    # Stable tie: first candidate in explicit command order (list epochs chronologically).
    return max(ranked, key=lambda x:x['score']), ranked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate', action='append', required=True, metavar='CHECKPOINT=METRICS_JSON')
    p.add_argument('--expected-images', type=int, default=455)
    p.add_argument('--output', type=Path, help='optional fresh selection JSON')
    args = p.parse_args()
    if args.expected_images < 1: p.error('--expected-images must be positive')
    try:
        pairs = []
        for item in args.candidate:
            checkpoint, path = item.split('=',1)
            if not checkpoint or not path: raise ValueError('empty candidate path')
            pairs.append((checkpoint,path))
        winner, ranked = choose(pairs, args.expected_images)
        result = json.dumps(dict(selected=winner,candidates=ranked),ensure_ascii=False,indent=2)
        if args.output:
            with args.output.open('x',encoding='utf-8') as stream: stream.write(result+'\n')
        print(result)
    except (ValueError, KeyError) as error: p.error(str(error))


if __name__ == '__main__': main()
