#!/usr/bin/env python3
"""Diagnostic image analysis with optional previous-report context."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=str(ROOT / 'configs/default.json'))
    p.add_argument('--image', required=True, help='PNG, JPEG or frontal DICOM')
    p.add_argument('--history', help='UTF-8 previous-report text in English')
    p.add_argument('--output', required=True, help='structured findings JSON')
    p.add_argument('--answers', help='process saved answers: JSON with greedy and exactly 16 sample strings')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    from engine.io import config, relative, rules, read_json, number, findings_document, json_bytes, check_outputs, write_outputs
    from engine.imaging import input_config, load
    from engine import findings as F
    from engine.parsing import parse, to_findings, geometry
    from types import SimpleNamespace
    cp, cfg = config(args.config, {'rules', 'input', 'checkpoint', 'seed', 'max_new_tokens', 'max_model_len', 'kv_cache_gb', 'keep', 'add'})
    for key in ('seed', 'max_new_tokens', 'max_model_len'):
        number(cfg[key], key, low=0 if key == 'seed' else 1, integer=True)
    number(cfg['kv_cache_gb'], 'kv_cache_gb', low=0.01)
    for key in ('keep', 'add'):
        number(cfg[key], key, high=1)
    rp, ip = relative(cp.parent, cfg['rules']), relative(cp.parent, cfg['input'])
    model_path = relative(cp.parent, cfg['checkpoint'])
    protected = [cp, rp, ip, args.image, args.history, args.answers]
    check_outputs([args.output], protected, args.overwrite, protected_dirs=[model_path])
    rcfg = rules(rp)
    rcfg.vlm = SimpleNamespace(consistency=SimpleNamespace(keep=cfg['keep'], add=cfg['add']))
    x = load(args.image, input_config(ip))
    history = Path(args.history).read_text(encoding='utf-8') if args.history else None
    if history is not None and not history.strip():
        raise ValueError('history text must be non-empty')
    if args.answers:
        if history is not None:
            raise ValueError('--history cannot be combined with --answers: replay cannot apply new context')
        raw = read_json(args.answers)
        if not isinstance(raw, dict) or set(raw) != {'greedy', 'samples'}:
            raise ValueError('answers JSON requires exactly greedy and samples')
        greedy, samples = raw['greedy'], raw['samples']
    else:
        import tempfile
        import os
        from engine.model import generate
        # Short private cwd/temp root also bounds Unix-domain-socket paths.
        original = Path.cwd()
        oldtmp = os.environ.get('TMPDIR')
        with tempfile.TemporaryDirectory(prefix='cxr-') as tmp:
            try:
                os.chdir(tmp)
                os.environ['TMPDIR'] = tmp
                greedy, samples = generate(x, cfg, model_path, history)
            finally:
                os.chdir(original)
                if oldtmp is None:
                    os.environ.pop('TMPDIR', None)
                else:
                    os.environ['TMPDIR'] = oldtmp
    if not isinstance(greedy, str) or not isinstance(samples, list) or len(samples) != 16 or not all(isinstance(s, str) for s in samples):
        raise ValueError('require a greedy string and exactly 16 sample strings, including empty responses')
    W, H = x.wh
    g = geometry(W, H)
    objs = parse(greedy)
    if not any(str(o.get('label', '')).strip() for o in objs):
        raise ValueError('greedy model answer contains no findings')
    primary = F.build(to_findings(objs, g), rcfg, W, H)
    sampled = [F.build(to_findings(parse(s), g), rcfg, W, H) for s in samples]
    fs, _ = F.consolidate(primary, sampled, rcfg, W, H)
    result = {'image_size': [W, H], 'findings': [dict(id=f.id, text_en=f.text_en, kind=f.kind,
              categories=f.categories, localization={k: f.loc.get(k) for k in ('region', 'side', 'zone')},
              support=f.confidence, boxes=f.boxes) for f in fs]}
    findings_document(result)
    write_outputs({Path(args.output): json_bytes(result)}, protected, args.overwrite, protected_dirs=[model_path])
    print(f'Findings saved: {args.output}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        raise SystemExit(2)
