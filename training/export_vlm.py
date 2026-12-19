"""Export BF16 safetensors and processor files for diagnostic inference.

  python export_vlm.py --ckpt CHECKPOINT --base BASE --out models/medgemma-cxr

Weights are converted one shard at a time.
"""
import argparse
import json
import shutil
from pathlib import Path

PROC = ["preprocessor_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
        "special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "chat_template.json"]


def portable_config(value):
    """Keep model settings independent of the source directory."""
    if isinstance(value, dict):
        result = {k: portable_config(v) for k, v in value.items()
                  if k not in ('_name_or_path', 'name_or_path')}
        if isinstance(result.get('tokenizer_file'), str):
            result['tokenizer_file'] = Path(result['tokenizer_file'].replace('\\', '/')).name
        return result
    if isinstance(value, list):
        return [portable_config(v) for v in value]
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="trainer checkpoint dir (config.json + model-*.safetensors)")
    ap.add_argument("--base", required=True, help="base model dir with the processor / tokenizer files")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, base, out = Path(a.ckpt).resolve(), Path(a.base).resolve(), Path(a.out).resolve()
    if any(out == x or out in x.parents or x in out.parents for x in (src, base)):
        ap.error("input and output directories must not overlap")
    index = json.loads((src / "model.safetensors.index.json").read_text(encoding='utf-8'))
    cfg = portable_config(json.loads((src / "config.json").read_text(encoding='utf-8')))
    shards = sorted(set(index['weight_map'].values()))
    if not shards:
        ap.error('weight index is empty')
    for group in [('tokenizer_config.json',), ('tokenizer.json', 'tokenizer.model'),
                  ('processor_config.json', 'preprocessor_config.json')]:
        if not any((base / name).is_file() for name in group):
            ap.error('base model requires ' + ' or '.join(group))
    for shard in shards:
        if Path(shard).name != shard or '\\' in shard or not (src / shard).is_file():
            ap.error('weight index must reference local shard files')
    import torch
    from safetensors.torch import load_file, save_file
    out.mkdir(parents=True, exist_ok=False)
    total = 0
    for shard in shards:
        sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous() for k, v in load_file(src / shard).items()}
        total += sum(v.numel() * v.element_size() for v in sd.values())
        save_file(sd, out / shard, metadata={"format": "pt"})
        print("wrote", shard, flush=True)
    index["metadata"] = {"total_size": total}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    cfg["torch_dtype"] = cfg["dtype"] = "bfloat16"
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    for root, names in ((src, ['generation_config.json']), (base, PROC)):
        for name in names:
            source = root / name
            if source.is_file():
                if name.endswith('_config.json'):
                    config = portable_config(json.loads(source.read_text(encoding='utf-8')))
                    (out / name).write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
                else:
                    shutil.copy(source, out / name)
    print(f"done: {out} ({total / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()
