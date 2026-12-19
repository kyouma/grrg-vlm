"""Greedy batched GRG/PG generation with one process per GPU.

  python generate.py --ckpt CHECKPOINT --processor BASE --data DATASET --task grg --split validation --out predictions/grg_validation.jsonl

Use --shard I --nshard N for independent output files and combine all N shards for evaluation.
"""
import argparse
import json
import os
import time

from pathlib import Path
from common import grg_prompt, pg_prompt
p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True, help="full checkpoint dir, or base model dir when --adapter is given")
p.add_argument("--adapter", default=None)
p.add_argument("--processor", required=True, help="local base model processor")
p.add_argument("--data", required=True, help="prepared dataset directory")
p.add_argument("--task", choices=["grg", "pg"], required=True)
p.add_argument("--split", default="validation")
p.add_argument("--out", required=True)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--max_new_tokens", type=int, default=None)
p.add_argument("--img", type=int, default=896)
p.add_argument("--shard", type=int, default=0)
p.add_argument("--nshard", type=int, default=1)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--vision_attn", default="flash_attention_2")
args = p.parse_args()
if not 0 <= args.shard < args.nshard:
    p.error("require 0 <= shard < nshard")
if args.limit is not None and args.limit < 1:
    p.error("--limit must be positive")
if not Path(args.ckpt).is_dir() or not Path(args.processor).is_dir():
    p.error("checkpoint and processor must be existing local directories")
if Path(args.out).exists():
    p.error("output already exists; choose a fresh filename (no implicit resume)")
from validate_data import check_dataset
check_dataset(Path(args.data))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import cv2
import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, AutoProcessor
cv2.setNumThreads(1)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
max_new = args.max_new_tokens or (768 if args.task == "grg" else 160)

rows = [json.loads(l) for l in open(f"{args.data}/annotations.jsonl")]
items = []
for r in rows:
    if r["split"] != args.split:
        continue
    if args.task == "grg":
        items.append({"study_id": r["study_id"], "image_id": r["image_id"]})
    else:
        items += [{"study_id": r["study_id"], "image_id": r["image_id"], "finding_idx": i, "phrase": f["text"]}
                  for i, f in enumerate(r["findings"]) if f["boxes"] or f.get("to_box")]  # to_box: teacher labelling
items = items[: args.limit][args.shard:: args.nshard]

print(f"{args.task}/{args.split} shard {args.shard}/{args.nshard}: items={len(items)}", flush=True)
if not items:
    raise SystemExit(0)


def load(it):
    img = cv2.imread(f"{args.data}/images/{it['image_id']}", cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (args.img, args.img), interpolation=cv2.INTER_AREA)
    return it, Image.fromarray(img).convert("RGB")


model = AutoModelForImageTextToText.from_pretrained(args.ckpt, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
model.model.vision_tower.config._attn_implementation = args.vision_attn
model = model.cuda().eval()
processor = AutoProcessor.from_pretrained(args.processor)
processor.tokenizer.padding_side = "left"

loader = DataLoader(items, batch_size=args.bs, num_workers=4, collate_fn=lambda b: [load(x) for x in b])
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
t0, n = time.time(), 0
with open(args.out, "a") as f:
    for batch in loader:
        convs = [[{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": grg_prompt() if args.task == "grg" else pg_prompt(it["phrase"])}]}]
            for it, img in batch]
        inputs = processor.apply_chat_template(convs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            # no auto torch.compile (Gemma3's static cache triggers it; varying batch shapes would recompile)
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, disable_compile=True)
        preds = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for (it, _), pred in zip(batch, preds):
            f.write(json.dumps({**it, "task": args.task, "prediction": pred.strip()}) + "\n")
        f.flush()
        n += len(batch)
        el = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(items)} {el / n:.2f}s/sample eta {(len(items) - n) * el / n / 60:.1f}m",
              flush=True)
print("done", flush=True)
