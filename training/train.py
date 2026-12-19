"""SFT of MedGemma 1.5-4B on PadChest-GR: grounded report generation (GRG) + phrase grounding (PG),
MedGemma-native box format (see common.py), 896px centered-square images, loss on the answer only.

  full FT (FSDP, fp32 master weights + bf16 compute):
    torchrun --standalone --nproc_per_node=2 train.py --mode full --model BASE --processor BASE --data DATASET --out RUN_DIR
  LoRA (DDP, bf16 base):
    torchrun --standalone --nproc_per_node=2 train.py --mode lora --model BASE --processor BASE --data DATASET --out RUN_DIR
  two-stage: stage 1 on another train set with PadChest-GR validation (--val_data), stage 2 from its checkpoint (--model)
"""
import argparse
import json
import os
import random
import time

from pathlib import Path
import math

from common import grg_prompt, grg_target, pg_prompt, pg_target

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["full", "lora"], required=True)
p.add_argument("--model", required=True, help="local base model or full checkpoint")
p.add_argument("--processor", required=True, help="local base model processor")
p.add_argument("--data", required=True, help="prepared dataset directory")
p.add_argument("--val_data", default=None, help="data dir of the validation rows (default: --data)")
p.add_argument("--out", required=True)
p.add_argument("--epochs", type=float, default=5)
p.add_argument("--lr", type=float, default=None, help="default: 1e-5 full, 1e-4 lora")
p.add_argument("--bs", type=int, default=4)
p.add_argument("--grad_accum", type=int, default=4)
p.add_argument("--warmup_ratio", type=float, default=0.05)
p.add_argument("--lora_r", type=int, default=64)
p.add_argument("--img", type=int, default=896)
p.add_argument("--p_reader2", type=float, default=0.3, help="prob. to use the 2nd reader's boxes for a sentence")
p.add_argument("--vision_attn", default="flash_attention_2")
p.add_argument("--workers", type=int, default=6)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--limit", type=int, default=None, help="cap samples per split (smoke tests)")
p.add_argument("--save_total_limit", type=int, default=None, help="keep only the last N epoch checkpoints")
args = p.parse_args()
if args.limit is not None and args.limit < 1:
    p.error("--limit must be positive")
if not math.isfinite(args.epochs) or args.epochs <= 0 or args.bs < 1 or args.grad_accum < 1:
    p.error("epochs, batch size and accumulation must be positive")
if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
    p.error("learning rate must be finite and positive")
if not 0 <= args.p_reader2 <= 1 or not 0 <= args.warmup_ratio <= 1:
    p.error("reader2 probability and warmup ratio must be in [0,1]")
for name in ("model", "processor", "data"):
    if not Path(getattr(args, name)).is_dir():
        p.error(f"--{name} must be an existing local directory")
if Path(args.out).exists() and (not Path(args.out).is_dir() or any(Path(args.out).iterdir())):
    p.error("--out must be new or empty; restarting over prior checkpoints is forbidden")
from validate_data import check_dataset
check_dataset(Path(args.data))
if args.val_data:
    check_dataset(Path(args.val_data))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import albumentations as A
import cv2
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset
from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_callback import PrinterCallback
cv2.setNumThreads(1)
lr = args.lr or (1e-5 if args.mode == "full" else 1e-4)
rank = int(os.environ.get("RANK", 0))


def log(*a):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class PadChestSFT(Dataset):
    def __init__(self, rows, train):
        self.train = train
        self.items = []
        for r in rows:
            self.items.append(("grg", r, None))
            self.items += [("pg", r, i) for i, f in enumerate(r["findings"]) if f["boxes"]]
        self.aug = A.Compose(
            [A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-5, 5),
                      border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5)],
            bbox_params=A.BboxParams(format="albumentations", label_fields=["owner"], clip=True, min_visibility=0.3),
        ) if train else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i, use_aug=True):
        task, r, fi = self.items[i]
        img = cv2.imread(f"{r.get('_root', args.data)}/images/{r['image_id']}", cv2.IMREAD_GRAYSCALE)
        fboxes = []
        for f in r["findings"]:
            use2 = self.train and f["extra_boxes"] and random.random() < args.p_reader2
            fboxes.append(f["extra_boxes"] if use2 else f["boxes"])
        if self.aug is not None and use_aug:
            flat = [([min(max(v, 0.0), 1.0) for v in b], k) for k, bs in enumerate(fboxes) for b in bs]
            flat = [(b, k) for b, k in flat if b[0] < b[2] and b[1] < b[3]]
            out = self.aug(image=img, bboxes=[b for b, _ in flat], owner=[k for _, k in flat])
            img, fboxes = out["image"], [[] for _ in fboxes]
            for b, k in zip(out["bboxes"], out["owner"]):
                fboxes[int(k)].append([float(v) for v in b])
            if task == "pg" and not fboxes[fi]:  # the phrase's box was pushed out -> take the sample un-augmented
                return self.__getitem__(i, use_aug=False)
        image = Image.fromarray(cv2.resize(img, (args.img, args.img), interpolation=cv2.INTER_AREA)).convert("RGB")
        if task == "grg":
            return image, grg_prompt(), grg_target([(f["text"], b) for f, b in zip(r["findings"], fboxes)])
        text = r["findings"][fi]["text"]
        return image, pg_prompt(text), pg_target(text, fboxes[fi])


def make_collate(processor):
    sot = processor.tokenizer.convert_tokens_to_ids("<start_of_turn>")

    def collate(batch):
        texts, images = [], []
        for image, prompt, target in batch:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
                    {"role": "assistant", "content": [{"type": "text", "text": target}]}]
            texts.append(processor.apply_chat_template(msgs, tokenize=False).strip())
            images.append([image])
        enc = processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        for row in range(labels.shape[0]):
            last_turn = (enc["input_ids"][row] == sot).nonzero().flatten()[-1].item()
            labels[row, : last_turn + 3] = -100  # mask everything up to "<start_of_turn>model\n"
        labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        return enc

    return collate


class LinePrinter(TrainerCallback):
    def __init__(self):
        self.t0 = time.time()

    def on_log(self, a, state, control, logs=None, **kw):
        el = time.time() - self.t0
        eta = el / max(state.global_step, 1) * (state.max_steps - state.global_step)
        msg = " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in (logs or {}).items())
        log(f"step {state.global_step}/{state.max_steps} | {msg} | elapsed {el / 60:.1f}m eta {eta / 60:.1f}m")


rows = [json.loads(l) for l in open(f"{args.data}/annotations.jsonl")]
val_rows = [{**json.loads(l), "_root": args.val_data} for l in open(f"{args.val_data}/annotations.jsonl")] if args.val_data else rows
train_ds = PadChestSFT([r for r in rows if r["split"] == "train"], train=True)
val_ds = PadChestSFT([r for r in val_rows if r["split"] == "validation"], train=False)
if args.limit:
    train_ds, val_ds = Subset(train_ds, range(min(args.limit, len(train_ds)))), Subset(val_ds, range(min(args.limit, len(val_ds))))
log(f"mode={args.mode} lr={lr} model={args.model} data={args.data} train={len(train_ds)} val={len(val_ds)} "
    "(GRG studies + PG phrases)")

processor = AutoProcessor.from_pretrained(args.processor)
processor.tokenizer.padding_side = "right"
model = AutoModelForImageTextToText.from_pretrained(
    args.model,
    torch_dtype=torch.float32 if args.mode == "full" else torch.bfloat16,
    attn_implementation="sdpa",  # LM must keep Gemma3's bidirectional image mask -> no FA2 there
)
# FA2 only inside the SigLIP vision tower (no masks there, 4096 patches at 896px).
# The tower holds its own (deep-copied) config, so switch it there.
vision_tower = model.model.vision_tower
vision_tower.config._attn_implementation = args.vision_attn
log("attn: text", model.config.text_config._attn_implementation,
    "| vision", vision_tower.vision_model.encoder.layers[0].self_attn.config._attn_implementation)

common = dict(
    output_dir=args.out, num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=lr,
    per_device_train_batch_size=args.bs, per_device_eval_batch_size=8, gradient_accumulation_steps=args.grad_accum,
    lr_scheduler_type="cosine", warmup_ratio=args.warmup_ratio, max_grad_norm=1.0, bf16=True,
    logging_steps=5, eval_strategy="epoch", save_strategy="epoch", save_only_model=True, save_total_limit=args.save_total_limit,
    prediction_loss_only=True, report_to="none", disable_tqdm=True, seed=42,
    dataloader_num_workers=args.workers, remove_unused_columns=False, label_names=["labels"],
)
if args.mode == "full":
    targs = TrainingArguments(
        **common, weight_decay=0.01,
        fsdp="full_shard auto_wrap",
        fsdp_config={"transformer_layer_cls_to_wrap": ["Gemma3DecoderLayer", "SiglipEncoderLayer"],
                     "activation_checkpointing": True, "use_orig_params": True, "sync_module_states": True,
                     "state_dict_type": "FULL_STATE_DICT"},
    )
else:
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",  # LM
                        "out_proj", "fc1", "fc2"],  # SigLIP
        modules_to_save=["multi_modal_projector"],
    ))
    model.enable_input_require_grads()
    if rank == 0:
        model.print_trainable_parameters()
    targs = TrainingArguments(**common, weight_decay=0.0, gradient_checkpointing=True,
                              gradient_checkpointing_kwargs={"use_reentrant": False},
                              ddp_find_unused_parameters=False)

trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=make_collate(processor))
trainer.remove_callback(PrinterCallback)
trainer.add_callback(LinePrinter())
trainer.train()
if rank == 0:
    processor.save_pretrained(f"{args.out}/processor")
log("done")
