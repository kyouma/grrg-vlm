"""Offline native vLLM decoding: one greedy answer and sixteen sampled answers."""
import os
from pathlib import Path
from .context import build_context_prompt
from .parsing import INSTR, GRG_QUERY, square


def generate(xray, cfg, checkpoint, history):
    p = Path(checkpoint)
    if not (p / 'config.json').is_file():
        raise ValueError('checkpoint must contain the fine-tuned model and its processor files')
    # Set before importing torch/transformers/vLLM. No implicit downloads or telemetry.
    for key, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1',
                       'VLLM_ENABLE_V1_MULTIPROCESSING': '0', 'VLLM_LOGGING_STREAM': 'ext://sys.stderr',
                       'VLLM_LOGGING_LEVEL': 'WARNING', 'VLLM_NO_USAGE_STATS': '1', 'TOKENIZERS_PARALLELISM': 'false'}.items():
        os.environ[key] = value
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    if torch.cuda.device_count() != 1:
        raise ValueError('select exactly one GPU with CUDA_VISIBLE_DEVICES')
    import random
    import numpy as np
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    image = Image.fromarray(square(xray.pixels, 896)).convert('RGB')
    prompt = build_context_prompt(INSTR, GRG_QUERY, history)
    processor = AutoProcessor.from_pretrained(p, local_files_only=True)
    hf_messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
    enc = processor.apply_chat_template(hf_messages, add_generation_prompt=True, tokenize=True,
                                         return_dict=True, return_tensors='pt')
    if enc['input_ids'].shape[1] + cfg['max_new_tokens'] > cfg['max_model_len']:
        raise ValueError('image/prompt/history exceeds the token budget; no truncation was applied')
    del enc, processor
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RepetitionDetectionParams
    llm = LLM(str(p), dtype='bfloat16', seed=cfg['seed'], max_model_len=cfg['max_model_len'], max_num_seqs=17,
              kv_cache_memory_bytes=int(cfg['kv_cache_gb'] * 2**30), gpu_memory_utilization=0.35,
              limit_mm_per_prompt={'image': 1}, compilation_config={'mode': 0, 'cudagraph_mode': 'FULL_DECODE_ONLY'})
    rep = RepetitionDetectionParams(max_pattern_size=256, min_pattern_size=16, min_count=2)
    params = [SamplingParams(temperature=0.0, max_tokens=cfg['max_new_tokens'], repetition_detection=rep),
              SamplingParams(n=16, temperature=1.0, top_p=0.95, top_k=64, seed=cfg['seed'],
                             max_tokens=cfg['max_new_tokens'], repetition_detection=rep)]
    msgs = [{'role': 'user', 'content': [{'type': 'image_pil', 'image_pil': image}, {'type': 'text', 'text': prompt}]}]
    if not llm.reset_prefix_cache():
        raise RuntimeError('vLLM prefix cache was not reset')
    texts = [o.text.strip() for r in llm.chat([msgs] * 2, params, use_tqdm=False) for o in r.outputs]
    if len(texts) != 17:
        raise RuntimeError('model must return one greedy and sixteen sampled responses')
    return texts[0], texts[1:]
