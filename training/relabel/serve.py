#!/usr/bin/env python3
"""Serve a local Qwen model with an isolated vLLM container."""
import argparse
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys


DEFAULT_IMAGE = 'vllm/vllm-openai:v0.31.0-cu129'


def command(args):
    model = args.model.resolve()
    if not model.is_dir() or not (model / 'config.json').is_file():
        raise ValueError('model must be a local HF directory with config.json')
    if ',' in str(model):
        raise ValueError('model path must not contain a comma')
    parts = args.gpus.split(',')
    if not parts or any(not part.isdecimal() for part in parts):
        raise ValueError('--gpus requires distinct numeric GPU indices')
    parts = [str(int(part)) for part in parts]
    if len(set(parts)) != len(parts):
        raise ValueError('--gpus requires distinct numeric GPU indices')
    if not 1 <= args.port <= 65535 or args.max_model_len < 1:
        raise ValueError('invalid port or context length')
    if not math.isfinite(args.gpu_memory_utilization) or not 0 < args.gpu_memory_utilization < 1:
        raise ValueError('GPU memory utilization must be between zero and one')
    cmd = ['docker', 'run', '--rm', '--init', '--name', args.name,
           '--gpus', '"device=' + ','.join(parts) + '"', '--shm-size', '16g',
           '--publish', f'127.0.0.1:{args.port}:8000',
           '--mount', f'type=bind,src={model},dst=/model,readonly']
    if hasattr(os, 'getuid'):
        cmd += ['--user', f'{os.getuid()}:{os.getgid()}']
    for key, value in {'HOME': '/tmp', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                       'HF_HUB_DISABLE_TELEMETRY': '1', 'VLLM_NO_USAGE_STATS': '1',
                       'VLLM_CACHE_ROOT': '/tmp/vllm', 'TRITON_CACHE_DIR': '/tmp/triton',
                       'XDG_CACHE_HOME': '/tmp/cache', 'TORCHINDUCTOR_CACHE_DIR': '/tmp/inductor',
                       'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '8'}.items():
        cmd += ['--env', f'{key}={value}']
    return cmd + [args.image, '--model', '/model', '--served-model-name', 'm',
                  '--tensor-parallel-size', str(len(parts)), '--max-model-len', str(args.max_model_len),
                  '--gpu-memory-utilization', str(args.gpu_memory_utilization),
                  '--limit-mm-per-prompt', '{"image": 0, "video": 0}',
                  '--reasoning-parser', 'qwen3', '--host', '0.0.0.0', '--port', '8000']


def check_gpus(indices):
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
        text=True)
    status = {}
    for line in output.splitlines():
        index, used, utilization = [value.strip() for value in line.split(',')]
        status[int(index)] = (int(used), int(utilization))
    for index in map(int, indices.split(',')):
        if index not in status:
            raise ValueError('a requested GPU was not found')
        used, utilization = status[index]
        if used > 1024 or utilization > 0:
            raise ValueError('a requested GPU is busy; select free devices')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--gpus', required=True, help='physical GPU indices, e.g. 0,1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--max-model-len', type=int, default=32768)
    p.add_argument('--gpu-memory-utilization', type=float, default=0.90)
    p.add_argument('--image', default=DEFAULT_IMAGE)
    p.add_argument('--name', default='cxr-qwen')
    p.add_argument('--dry-run', action='store_true', help='print command without checking GPUs or starting Docker')
    args = p.parse_args(argv)
    cmd = command(args)
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return 0
    check_gpus(args.gpus)
    return subprocess.run(cmd, check=False).returncode


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f'Error: {error}', file=sys.stderr)
        raise SystemExit(2)
