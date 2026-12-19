#!/usr/bin/env python3
"""Launch a full-FT training stage via torchrun."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
from validate_data import check_dataset, check_separation

HERE = Path(__file__).resolve().parent


def command(args):
    n = args.gpus if args.gpus is not None else (2 if args.stage == 'teacher' else 4)
    if n not in (2, 4, 8): raise ValueError('full FSDP stage requires 2,4,8 GPUs: effective batch is32')
    base, gr, out = args.base_model.resolve(), args.gr_data.resolve(), args.output.resolve()
    model = args.s1_checkpoint.resolve() if args.stage == 's2' and args.s1_checkpoint else base
    if args.stage == 's2' and not args.s1_checkpoint: raise ValueError('S2 requires --s1-checkpoint')
    if args.stage == 's1' and not args.synth_data: raise ValueError('S1 requires --synth-data')
    data = args.synth_data.resolve() if args.stage == 's1' else gr
    for path in (base, model, gr, data):
        if out == path or out in path.parents or path in out.parents:
            raise ValueError('output and input directories must not overlap')
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('output must be new or empty; no implicit restart/resume')
    epochs, lr = {'teacher': (5, '1e-5'), 's1': (2, '1e-5'), 's2': (3, '5e-6')}[args.stage]
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={n}',
           str(HERE/'train.py'), '--mode', 'full', '--model', str(model), '--processor', str(base),
           '--data', str(data), '--out', str(out), '--epochs', str(epochs), '--lr', lr,
           '--bs', '4', '--grad_accum', str(32//(4*n)), '--img', '896', '--p_reader2', '0.3',
           '--warmup_ratio', '0.05', '--vision_attn', args.vision_attn]
    if args.stage == 's1': cmd += ['--val_data', str(gr), '--save_total_limit', '1']
    if args.smoke: cmd += ['--max_steps', '2', '--limit', '4', '--workers', '0']
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['teacher','s1','s2'], required=True)
    p.add_argument('--base-model', type=Path, required=True)
    p.add_argument('--gr-data', type=Path, required=True)
    p.add_argument('--synth-data', type=Path)
    p.add_argument('--s1-checkpoint', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpus', type=int)
    p.add_argument('--vision-attn', default='flash_attention_2', choices=['flash_attention_2','sdpa'])
    p.add_argument('--smoke', action='store_true', help='2 optimizer steps on a small dataset; use a separate output')
    p.add_argument('--dry-run', action='store_true', help='print command, do not inspect data/load models/create output')
    args = p.parse_args()
    try:
        cmd = command(args)
        print(shlex.join(cmd), flush=True)
        if args.dry_run: return
        for path in (args.base_model, args.s1_checkpoint):
            if path is not None and (not path.is_dir() or not (path/'config.json').is_file()):
                raise ValueError('model must be a local HF directory with config.json')
        gr = check_dataset(args.gr_data)
        if not gr['splits'].get('train') or not gr['splits'].get('validation'):
            raise ValueError('GR data must contain train and validation')
        if args.synth_data:
            synth = check_dataset(args.synth_data); check_separation(gr, synth)
        env = os.environ.copy()
        env.setdefault('OMP_NUM_THREADS','2')
        env.setdefault('PYTHONDONTWRITEBYTECODE','1')
        env['HF_HUB_OFFLINE'] = '1'; env['TRANSFORMERS_OFFLINE'] = '1'
        subprocess.run(cmd, check=True, env=env)
    except (ValueError, FileNotFoundError) as error:
        p.error(str(error))


if __name__ == '__main__': main()
