#!/usr/bin/env python3
"""Explicit network step for public model/NLTK assets. Never called by training automatically."""
import argparse
import os
from pathlib import Path
import shutil
from asset_paths import configure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group', choices=['base','evaluation'], required=True)
    p.add_argument('--output', type=Path, help='fresh local base model directory')
    p.add_argument('--revision', default='main', help='base model revision; prefer an immutable HF commit')
    p.add_argument('--cache-dir', type=Path, default=Path(__file__).resolve().parent/'cache')
    args = p.parse_args()
    root = configure(args.cache_dir)
    os.environ['HF_HUB_OFFLINE'] = '0'
    os.environ['TRANSFORMERS_OFFLINE'] = '0'
    from huggingface_hub import hf_hub_download, snapshot_download
    if args.group == 'base':
        if args.output is None: p.error('--output is required for base')
        if args.output.exists(): p.error('--output already exists')
        print('Downloading gated MedGemma: accept its terms and authenticate beforehand.', flush=True)
        snapshot_download('google/medgemma-1.5-4b-it', revision=args.revision, local_dir=str(args.output))
    else:
        for model in ['pamessina/CXRFE','pamessina/T5FactExtractor','bert-base-uncased']:
            print('Downloading', model, flush=True)
            snapshot_download(model)
        checkpoint = hf_hub_download('StanfordAIMI/RRG_scorers', 'chexbert.pth')
        (root/'chexbert').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpoint, root/'chexbert/chexbert.pth')
        import nltk
        for name in ['punkt','punkt_tab']:
            if not nltk.download(name, download_dir=str(root/'nltk_data'), quiet=False):
                raise RuntimeError('NLTK download failed: '+name)
    print('Assets prepared. Training/evaluation use offline mode.', flush=True)


if __name__ == '__main__': main()
