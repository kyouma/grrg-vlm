"""Portable cache settings for the vendored evaluation subset."""
import os
from pathlib import Path
_ROOT = Path(os.environ.get('CXR_TRAINING_CACHE', Path.home()/'.cache/cxr-training'))
CHEXBERT_CACHE_DIR = str(_ROOT/'chexbert-results')
CXRFESCORE_CACHE_DIR = str(_ROOT/'cxrfe-results')
