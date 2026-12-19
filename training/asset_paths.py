"""Local cache layout shared by explicit downloads and offline evaluation."""
import os
from pathlib import Path


def configure(root):
    root = Path(root).expanduser().resolve()
    os.environ['HF_HOME'] = str(root/'huggingface')
    os.environ['HF_HUB_CACHE'] = str(root/'huggingface/hub')
    os.environ['XDG_CACHE_HOME'] = str(root)
    os.environ['NLTK_DATA'] = str(root/'nltk_data')
    os.environ['CXR_TRAINING_CACHE'] = str(root)
    return root
