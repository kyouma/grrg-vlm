import nltk

REQUIRED_RESOURCES = ['punkt', 'punkt_tab']

def ensure_nltk_resources():
    """Check local NLTK resources."""
    missing_resources = []
    for resource in REQUIRED_RESOURCES:
        try:
            nltk.data.find(f'tokenizers/{resource}')
        except LookupError:
            missing_resources.append(resource)

    if missing_resources:
        raise RuntimeError('Missing NLTK assets. Run download_assets.py --group evaluation explicitly. '
                           + ', '.join(missing_resources))
