"""Raster/DICOM loading and training-compatible grayscale normalization."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


@dataclass
class XRay:
    pixels: np.ndarray

    @property
    def wh(self):
        return self.pixels.shape[1], self.pixels.shape[0]


def load(path, cfg):
    p = Path(path)
    with p.open('rb') as f:
        head = f.read(132)
    dicom = head[128:132] == b'DICM' or p.suffix.lower() in ('.dcm', '.dicom')
    if dicom:
        import pydicom
        from pydicom.pixels import apply_modality_lut, apply_voi_lut
        ds = pydicom.dcmread(p, force=p.suffix.lower() in ('.dcm', '.dicom'))
        modality = str(ds.get('Modality', '') or '').strip().upper()
        view = str(ds.get('ViewPosition', '') or '').strip().upper()
        if not view and ds.get('ViewCodeSequence'):
            meaning = str(ds.ViewCodeSequence[0].get('CodeMeaning', '')).strip().lower()
            view = {'postero-anterior': 'PA', 'antero-posterior': 'AP', 'lateral': 'LL', 'left lateral': 'LL', 'right lateral': 'RL'}.get(meaning, '')
        body = str(ds.get('BodyPartExamined', '') or '').strip().upper()
        if modality not in cfg.allowed_modalities or view not in cfg.allowed_views:
            raise ValueError('DICOM requires an allowed radiograph modality and frontal ViewPosition')
        if body and cfg.allowed_body_parts and body not in cfg.allowed_body_parts:
            raise ValueError('DICOM BodyPartExamined does not match the configured anatomy')
        a = ds.pixel_array
        if a.ndim == 4:
            a = a[0, ..., 0]
        elif a.ndim == 3:
            a = a[..., 0] if int(ds.get('SamplesPerPixel', 1)) > 1 else a[0]
        a = apply_modality_lut(a, ds)
        if cfg.dicom_voi_lut:
            a = apply_voi_lut(a, ds)
        if str(ds.get('PhotometricInterpretation', '')).upper() == 'MONOCHROME1':
            a = a.max() - a
    else:
        if not (head.startswith(b'\x89PNG\r\n\x1a\n') or head.startswith(b'\xff\xd8\xff')):
            raise ValueError('expected a PNG, JPEG or DICOM image')
        a = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError('cannot decode input image')
        if a.ndim == 3:
            a = cv2.cvtColor(a, cv2.COLOR_BGRA2GRAY if a.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if a.ndim != 2 or min(a.shape) < cfg.min_side:
        raise ValueError('image is not two-dimensional or its side is smaller than input.min_side')
    if not np.isfinite(a).all() or float(a.max()) <= float(a.min()):
        raise ValueError('blank or non-finite image')
    if a.dtype not in (np.uint8, np.uint16):
        a = a.astype(np.float32)
    return XRay(cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U))


def input_config(path):
    from .io import read_json, number
    from types import SimpleNamespace
    d = read_json(path)
    required = {'min_side', 'allowed_modalities', 'allowed_views', 'allowed_body_parts', 'dicom_voi_lut'}
    if not isinstance(d, dict) or set(d) != required:
        raise ValueError('input configuration has unexpected/missing keys')
    number(d['min_side'], 'min_side', low=1, integer=True)
    for key in ('allowed_modalities', 'allowed_views', 'allowed_body_parts'):
        if not isinstance(d[key], list) or not all(isinstance(s, str) and s for s in d[key]):
            raise ValueError(f'{key}: expected a list of strings')
    if not isinstance(d['dicom_voi_lut'], bool):
        raise ValueError('dicom_voi_lut must be boolean')
    return SimpleNamespace(**d)
