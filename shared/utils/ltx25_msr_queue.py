"""Opt-in exact-anchor routing for bounded local MSR benchmark queues."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def anchor_digest(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("MSR queue anchor must be an RGB uint8 image")
    h, w = rgb.shape[:2]
    return hashlib.sha256(f"{w}x{h}:".encode() + rgb.tobytes()).hexdigest()


def file_anchor_digest(path):
    with Image.open(path) as image:
        return anchor_digest(np.asarray(image.convert("RGB")))


def normalized_anchor_digest(chw):
    """Inverse of WanGP convert_image_to_tensor; never use fuzzy matching."""
    if chw.ndim != 3 or chw.shape[0] != 3:
        raise ValueError("MSR queue expects a single RGB CHW anchor")
    if chw.dtype != np.uint8:
        if not np.issubdtype(chw.dtype, np.floating) or not np.isfinite(chw).all() or chw.min() < -1.001 or chw.max() > 1.001:
            raise ValueError("MSR queue expects finite normalized image values")
        chw = np.rint((chw.astype(np.float32) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return anchor_digest(chw.transpose(1, 2, 0))


def resolve_source(manifest_path, chw):
    digest = normalized_anchor_digest(chw)
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1 or not isinstance(manifest.get("anchors"), dict):
        raise ValueError("Unsupported MSR queue manifest")
    entry = manifest["anchors"].get(digest)
    if not isinstance(entry, str):
        raise ValueError("MSR queue first-frame anchor did not exactly match a registered source")
    path = (manifest_path.parent / entry).resolve(strict=True)
    if (not path.is_relative_to(manifest_path.parent) or not path.is_file()
            or path.name != "expanded.mp4"):
        raise ValueError("MSR queue source must be an expanded video inside the benchmark job")
    return str(path), digest
