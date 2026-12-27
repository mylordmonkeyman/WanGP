"""Opt-in exact-anchor routing for bounded local MSR benchmark queues."""
from fractions import Fraction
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
            or path.name not in {"expanded.mp4", "source-rgb.npy"}):
        raise ValueError("MSR queue source must be an expanded video inside the benchmark job")
    return str(path), digest


def load_raw_msr_frames(path, width, height, frames, fps):
    """Expand exact uint8 RGB source frames by the same hold map as the MP4 path."""
    path = Path(path).resolve(strict=True)
    if path.name != "source-rgb.npy" or not (9 <= frames <= 97 and (frames-1) % 8 == 0
            and width % 32 == height % 32 == 0 and 0 < width*height <= 832*480):
        raise ValueError("Invalid bounded raw MSR input")
    manifest = json.loads((path.parent / "manifest.json").read_text())
    info = manifest["source_info"]
    holds = manifest["holds"]
    if (manifest.get("mode") != "msr_full_raw"
            or (info["width"], info["height"]) != (width, height)
            or Fraction(info["fps"]) != Fraction(str(fps))
            or manifest["expanded_frames"] != frames
            or not 2 <= len(holds) <= frames or len(holds) != info["frames"]
            or any(type(h) is not int or not 1 <= h <= 9 for h in holds)
            or sum(holds) != frames):
        raise ValueError("Raw MSR manifest geometry, FPS or hold map mismatch")
    # Memory map first; validate shape and dtype before allocating the expansion.
    rgb = np.load(path, mmap_mode="r", allow_pickle=False)
    if rgb.dtype != np.uint8 or rgb.shape != (len(holds), height, width, 3):
        raise ValueError("Raw MSR input tensor geometry or dtype mismatch")
    expanded = np.repeat(rgb, holds, axis=0)
    return expanded
