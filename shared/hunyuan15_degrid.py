"""CPU-only Hunyuan 1.5 phase-lattice degrid, shared by diagnostic and runtime."""
import math
import os

import numpy as np
from scipy.ndimage import gaussian_filter

STRENGTH_ENV = "WAN2GP_HUNYUAN15_DEGRID_STRENGTH"


def resolve_strength(is_hunyuan15, lightx2v_native, environ=None):
    """Default on only for the qualified native FP16 LightX2V model."""
    if not is_hunyuan15:
        return 0.0
    environ = os.environ if environ is None else environ
    raw = environ.get(STRENGTH_ENV)
    if raw is None:
        return 1.0 if lightx2v_native else 0.0
    try:
        value = float(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{STRENGTH_ENV} must be a number in [0, 1]") from exc
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{STRENGTH_ENV} must be a number in [0, 1]")
    return value


class PhaseDegrid:
    """Estimate the complete local 8x8 phase template (all harmonics).

    Matches the standalone phase diagnostic. It can suppress real
    phase-coherent detail as well as grid texture.
    """
    def __init__(self, height, width, max_delta=16.0):
        self.height = height
        self.width = width
        self.max_delta = max_delta

    def estimate(self, luma):
        a = luma.astype(np.float32)
        hp = a - gaussian_filter(a, 3.0, mode="reflect")
        h, w = self.height, self.width
        hp = np.pad(hp, ((0, (-h) % 8), (0, (-w) % 8)), mode="reflect")
        ph, pw = hp.shape
        phases = hp.reshape(ph//8, 8, pw//8, 8)
        # Smooth spatially over neighboring 8x8 cells but never across
        # phase indices. Subtract the local phase-independent component.
        phase = gaussian_filter(phases, sigma=(1.5, 0, 1.5, 0), mode="reflect")
        phase -= phase.mean((1, 3), keepdims=True)
        return np.clip(phase.reshape(ph, pw)[:h, :w], -self.max_delta, self.max_delta)

    @staticmethod
    def apply(luma, correction, strength):
        return np.clip(np.rint(luma.astype(np.float32) - strength * correction),
                       0, 255).astype(np.uint8)


def apply_rgb_video(video, strength):
    """Modify decoded uint8 RGB (C,T,H,W) in place, one frame at a time.

    A common RGB offset adjusts luma without changing channel differences.
    Use BT.601 nominal limited-range luma to match the 480p YUV diagnostic.
    Bound the offset at gamut edges so saturation does not change hue.
    No separate full-video allocation or GPU work.
    """
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("degrid strength must be in [0, 1]")
    if strength == 0:
        return video
    if (video.dtype != np.uint8 or video.ndim != 4
            or video.shape[0] != 3 or min(video.shape[2:]) < 8):
        raise ValueError("Expected uint8 RGB video (3,T,H,W) at native size")
    if video.shape[1] <= 1:
        return video
    h, w = video.shape[2:]
    phase = PhaseDegrid(h, w)
    scale = np.float32(219.0 / 255.0)
    for index in range(video.shape[1]):
        frame = video[:, index]
        rgb = frame.astype(np.float32)
        luma = (rgb[0] * np.float32(0.299) + rgb[1] * np.float32(0.587)
                + rgb[2] * np.float32(0.114)) * scale + np.float32(16)
        offset = np.rint(phase.estimate(luma) * (strength / scale))
        offset = np.clip(offset, rgb.max(axis=0) - 255, rgb.min(axis=0))
        frame[:] = (rgb - offset[None]).astype(np.uint8)
    return video
