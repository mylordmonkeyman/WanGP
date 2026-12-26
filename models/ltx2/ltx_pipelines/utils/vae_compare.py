"""Opt-in LTX distilled VAE diagnostic over an identical, short latent slice.

No model loading or full-video direct decoding. This checks the decoder paths,
not temporal-context equivalence to the original full clip.
"""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

import numpy as np

AUDIT_DIR_ENV = "WAN2GP_LTX25_VAE_AUDIT_DIR"
AUDIT_LATENTS_ENV = "WAN2GP_LTX25_VAE_AUDIT_LATENTS"
GIB = 1 << 30


@dataclass(frozen=True)
class AuditPlan:
    start: int
    count: int
    width: int
    height: int
    frames: int
    min_free_gib: int


def audit_plan(shape, count=2):
    if len(shape) != 5 or shape[0] != 1 or min(shape) <= 0:
        raise ValueError("Expected one nonempty B,C,T,H,W video latent")
    if count not in (1, 2):
        raise ValueError("VAE audit supports only one or two latent frames")
    count = min(count, shape[2])
    h, w = shape[3] * 32, shape[4] * 32
    # Bound the direct decoder's workspace: 9 frames at 480p at most.
    if count == 2 and h * w > 832 * 480:
        raise ValueError("Two-latent audit limited to 832x480 pixel area; use one latent at higher resolution")
    if h * w > 1280 * 704:
        raise ValueError("VAE audit limited to 1280x704 pixel area")
    return AuditPlan((shape[2] - count) // 2, count, w, h,
                     (count - 1) * 8 + 1, 12 if count == 2 else 8)


def difference(a, b):
    if a.shape != b.shape:
        raise ValueError("Decoded shapes differ")
    delta = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(delta * delta))
    return {
        "mean_absolute_pixel_difference": float(np.mean(np.abs(delta))),
        "max_absolute_pixel_difference": float(np.max(np.abs(delta))),
        "psnr_db": 20 * math.log10(255 / math.sqrt(mse)) if mse else None,
        "identical_bytes": mse == 0,
    }


def capture(latent, environ=None):
    """Copy a bounded slice to CPU before the normal decoder consumes it."""
    env = os.environ if environ is None else environ
    target = env.get(AUDIT_DIR_ENV)
    if not target:
        return None
    try:
        plan = audit_plan(tuple(latent.shape), int(env.get(AUDIT_LATENTS_ENV, "2")))
        path = Path(target).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=False)
        clip = latent[:, :, plan.start:plan.start + plan.count].detach().to("cpu", copy=True)
        return path, plan, clip, latent.device
    except Exception as exc:
        print(f"[LTX25_VAE_AUDIT] capture skipped: {exc}")
        return None


def run(audit, decoder, configured_tiling, interrupt_check=None):
    """Compare after normal video decode; diagnostic errors are non-fatal."""
    if audit is None:
        return
    import torch
    from PIL import Image
    from ...ltx_core.model.video_vae.video_vae import decode_video_to_tensor
    from ...ltx_core.model.video_vae.tiling import TilingConfig

    path, plan, cpu_latent, device = audit
    report = {"latent_shape": list(cpu_latent.shape),
              "latent_dtype": str(cpu_latent.dtype),
              "latent_start": plan.start,
              "latent_count": plan.count,
              "nominal_original_frame_start": plan.start * 8,
              "width": plan.width, "height": plan.height, "frames": plan.frames,
              "note": "Both decoders restart temporal context on the same slice; not a pixel match to the full clip.",
              "configured_tiling": repr(configured_tiling)}
    results = {}
    latent = None
    output = None
    try:
        torch.save(cpu_latent, path / "latent.pt")
        if device.type != "cuda" or getattr(decoder, "is_diffusion_decoder", False) or getattr(decoder, "timestep_conditioning", False):
            raise ValueError("Audit requires the conventional CUDA LTX VAE without timestep conditioning")
        if interrupt_check is not None and interrupt_check():
            raise RuntimeError("Generation interrupted")
        # Preserve the ordinary output. Whole-frame streamed is a singleton
        # spatial tile; None selects the actual conventional full decode.
        with torch.cuda.device(device):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(device)
            report["free_gib_before"] = round(free / GIB, 3)
            report["min_free_gib_direct"] = plan.min_free_gib
            if free < plan.min_free_gib * GIB:
                raise RuntimeError(f"Only {free/GIB:.1f} GiB free; need {plan.min_free_gib} GiB for conservative audit guard")
            latent = cpu_latent.to(device)
            spatial = getattr(configured_tiling, "spatial_config", None)
            budget = getattr(spatial, "decode_tile_latents", None)
            area = int(cpu_latent.shape[3] * cpu_latent.shape[4])
            compare_configured = spatial is not None and (budget is None or budget < area)
            report["configured_spatial_budget_latents"] = budget
            report["spatial_area_latents"] = area
            report["configured_may_split_spatially"] = compare_configured
            modes = [("streamed", TilingConfig())]
            if compare_configured:
                modes.append(("configured", configured_tiling))
            modes.append(("direct", None))
            for name, config in modes:
                if interrupt_check is not None and interrupt_check():
                    raise RuntimeError("Generation interrupted")
                torch.cuda.synchronize()
                if name == "direct":
                    torch.cuda.empty_cache()
                    free, _ = torch.cuda.mem_get_info(device)
                    report["free_gib_before_direct"] = round(free / GIB, 3)
                    if free < plan.min_free_gib * GIB:
                        raise RuntimeError(f"Direct decode skipped: only {free/GIB:.1f} GiB free")
                start_time = time.monotonic()
                output = decode_video_to_tensor(
                    latent.clone(), decoder, config,
                    expected_frames=plan.frames, expected_height=plan.height,
                    expected_width=plan.width, interrupt_check=interrupt_check,
                )
                torch.cuda.synchronize()
                if output is None:
                    raise RuntimeError(f"{name} decoding returned no frames")
                array = output.numpy()
                if array.shape != (plan.frames, plan.height, plan.width, 3) or array.dtype != np.uint8:
                    raise ValueError(f"Unexpected {name} output {array.shape}, {array.dtype}")
                results[name] = array.copy()
                output = None
                report[f"{name}_seconds"] = round(time.monotonic() - start_time, 3)
                # Native PNGs avoid a second H.264 encode altering the comparison.
                for i, frame in enumerate(array):
                    Image.fromarray(frame, "RGB").save(path / f"{name}-{i:03d}.png")
                print(f"[LTX25_VAE_AUDIT] {name}: {report[f'{name}_seconds']} seconds")
            report["comparison"] = difference(results["streamed"], results["direct"])
            if "configured" in results:
                report["configured_vs_whole_stream"] = difference(results["configured"], results["streamed"])
            report["per_frame"] = [difference(a, b) for a, b in zip(results["streamed"], results["direct"])]
            report["status"] = "complete"
    except Exception as exc:
        report["status"] = "incomplete"
        report["error"] = str(exc)
        print(f"[LTX25_VAE_AUDIT] incomplete: {exc}")
    finally:
        output = None
        latent = None
        # The generation's already-decoded video remains untouched.
        if device.type == "cuda":
            torch.cuda.empty_cache()
        (path / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[LTX25_VAE_AUDIT] {report['status']}: {path}")
