"""Hunyuan 1.5 VAE image reconstruction diagnostic, no transformer inference.

Decode the posterior mode of a clean still using the conventional, untiled
encoder and decoder. The reference PNG is the actual resized input. This is
an autoencoder test: no diffusion latent scaling/shift or random sampling.
"""
import argparse
import json
import math
from pathlib import Path
import time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--vae-config", type=Path, required=True)
    p.add_argument("--vae-weights", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--vae-dtype", choices=("fp16", "fp32"), default="fp16")
    return p.parse_args()


def main():
    args = parse_args()
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from accelerate import init_empty_weights
    from mmgp import offload
    from models.hyvideo.vae.hunyuanvideo_15_vae import AutoencoderKLConv3D
    from shared.image_vae.output import float_to_video_bytes

    for p in (args.image, args.vae_config, args.vae_weights):
        if not p.is_file():
            raise SystemExit(f"Missing input: {p}")
    if args.output_dir.exists():
        raise SystemExit(f"Output directory already exists: {args.output_dir}")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (7, 0):
        raise SystemExit("Expose only the idle V100 via CUDA_VISIBLE_DEVICES")
    free, _ = torch.cuda.mem_get_info(0)
    if free < 24 * 2**30:
        raise SystemExit(f"Need at least 24 GiB free; free={free / 2**30:.1f} GiB")
    config = json.loads(args.vae_config.read_text())
    stride = config["ffactor_spatial"]
    if not (0 < args.width <= 832 and 0 < args.height <= 480
            and args.width % stride == args.height % stride == 0):
        raise SystemExit(f"Use dimensions up to 832x480, divisible by spatial stride {stride}")

    with Image.open(args.image) as original:
        reference = ImageOps.fit(ImageOps.exif_transpose(original).convert("RGB"),
                                 (args.width, args.height), method=Image.Resampling.LANCZOS)
    pixels = np.array(reference)
    dtype = torch.float32 if args.vae_dtype == "fp32" else torch.float16
    # WanGP's VAE expects B,C,T,H,W in [-1,1].
    x = (torch.from_numpy(pixels).float().permute(2, 0, 1) / 127.5 - 1)
    x = x[None, :, None].to(device="cuda:0", dtype=dtype).contiguous()

    with init_empty_weights():
        vae = AutoencoderKLConv3D(**config)
    offload.load_model_data(vae, str(args.vae_weights), writable_tensors=False, default_dtype=None)
    vae = vae.eval().requires_grad_(False).to(device="cuda:0", dtype=dtype)
    vae._model_dtype = dtype
    vae.disable_tiling()
    print(f"Source: {args.image.resolve()} size={reference.size} dtype={dtype}")

    def timed(name, fn):
        torch.cuda.reset_peak_memory_stats(0)
        start = time.monotonic()
        y = fn()
        torch.cuda.synchronize()
        if not torch.isfinite(y).all().item():
            raise RuntimeError(f"{name}: NaN/Inf")
        print(f"{name}: {time.monotonic()-start:.2f}s "
              f"peak allocated={torch.cuda.max_memory_allocated(0)/2**30:.2f} GiB "
              f"shape={tuple(y.shape)}")
        return y

    with torch.inference_mode():
        # Posterior mode is deterministic. The VAE's raw posterior is exactly
        # the domain the decoder consumes, so no scaling_factor/shift_factor.
        z = timed("encode", lambda: vae.encode(x).latent_dist.mode())
        if tuple(z.shape) != (1, config["latent_channels"], 1,
                             args.height // stride, args.width // stride):
            raise RuntimeError(f"Unexpected latent shape: {tuple(z.shape)}")
        torch.cuda.empty_cache()
        y = timed("decode", lambda: vae.decoder(z))
        if y.shape != x.shape:
            raise RuntimeError(f"Unexpected reconstruction shape: {tuple(y.shape)}")
        reconstructed = float_to_video_bytes(y)[0, :, 0].permute(1, 2, 0).contiguous().cpu().numpy()

    residual = reconstructed.astype(np.float32) - pixels.astype(np.float32)
    absolute = np.abs(residual)
    mse = float(np.mean(residual ** 2))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    reference.save(args.output_dir / "reference.png")
    Image.fromarray(reconstructed).save(args.output_dir / "reconstructed.png")
    Image.fromarray(np.clip(absolute * 4, 0, 255).astype(np.uint8)).save(args.output_dir / "difference-x4.png")
    stats = {
        "source": str(args.image.resolve()),
        "resolution": [args.width, args.height],
        "vae_dtype": args.vae_dtype,
        "spatial_stride": stride,
        "mean_absolute_pixel_difference": float(absolute.mean()),
        "psnr_db": 10 * math.log10(255 ** 2 / mse) if mse else None,
        "identical_bytes": mse == 0,
    }
    (args.output_dir / "roundtrip.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
