"""Compare Hunyuan 1.5 VAE decoder paths on a saved, *unscaled* WanGP latent.

Only the first latent frame is decoded, with identical FP16 or FP32 VAE weights and
input for both paths. No transformer/text encoder or model downloads.
Run from the WanGP checkout with python -m scripts.hunyuan15_vae_compare.
"""
import argparse
import json
import math
from pathlib import Path
import time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latent", type=Path, required=True)
    p.add_argument("--vae-config", type=Path, required=True)
    p.add_argument("--vae-weights", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--vae-dtype", choices=("fp16", "fp32"), default="fp16",
                   help="VAE weight and activation precision (default: WanGP FP16)")
    p.add_argument("--expected-shape", type=int, nargs=5, required=True,
                   metavar=("B", "C", "T", "H", "W"))
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    from PIL import Image
    from accelerate import init_empty_weights
    from mmgp import offload
    from models.hyvideo.vae.hunyuanvideo_15_vae import AutoencoderKLConv3D
    from shared.image_vae.output import float_to_video_bytes

    for p in (args.latent, args.vae_config, args.vae_weights):
        if not p.is_file():
            raise SystemExit(f"Missing input: {p}")
    if args.output_dir.exists():
        raise SystemExit(f"Output directory already exists: {args.output_dir}")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (7, 0):
        raise SystemExit("Expose only the idle V100 via CUDA_VISIBLE_DEVICES")
    free, total = torch.cuda.mem_get_info(0)
    if free < 24 * 2**30:
        raise SystemExit(f"Need at least 24 GiB free for the untiled diagnostic; free={free / 2**30:.1f} GiB")

    # WanGP saves latent.pt before applying the VAE scale/shift. Accept only a
    # tensor of the expected shape; never unpickle arbitrary Python objects.
    latent = torch.load(args.latent, map_location="cpu", weights_only=True)
    if not isinstance(latent, torch.Tensor) or tuple(latent.shape) != tuple(args.expected_shape):
        raise SystemExit(f"Unexpected latent shape: {getattr(latent, 'shape', None)}; expected {args.expected_shape}")
    config = json.loads(args.vae_config.read_text())
    if latent.shape[0] != 1 or latent.shape[1] != config["latent_channels"] or not latent.is_floating_point():
        raise SystemExit(f"Expected one video with {config['latent_channels']} floating latent channels")
    if not torch.isfinite(latent).all().item():
        raise SystemExit("Saved latent contains NaN/Inf")
    print(f"Latent: {args.latent.resolve()} shape={tuple(latent.shape)} dtype={latent.dtype}")
    print(f"Latent modified: {time.ctime(args.latent.stat().st_mtime)}")
    print(f"GPU: {torch.cuda.get_device_name(0)} free={free / 2**30:.1f} GiB")

    with init_empty_weights():
        vae = AutoencoderKLConv3D(**config)
    offload.load_model_data(vae, str(args.vae_weights), writable_tensors=False, default_dtype=None)
    dtype = torch.float32 if args.vae_dtype == "fp32" else torch.float16
    vae = vae.eval().requires_grad_(False).to(device="cuda:0", dtype=dtype)
    vae._model_dtype = dtype
    if not vae.config.scaling_factor:
        raise SystemExit("Missing VAE scaling factor")
    # Match the generation pipeline's scale/shift arithmetic before the
    # VAE input conversion; make each branch receive the exact same tensor.
    z = latent[:, :, :1] / vae.config.scaling_factor
    if vae.config.shift_factor:
        z = z + vae.config.shift_factor
    z = z.to(device="cuda:0", dtype=dtype).contiguous()
    del latent
    tile = max(z.shape[-2:])
    print(f"VAE input: {tuple(z.shape)} dtype={z.dtype}; streamed tile={tile} latent pixels (whole frame)")

    def decode(name, fn):
        torch.cuda.reset_peak_memory_stats(0)
        start = time.monotonic()
        result = fn().detach().float().cpu()
        torch.cuda.synchronize()
        print(f"{name}: {time.monotonic() - start:.2f}s, "
              f"peak allocated={torch.cuda.max_memory_allocated(0) / 2**30:.2f} GiB")
        if result.ndim != 5 or result.shape[:3] != (1, 3, 1):
            raise RuntimeError(f"{name}: unexpected result shape {tuple(result.shape)}")
        if not torch.isfinite(result).all().item():
            raise RuntimeError(f"{name}: decoded NaN/Inf")
        return result

    with torch.inference_mode():
        streamed = decode("streamed", lambda: vae.streamed_decode(z.clone(), tile, 1, to_ram=torch.Tensor.float))
        torch.cuda.empty_cache()
        direct = decode("direct", lambda: vae.decoder(z.clone()))

    # Use the same byte conversion as WanGP's actual video pipeline for both.
    def rgb(x):
        return float_to_video_bytes(x)[0, :, 0].permute(1, 2, 0).contiguous().numpy()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    a, b = rgb(streamed), rgb(direct)
    Image.fromarray(a).save(args.output_dir / "streamed.png")
    Image.fromarray(b).save(args.output_dir / "direct.png")
    byte_diff = (torch.from_numpy(a).float() - torch.from_numpy(b).float()).abs()
    Image.fromarray((byte_diff * 8).clamp(0, 255).byte().numpy()).save(args.output_dir / "difference-x8.png")
    mse = float(byte_diff.square().mean())
    stats = {
        "latent": str(args.latent.resolve()),
        "shape": list(args.expected_shape),
        "latent_index": 0,
        "vae_dtype": args.vae_dtype,
        "stream_tile": int(tile),
        "mean_absolute_pixel_difference": float(byte_diff.mean()),
        "max_absolute_pixel_difference": float(byte_diff.max()),
        "psnr_db": 10 * math.log10(255**2 / mse) if mse else None,
        "identical_bytes": mse == 0,
    }
    (args.output_dir / "comparison.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
