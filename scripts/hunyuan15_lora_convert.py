#!/usr/bin/env python3
"""Strict Comfy-Org Hunyuan Video 1.5 LightX2V LoRA -> WanGP layout converter.

Source: Comfy-Org 480p T2V rank-32 adapter with lora_{up,down}, .diff_b,
and .diff tensors. Destination uses real WanGP module names. Comfy's fused
image/text QKV low-rank update is split along its *output* dimension:
  B_q,B_k,B_v = B.chunk(3, dim=0); A is copied for each branch.
Bias differences are split by the same output axis. Refiner self_attn_qkv
remains fused and is renamed only. This preserves the full low-rank update.

The transformer source stays unchanged; this converter never edits base weights
or patches WanGP's loader. Fail-closed against the *actual* FP16 base
checkpoint's key+shape inventory. Conversion is CPU-only, offline.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import importlib.util
import math
import os
import tempfile
from pathlib import Path
import re
import sys

# Keep metadata planning usable on machines without Torch/MMGP.
_spec = importlib.util.spec_from_file_location("hunyuan_checkpoint_formats",
    Path(__file__).resolve().parents[1] / "models/hyvideo/checkpoint_formats.py")
_fmt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fmt)
normalize, read_header, expand_metadata = _fmt.normalize, _fmt.read_header, _fmt.expand_metadata

SUFFIXES = (
    ".lora_down.weight", ".lora_up.weight",
    ".lora_A.weight", ".lora_B.weight",
    ".diff_b", ".diff", ".alpha",
)
SPLIT_SUFFIXES = (".lora_up.weight", ".lora_B.weight", ".diff_b", ".diff")
SOURCE_SHA256 = "8fef6f9b9f2f6aa5259166e78b10a022485391dababc6a8c68585fddd31d5d62"


def decode_lora_key(name):
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            return name[:-len(suffix)], suffix
    raise ValueError(f"Unexpected input adapter tensor: {name}")


def target_modules(module):
    """Return canonical WanGP module names, in Q,K,V order where fused."""
    fused = re.fullmatch(r"(double_blocks\.\d+\.(?:img|txt)_attn)[._]qkv", module)
    if fused:
        return tuple(fused[1] + "_" + part for part in "qkv")
    # Comfy exports timestep embedding MLPs as in_layer/out_layer; WanGP
    # TimestepEmbedder uses mlp.0/mlp.2. Vector MLPEmbedder does not.
    for stem in ("time_in", "time_r_in", "guidance_in", "txt_in.t_embedder"):
        if module == stem + ".in_layer":
            return (stem + ".mlp.0",)
        if module == stem + ".out_layer":
            return (stem + ".mlp.2",)
    # The refiner context embedding uses TextProjection.linear_1/linear_2.
    for part, target in (("in_layer", "linear_1"), ("out_layer", "linear_2")):
        if module == "txt_in.c_embedder." + part:
            return ("txt_in.c_embedder." + target,)
    result = module
    for stem in ("img_attn", "txt_attn", "self_attn"):
        result = result.replace("." + stem + ".qkv", "." + stem + "_qkv")
        result = result.replace("." + stem + ".proj", "." + stem + "_proj")
    for stem in ("img_mlp", "txt_mlp", "mlp"):
        result = result.replace("." + stem + ".0", "." + stem + ".fc1")
        result = result.replace("." + stem + ".2", "." + stem + ".fc2")
    for stem in ("img_mod", "txt_mod"):
        result = result.replace("." + stem + ".lin", "." + stem + ".linear")
    return (result,)


def plan(source, reference):
    """Build a complete checked per-tensor transformation plan, no torch needed."""
    source = normalize(source)
    reference = normalize(reference)
    output_shapes = {}
    mapping = {}
    source_modules = defaultdict(set)
    dest_modules = defaultdict(set)
    splits = 0

    for name, item in sorted(source.items()):
        module, suffix = decode_lora_key(name)
        targets = target_modules(module)
        is_split = len(targets) == 3
        if is_split:
            splits += 1
        shape = tuple(item["shape"])
        if item["dtype"] not in ("F16", "BF16", "F32") and not (suffix == ".alpha" and item["dtype"] == "F64"):
            raise ValueError(f"Unsupported LoRA storage dtype: {name} {item['dtype']}")
        if any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError(f"Invalid LoRA tensor shape: {name} {shape}")
        if is_split and suffix in SPLIT_SUFFIXES:
            if not shape or shape[0] % 3:
                raise ValueError(f"QKV tensor cannot split 3 ways: {name} {shape}")
            output_shape = (shape[0] // 3, *shape[1:])
        else:
            output_shape = shape
        output_keys = []
        for target in targets:
            key = target + suffix
            if key in output_shapes:
                raise ValueError(f"Collision after LoRA mapping: {name} -> {key}")
            weight = reference.get(target + ".weight")
            bias = reference.get(target + ".bias")
            if weight is None:
                raise ValueError(f"Missing target module '{target}' for {name}")
            w_shape = tuple(weight["shape"])
            if suffix in (".lora_down.weight", ".lora_A.weight"):
                if len(output_shape) != 2 or len(w_shape) != 2 or output_shape[1] != w_shape[1]:
                    raise ValueError(f"LoRA down shape mismatch {name}: {output_shape}, model {w_shape}")
            elif suffix in (".lora_up.weight", ".lora_B.weight"):
                if len(output_shape) != 2 or len(w_shape) != 2 or output_shape[0] != w_shape[0]:
                    raise ValueError(f"LoRA up shape mismatch {name}: {output_shape}, model {w_shape}")
            elif suffix == ".diff_b":
                if bias is None or output_shape != tuple(bias["shape"]):
                    raise ValueError(f"Bias delta mismatch {name}: {output_shape}, model {bias}")
            elif suffix == ".diff":
                if output_shape != w_shape:
                    raise ValueError(f"Full weight delta mismatch {name}: {output_shape}, model {w_shape}")
            elif suffix == ".alpha":
                if shape not in ((), (1,)):
                    raise ValueError(f"Invalid LoRA alpha shape {name}: {shape}")
            else:
                raise ValueError(f"Unrecognized LoRA suffix {suffix}")
            output_shapes[key] = output_shape
            output_keys.append(key)
            dest_modules[target].add(suffix)
        source_modules[module].add(suffix)
        mapping[name] = (tuple(output_keys), suffix)

    # Reject incomplete low-rank pairs, and reject a delta-only model with
    # misleading rank-32 names. Some modules legitimately contain only .diff.
    down = {".lora_down.weight", ".lora_A.weight"}
    up = {".lora_up.weight", ".lora_B.weight"}
    paired = 0
    for module, suffixes in dest_modules.items():
        a, b = suffixes & down, suffixes & up
        if bool(a) != bool(b):
            raise ValueError(f"Incomplete LoRA pair on {module}: {sorted(suffixes)}")
        if len(a) > 1 or len(b) > 1:
            raise ValueError(f"Ambiguous LoRA pair on {module}")
        if ".alpha" in suffixes and not a:
            raise ValueError(f"Alpha without low-rank pair on {module}")
        if a:
            a_suffix, b_suffix = next(iter(a)), next(iter(b))
            if (a_suffix, b_suffix) not in ((".lora_down.weight", ".lora_up.weight"),
                                           (".lora_A.weight", ".lora_B.weight")):
                raise ValueError(f"Mixed LoRA naming scheme on {module}")
            if output_shapes[module+a_suffix][0] != output_shapes[module+b_suffix][1]:
                raise ValueError(f"LoRA rank mismatch on {module}")
            if ".diff" in suffixes:
                raise ValueError(f"Ambiguous full and ranked update on {module}")
            paired += 1
    if not paired or not splits:
        raise ValueError(f"Expected ranked and fused-QKV tensors, got pairs={paired} splits={splits}")
    return mapping, output_shapes, {
        "input_tensors": len(source),
        "output_tensors": len(output_shapes),
        "input_modules": len(source_modules),
        "output_modules": len(dest_modules),
        "qkv_input_tensors_split": splits,
        "paired_modules": paired,
        "input_dtypes": dict(sorted(Counter(x["dtype"] for x in source.values()).items())),
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as fd:
        for block in iter(lambda: fd.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def native_reference(base_path):
    raw = read_header(base_path, native_fp16=True)
    ref = expand_metadata(raw)
    qkv_count = (len(ref) - len(raw)) // 2
    if tuple(ref.get("img_in.proj.weight", {}).get("shape", ())) != (2048, 65, 1, 1, 1):
        raise ValueError("Expected native Hunyuan 1.5 T2V/I2V input projection, not an upsampler or other model")
    # 1.5 T2V/I2V intentionally have no MeanFlow time_r_in module.
    extras = set(ref) & _fmt.TIME_R
    if extras:
        if extras != _fmt.TIME_R or any(
            ref.get(k.replace("time_r_in.", "time_in."), {}).get("shape") != ref[k]["shape"]
            for k in extras
        ):
            raise ValueError("Unexpected MeanFlow tensors in native base checkpoint")
        ref = {k: v for k,v in ref.items() if k not in extras}
    return ref, qkv_count


def validated_alpha(metadata):
    if "alpha" not in metadata:
        return {}
    alpha = metadata["alpha"]
    try:
        parsed = float(alpha)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid LoRA header alpha") from exc
    if not math.isfinite(parsed):
        raise ValueError("Nonfinite LoRA header alpha")
    return {"alpha": str(alpha)}


def output_metadata(source_metadata, digest, fp16):
    if any(key in source_metadata for key in ("quantization_map", "tied_weights_map", "lora_rows")):
        raise ValueError("Unsupported quantized, tied, or row-specific LoRA metadata")
    return {
        **validated_alpha(source_metadata),
        "format": "WanGP-Hunyuan15-LoRA",
        "source_sha256": digest,
        "conversion": "Comfy modules renamed; image/text QKV B and bias split, A replicated",
        "storage": "FP16 (non-alpha tensors)" if fp16 else "original tensor dtypes",
    }


def transform(source, mapping, out_shapes, *, fp16=False, torch_api):
    output = {}
    rounded = 0
    for name, (dest_keys, suffix) in mapping.items():
        data = source[name]
        if not torch_api.isfinite(data).all().item():
            raise ValueError(f"Nonfinite source LoRA tensor: {name}")
        if fp16 and suffix != ".alpha":
            narrowed = data.to(torch_api.float16)
            if (not torch_api.isfinite(narrowed).all().item()
                    or ((data != 0) & (narrowed == 0)).any().item()):
                raise ValueError(f"Unsafe FP16 cast (overflow or nonzero-to-zero): {name}")
            rounded += int((narrowed.to(data.dtype) != data).sum().item())
            data = narrowed
        if len(dest_keys) == 3 and suffix in SPLIT_SUFFIXES:
            tensors = tuple(piece.clone().contiguous() for piece in data.chunk(3, dim=0))
        elif len(dest_keys) == 3:
            tensors = tuple(data.clone().contiguous() for _ in dest_keys)
        else:
            tensors = (data.contiguous(),)
        for key, tensor in zip(dest_keys, tensors):
            if tuple(tensor.shape) != out_shapes[key]:
                raise ValueError(f"Tensor shape mismatch after conversion: {key}")
            output[key] = tensor
    return output, rounded


def convert(source_path, base_path, destination, report_path=None, *, require_source_sha=True, fp16=False):
    source_path, base_path, destination = map(Path, (source_path, base_path, destination))
    if destination.suffix != ".safetensors":
        raise ValueError("Destination must end in .safetensors")
    requested_paths = [source_path, base_path, destination]
    if report_path is not None:
        report_path = Path(report_path)
        requested_paths.append(report_path)
    if len({p.resolve() for p in requested_paths}) != len(requested_paths):
        raise ValueError("Input, adapter output and report paths must be distinct")
    if destination.exists() or (report_path is not None and report_path.exists()):
        raise FileExistsError("Will not overwrite an existing adapter or report")
    digest = sha256_file(source_path)
    if require_source_sha and digest != SOURCE_SHA256:
        raise ValueError(f"Unexpected Comfy-Org source SHA256: {digest}")
    raw, metadata = read_header(source_path, return_metadata=True)
    source_header = normalize(raw)
    ref, qkv = native_reference(base_path)
    mapping, out_shapes, stats = plan(source_header, ref)
    out_metadata = output_metadata(metadata, digest, fp16)
    stats.update(reference_keys=len(ref), reference_fused_qkv=qkv, source=str(source_path),
                 base=str(base_path), target=str(destination), source_sha256=digest,
                 pinned_source_match=digest == SOURCE_SHA256, fp16_storage=fp16,
                 header_alpha=out_metadata.get("alpha"))
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    source = normalize(load_file(str(source_path), device="cpu"))
    if set(source) != set(mapping) or any(tuple(t.shape) != tuple(source_header[k]["shape"]) for k,t in source.items()):
        raise ValueError("Source bytes and inspected source header disagree")
    if sha256_file(source_path) != digest:
        raise ValueError("Source was modified during conversion")
    output, rounded = transform(source, mapping, out_shapes, fp16=fp16, torch_api=torch)
    stats["rounded_values_before_replication"] = rounded
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Save and completely verify a temporary artifact before publishing;
    # atomic exclusive publication never replaces an existing adapter.
    fd, temp_name = tempfile.mkstemp(prefix=".hunyuan-lora-", suffix=".safetensors", dir=destination.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        save_file(output, str(temp), metadata=out_metadata)
        result_header, result_metadata = read_header(temp, return_metadata=True)
        if set(result_header) != set(out_shapes) or result_metadata != out_metadata:
            raise ValueError("Saved adapter tensor inventory or metadata differs")
        with safe_open(str(temp), framework="pt", device="cpu") as saved:
            for key, expected in output.items():
                actual = saved.get_tensor(key)
                if (tuple(result_header[key]["shape"]) != out_shapes[key]
                        or actual.dtype != expected.dtype or not torch.equal(actual, expected)):
                    raise ValueError(f"Saved output differs: {key}")
        stats["destination_bytes"] = temp.stat().st_size
        stats["destination_sha256"] = sha256_file(temp)
        os.link(temp, destination)  # atomic, no clobber; temp name unlinked below
    finally:
        temp.unlink(missing_ok=True)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("x", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2)
            handle.write("\n")
    print("HUNYUAN15_LORA_CONVERSION_PASS " + json.dumps(stats, sort_keys=True), flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--fp16", action="store_true", help="Optionally store non-alpha tensors as FP16; reject overflow/zeroing")
    parser.add_argument("--allow-unverified-source", action="store_true", help="Explicitly allow a different adapter SHA256; all layout checks still apply")
    args = parser.parse_args()
    convert(args.source, args.base, args.destination, args.report,
            require_source_sha=not args.allow_unverified_source, fp16=args.fp16)


if __name__ == "__main__":
    main()
