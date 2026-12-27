#!/usr/bin/env python3
"""Experimental, independent motion-adaptive video regeneration harness.

Uses WanGP's existing LTX-2.5 Detail Refiner, not ComfyUI or GPL node code.
No changes to model inference. CPU-only preparation/recovery; GPU opt-in.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
METHOD = "ltx25_refine*1"
MAX_FRAMES = 241
MAX_PIXELS = 1280 * 768


def run_command(args, **kwargs):
    cmd = [str(x) for x in args]
    # Raw frame transport has no need for large encoder thread pools. In a
    # resident WanGP process FFmpeg's automatic CPU thread count can fail.
    if Path(cmd[0]).name == "ffmpeg" and cmd[-3:-1] == ["-f", "rawvideo"]:
        cmd[1:1] = ["-filter_threads", "1"]
        i = cmd.index("-i")
        cmd[i:i] = ["-threads:v", "2"]
        cmd[-1:-1] = ["-c:v", "rawvideo", "-threads:v", "1"]
    try:
        return subprocess.run(cmd, check=True, **kwargs)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        if stderr:
            print(f"[MSR subprocess stderr] {stderr.strip()}", file=sys.stderr, flush=True)
        raise


def probe(path, limit=MAX_FRAMES):
    info = json.loads(run_command(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams",
         "-of", "json", path], capture_output=True).stdout)
    videos = [x for x in info["streams"] if x["codec_type"] == "video"]
    if len(videos) != 1:
        raise ValueError("Expected exactly one video stream")
    v = videos[0]
    w, h = int(v["width"]), int(v["height"])
    n = int(v["nb_read_frames"])
    fps = Fraction(v["avg_frame_rate"])
    if fps <= 0 or fps != Fraction(v["r_frame_rate"]):
        raise ValueError("Only constant-frame-rate inputs are supported")
    if not (2 <= n <= limit and w > 0 and h > 0 and w % 2 == h % 2 == 0
            and w * h <= MAX_PIXELS):
        raise ValueError("Frame count or resolution exceeds experimental bounds")
    return dict(width=w, height=h, frames=n, fps=str(fps),
                audio_streams=sum(s["codec_type"] == "audio" for s in info["streams"]))


def decode(path, info):
    # Use source luma/chroma samples directly, avoiding repeated RGB conversion.
    data = run_command(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
                        "-an", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p",
                        "-f", "rawvideo", "-"], capture_output=True).stdout
    size = info["width"] * info["height"] * 3 // 2
    if len(data) != size * info["frames"]:
        raise ValueError("Decoded frame count differs from probe")
    return np.frombuffer(data, np.uint8).reshape(info["frames"], size)


def motion_scores(frames, w, h):
    # Independent RGB-video baseline: coarse luma changes, not latent jerk.
    # Spatial averaging suppresses codec noise. Score both sides of transitions.
    luma = frames[:, :w*h].reshape(-1, h, w)[:, ::8, ::8].astype(np.float32)
    diffs = np.abs(np.diff(luma, axis=0)).mean(axis=(1, 2))
    scores = np.zeros(len(frames), dtype=np.float32)
    scores[:-1] = diffs
    scores[1:] = np.maximum(scores[1:], diffs)
    return scores


def plan_holds(scores, mode="adaptive", quantile=0.75, cap=MAX_FRAMES):
    """Double motion-heavy 8-frame groups or all frames; maintain 8k+1 cadence."""
    n = len(scores)
    if n < 2 or mode not in ("adaptive", "uniform") or not 0 <= quantile <= 1:
        raise ValueError("Invalid motion plan")
    holds = np.ones(n, dtype=np.int64)
    # Rank temporal blocks using decoded-picture motion; don't expand static clips.
    blocks = [(i, min(i + 8, n)) for i in range(0, n, 8)]
    values = np.array([np.mean(scores[a:b]) for a, b in blocks])
    threshold = max(float(np.quantile(values, quantile)), 0.5)
    candidates = sorted(range(len(blocks)), key=lambda i: (-values[i], i))
    for i in candidates:
        a, b = blocks[i]
        if mode == "adaptive" and values[i] < threshold:
            continue
        proposed = int(holds.sum()) + b - a
        if 1 + 8 * ((proposed - 1 + 7) // 8) <= cap:
            holds[a:b] = 2
    length = int(holds.sum())
    legal = 1 + 8 * ((length - 1 + 7) // 8)
    if legal > cap:
        raise ValueError("Frame budget too small")
    holds[-1] += legal - length  # tail-only padding, removed on recovery
    return holds.tolist()


def recovery_indices(holds):
    if not holds or any(type(v) is not int or v < 1 for v in holds):
        raise ValueError("Invalid hold map")
    return np.cumsum([0] + holds[:-1], dtype=np.int64).tolist()


def encode(path, frames, indices, info, audio_source=None):
    cmd = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format",
           "yuv420p", "-video_size", f'{info["width"]}x{info["height"]}',
           "-framerate", info["fps"], "-i", "pipe:0"]
    if audio_source is not None:
        cmd += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a?",
                "-c:a", "copy"]
    else:
        cmd += ["-map", "0:v:0", "-an"]
    cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "0", "-pix_fmt",
            "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for i in indices:
                proc.stdin.write(frames[i].tobytes())
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg encoding failed")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def settings(source, seed):
    return dict(mode="edit_postprocessing", video_source=str(source),
                seed=seed, spatial_upsampling=METHOD, temporal_upsampling="",
                film_grain_intensity=0, postprocess_audio="", repeat_generation=1,
                spatial_postprocessing_parameters={
                    "refine_prompt": "sharp photographic detail, natural skin texture, clean edges, natural lighting"
                })


def prepare(source, job, mode, quantile, max_frames, seed):
    source = source.resolve(strict=True)
    info = probe(source, limit=121)
    frames = decode(source, info)
    scores = motion_scores(frames, info["width"], info["height"])
    holds = plan_holds(scores, mode, quantile, max_frames)
    if not any(v > 1 for v in holds[:-1]):
        raise ValueError("No meaningful dilation; try uniform mode or a moving clip")
    job.mkdir(parents=True, exist_ok=False)
    expanded = job / "expanded.mp4"
    undilated = job / "undilated.mp4"
    encode(expanded, frames, np.repeat(np.arange(info["frames"]), holds), info)
    encode(undilated, frames, range(info["frames"]), info)
    if probe(expanded)["frames"] != sum(holds):
        raise RuntimeError("Expanded frame count mismatch")
    manifest = dict(version=1, source=str(source), source_info=info, holds=holds,
                    expanded_frames=sum(holds), mode=mode, quantile=quantile,
                    scores=scores.tolist(), seed=seed)
    write_json(job / "manifest.json", manifest)
    for name, video in [("control", undilated), ("dilated", expanded)]:
        write_json(job / f"{name}.json", settings(video, seed))
    print(f"Prepared {info['frames']} -> {sum(holds)} frames in {job}", flush=True)
    return manifest


def recover(job, regenerated, output, control=False):
    manifest = json.loads((job / "manifest.json").read_text())
    info = manifest["source_info"]
    expected = info["frames"] if control else manifest["expanded_frames"]
    actual = probe(regenerated)
    if actual["frames"] != expected or any(actual[k] != info[k] for k in ("width", "height", "fps")):
        raise ValueError(f"Refiner output shape/time mismatch: {actual}; expected {expected} frames and {info}")
    indices = list(range(expected)) if control else recovery_indices(manifest["holds"])
    if len(indices) != info["frames"] or max(indices) >= expected:
        raise ValueError("Recovery would change original frame count")
    source = Path(manifest["source"])
    if probe(source, limit=121) != info:
        raise ValueError("Source video changed")
    encode(output, decode(regenerated, actual), indices, info, source)
    if probe(output, limit=121) != info:
        raise RuntimeError("Recovered output failed frame/audio validation")
    print(f"Recovered {info['frames']} frames, attached original audio: {output}", flush=True)


def isolated_config(config, job, rebuild):
    cfg = json.loads((config / "wgp_config.json").read_text())
    # Resolve roots against the WanGP repo, as WanGP itself runs there.
    cfg["checkpoints_paths"] = [str((REPO / p).resolve()) for p in cfg["checkpoints_paths"]]
    cfg["loras_root"] = str((REPO / cfg.get("loras_root", "loras")).resolve())
    cfg.update(enabled_plugins=[], preload_model_policy=[],
               transformer_quantization="int8", text_encoder_quantization="int8")
    nested = cfg.setdefault("spatial_upsamplers", {}).setdefault("ltx2", {})
    nested.update(refiner_window_size=49, window_overlap=17,
                  refiner_gentle=not rebuild, refiner_tiles_per_call=1)
    directory = job / "config"
    directory.mkdir()
    write_json(directory / "wgp_config.json", cfg)
    return directory


def execute(job, config, gpu, rebuild, skip_control):
    import os
    import re
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", gpu):
        raise ValueError("Use a full GPU UUID")
    gpu_name = run_command(["nvidia-smi", "-i", gpu, "--query-gpu=name",
                            "--format=csv,noheader"], capture_output=True, text=True).stdout
    if "V100" not in gpu_name:
        raise ValueError("This qualification harness is intended for a V100")
    active = run_command(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if active:
        raise RuntimeError("GPU is not idle")
    directory = isolated_config(config, job, rebuild)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               GRADIO_ANALYTICS_ENABLED="False")
    # Refiner uses the same qualified default fast kernels as normal generation.
    for key in ("WAN2GP_LTX25_VAE_AUDIT_DIR", "WAN2GP_LTX25_VAE_AUDIT_LATENTS"):
        env.pop(key, None)
    for name in (["dilated"] if skip_control else ["control", "dilated"]):
        out = job / f"{name}-render"
        out.mkdir()
        cmd = [sys.executable, "-u", "wgp.py", "--offline", "--config", str(directory),
               "--process", str(job / f"{name}.json"), "--output-dir", str(out),
               "--gpu", "cuda:0", "--attention", "sdpa", "--no-deepy-scheduler",
               "--no-prevent-power-throttling"]
        log = job / f"{name}.log"
        with log.open("w") as f, subprocess.Popen(cmd, cwd=REPO, env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, errors="replace") as proc:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                print(line, end="", flush=True)
            if proc.wait() != 0:
                raise RuntimeError(f"WanGP failed: {log}")
        videos = list(out.rglob("*.mp4"))
        if "Queue completed: 1/1" not in log.read_text(errors="replace") or len(videos) != 1:
            raise RuntimeError(f"Expected one successful render; inspect {log}")
        recover(job, videos[0], job / f"{name}-recovered.mp4", control=name == "control")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--job", type=Path, required=True)
    prep.add_argument("--mode", choices=["adaptive", "uniform"], default="adaptive")
    prep.add_argument("--quantile", type=float, default=0.75)
    prep.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    prep.add_argument("--seed", type=int, default=20261226)
    gpu = sub.add_parser("run")
    gpu.add_argument("--job", type=Path, required=True)
    gpu.add_argument("--config", type=Path, required=True)
    gpu.add_argument("--gpu-uuid", required=True)
    gpu.add_argument("--execute", action="store_true")
    gpu.add_argument("--rebuild", action="store_true", help="Use 8-step rather than 3-step gentle refinement")
    gpu.add_argument("--skip-control", action="store_true")
    rec = sub.add_parser("recover")
    rec.add_argument("--job", type=Path, required=True)
    rec.add_argument("--regenerated", type=Path, required=True)
    rec.add_argument("--output", type=Path, required=True)
    rec.add_argument("--control", action="store_true")
    a = p.parse_args()
    try:
        if a.action == "prepare":
            if not 9 <= a.max_frames <= MAX_FRAMES:
                raise ValueError("max-frames must be in [9, 241]")
            prepare(a.source, a.job.resolve(), a.mode, a.quantile, a.max_frames, a.seed)
        elif a.action == "run":
            if not a.execute:
                raise ValueError("GPU use requires explicit --execute on an idle server")
            execute(a.job.resolve(strict=True), a.config.resolve(strict=True), a.gpu_uuid, a.rebuild, a.skip_control)
        else:
            recover(a.job.resolve(strict=True), a.regenerated, a.output, a.control)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as e:
        p.exit(1, f"Motion de-smear stopped: {e}\n")


if __name__ == "__main__":
    main()
