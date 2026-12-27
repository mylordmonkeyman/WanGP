"""Full-clip, overlapping window MSR test using the qualified low-noise path.

Each source window is independently 2x dilated (except its last frame);
the same seed and settings are reused, then the recovered windows are fused
in their overlaps. Original audio is remuxed; no model/UI changes.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np

from scripts import ltx25_motion_desmear as full
from scripts import ltx25_targeted_desmear as targeted
from scripts.ltx25_msr_test import MODEL, LORA


def plan_windows(n, size=45, overlap=7):
    if not (2 <= n <= 121 and 9 <= size <= 49 and 2 <= overlap < size // 2):
        raise ValueError("Invalid window geometry")
    if n <= size:
        return [(0, n)]
    count = 1 + math.ceil((n - size) / (size - overlap))
    size = math.ceil((n + (count-1)*overlap) / count)
    starts = [round(i * (n-size) / (count-1)) for i in range(count)]
    windows = [(start, start+size) for start in starts]
    if any(windows[i][1] - windows[i+1][0] < overlap for i in range(count-1)):
        raise ValueError("Insufficient overlap")
    if any(windows[i][1] > windows[i+2][0] for i in range(count-2)):
        raise ValueError("Triple overlap unsupported")
    return windows


def window_holds(n):
    # The last sample appears at the last output frame, with extra tail padding
    # only when necessary for LTX's 8n+1 frame count.
    holds = [2] * (n-1) + [1]
    holds[-1] += (1-sum(holds)) % 8
    if sum(holds) > 97:
        raise ValueError("Expanded window exceeds qualified bounds")
    return holds


def fuse_windows(n, windows, clips):
    """Blend only adjacent generated windows, no original frame ghosting."""
    if len(windows) != len(clips) or not windows or windows[0][0] != 0 or windows[-1][1] != n:
        raise ValueError("Incomplete full clip")
    result = np.empty((n, clips[0].shape[1]), np.uint8)
    covered = 0
    for (lo, hi), clip in zip(windows, clips):
        if not (0 <= lo <= covered < hi <= n) or clip.shape != (hi-lo, result.shape[1]):
            raise ValueError("Window geometry mismatch")
        overlap = covered-lo
        if overlap:
            # Incoming anchor has weight zero at the opening edge;
            # outgoing window has weight zero at the far overlap edge.
            w = (1-np.cos(np.linspace(0, np.pi, overlap, dtype=np.float32)))/2
            for k, weight in enumerate(w):
                result[lo+k] = np.rint(result[lo+k]*(1-weight)+clip[k]*weight).astype(np.uint8)
        result[covered:hi] = clip[overlap:]
        covered = hi
    if covered != n:
        raise ValueError("Incomplete fusion")
    return result


def prepare_window(path, frames, info, lo, hi):
    path.mkdir()
    local = frames[lo:hi]
    holds = window_holds(hi-lo)
    context = path / "context.mp4"
    expanded = path / "expanded.mp4"
    full.encode(context, local, range(len(local)), info)
    full.encode(expanded, local, np.repeat(np.arange(len(local)), holds), info)
    context_info = full.probe(context)
    e_info = full.probe(expanded)
    if e_info["frames"] != sum(holds):
        raise RuntimeError("Expanded frame count mismatch")
    full.write_json(path / "manifest.json", dict(
        source=str(context), source_info=context_info, holds=holds,
        expanded_frames=sum(holds), mode="msr_full", seed=20261226))
    full.run_command(["ffmpeg", "-v", "error", "-n", "-i", expanded,
                      "-frames:v", "1", path / "anchor.png"])
    return e_info


def run_window(path, settings, config, uuid):
    render = path / "render"
    render.mkdir()
    full.write_json(path / "settings.json", settings)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid,
               WAN2GP_LTX25_MSR_INIT_VIDEO=str(path / "expanded.mp4"))
    cmd = [sys.executable, "-u", "wgp.py", "--offline", "--config", str(config),
           "--process", str(path / "settings.json"), "--output-dir", str(render),
           "--gpu", "cuda:0", "--profile", "1", "--attention", "sdpa",
           "--no-prevent-power-throttling", "--no-deepy-scheduler"]
    with (path / "generation.log").open("w") as log:
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise RuntimeError(f"Generation failed: {path}")
    log = (path / "generation.log").read_text()
    if ("[LTX25_MSR_REGEN]" not in log or "Queue completed: 1/1" not in log
            or LORA not in log):
        raise RuntimeError(f"MSR run was not confirmed: {path}")
    videos = list(render.glob("*.mp4"))
    if len(videos) != 1:
        raise RuntimeError(f"Expected one render: {path}")
    recovered = path / "recovered.mp4"
    full.recover(path, videos[0], recovered)
    return full.decode(recovered, full.probe(recovered))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--baseline-job", type=Path, required=True)
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute or not a.gpu_uuid.startswith("GPU-"):
        p.error("GPU work requires --execute and GPU UUID")
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", a.gpu_uuid, "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
        text=True).strip().split(",")
    if "V100" not in gpu[0] or int(gpu[1]) > 512:
        p.error("Expected an idle Tesla V100")
    root = a.run_dir.resolve(strict=True)
    base = a.baseline_job.resolve(strict=True)
    meta = json.loads((base / "target.json").read_text())
    sources = list((root / "head2head/market/ltx25").glob("*.mp4"))
    if len(sources) != 1 or targeted.file_hash(sources[0]) != meta["sha256"]:
        p.error("Original source differs from baseline")
    source = sources[0]
    baseline_video = base / "msr-recovered.mp4"
    base_log = (base / "generation.log").read_text()
    settings = json.loads((base / "settings.json").read_text())
    if (settings.get("model_type") != MODEL or settings.get("seed") != 20261226
            or settings.get("activated_loras") != [LORA] or settings.get("loras_multipliers") != "1"
            or settings.get("guidance_phases") != 1
            or "[LTX25_MSR_REGEN]" not in base_log
            or "Queue completed: 1/1" not in base_log
            or not baseline_video.is_file()):
        p.error("Expected completed targeted dilated MSR baseline")
    info = full.probe(source, limit=121)
    if info != meta["source_info"] or full.probe(baseline_video) != info:
        p.error("Source/baseline geometry mismatch")
    if (info["width"] % 32 or info["height"] % 32
            or info["width"]*info["height"] > 832*480):
        p.error("Source exceeds MSR input bounds")
    cfg = json.loads((base / "config/wgp_config.json").read_text())
    if not (Path(cfg["loras_root"]) / "ltx2" / LORA).is_file():
        p.error("MSR LoRA missing from baseline config")
    cfg.update(enabled_plugins=[], preload_model_policy=[])
    frames = full.decode(source, info)
    windows = plan_windows(info["frames"])
    job = root / "head2head/market" / time.strftime("msr-full-%Y%m%d-%H%M%S")
    job.mkdir()
    config = job / "config"
    config.mkdir()
    full.write_json(config / "wgp_config.json", cfg)
    durations, clips = [], []
    t0 = time.monotonic()
    print(f"MSR full job: {job}; source windows: {windows}", flush=True)
    for i, (lo, hi) in enumerate(windows, 1):
        path = job / f"window-{i:02d}"
        t = time.monotonic()
        e_info = prepare_window(path, frames, info, lo, hi)
        opts = dict(settings, image_start=str(path / "anchor.png"),
                    video_length=e_info["frames"], output_filename="")
        print(f"Window {i}/{len(windows)} [{lo},{hi}): {e_info['frames']} render frames", flush=True)
        clips.append(run_window(path, opts, config, a.gpu_uuid))
        durations.append(time.monotonic()-t)
        print(f"Window {i} complete in {durations[-1]:.1f}s", flush=True)
    fused = fuse_windows(info["frames"], windows, clips)
    result = job / "msr-full.mp4"
    full.encode(result, fused, range(info["frames"]), info, source)
    if full.probe(result, limit=121) != info:
        raise RuntimeError("Full clip frame/audio validation failed")
    shutil.copy2(source, job / "original.mp4")
    shutil.copy2(baseline_video, job / "msr-targeted.mp4")
    shutil.copy2(base / "generation.log", job / "targeted.log")
    full.write_json(job / "benchmark.json", dict(windows=windows,
        expanded_frames=[sum(window_holds(hi-lo)) for lo, hi in windows],
        window_wall_seconds=durations, total_wall_seconds=time.monotonic()-t0,
        source_info=info, source_sha256=meta["sha256"]))
    with zipfile.ZipFile(job / "msr-full-comparison.zip", "w", zipfile.ZIP_STORED) as archive:
        for name in ("original.mp4", "msr-targeted.mp4", "msr-full.mp4", "benchmark.json", "targeted.log"):
            archive.write(job / name, name)
        for path in sorted(job.glob("window-*")):
            for name in ("generation.log", "settings.json", "manifest.json"):
                archive.write(path / name, f"{path.name}/{name}")
    print((job / "benchmark.json").read_text(), flush=True)
    print("Comparison ZIP:", job / "msr-full-comparison.zip", flush=True)


if __name__ == "__main__":
    main()
