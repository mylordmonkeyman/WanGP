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
from shared.utils.ltx25_msr_queue import file_anchor_digest
from PIL import Image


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


def adaptive_holds(scores, budget=73, block=4):
    """Double the most motion-heavy local blocks; legal LTX grid, no held tail motion.

    The final sample is not intentionally doubled. Any mandatory 8n+1
    grid padding is added at the tail and discarded on recovery.
    """
    scores = np.asarray(scores, dtype=np.float32)
    n = len(scores)
    if (scores.ndim != 1 or not np.isfinite(scores).all()
            or (scores < 0).any() or not 2 <= n <= 49
            or budget not in (65, 73, 81) or block != 4):
        raise ValueError("Invalid adaptive dilation scores or frame budget")
    # If the source is shorter, never add more than uniform dilation.
    uniform = window_holds(n)
    if sum(uniform) <= budget:
        return uniform
    holds = [1] * n
    blocks = [(lo, min(lo+block, n-1)) for lo in range(0, n-1, block)]
    ranked = sorted(blocks, key=lambda ab: (-float(scores[ab[0]:ab[1]].mean()), ab[0]))
    remaining = min(budget-n, n-1)
    for lo, hi in ranked:
        if remaining <= 0:
            break
        if float(scores[lo:hi].mean()) < 0.5:
            continue  # no need to dilate an essentially static block
        take = min(hi-lo, remaining)
        if take < hi-lo:
            lo = max(range(lo, hi-take+1), key=lambda i: float(scores[i:i+take].mean()))
        holds[lo:lo+take] = [2]*take
        remaining -= take
    holds[-1] += (1-sum(holds)) % 8
    if sum(holds) > budget:
        raise ValueError("Adaptive frame budget exceeded")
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


def prepare_window_raw(path, frames, info, lo, hi, holds=None, scores=None):
    """Convert the original YUV once and store only distinct RGB source frames."""
    path.mkdir()
    local = frames[lo:hi]
    n = hi-lo
    holds = window_holds(n) if holds is None else holds
    if (len(holds) != n or any(type(h) is not int or not 1 <= h <= 9 for h in holds)
            or not 9 <= sum(holds) <= 97 or (sum(holds)-1) % 8):
        raise ValueError("Invalid raw hold map")
    raw = full.run_command(["ffmpeg", "-v", "error", "-f", "rawvideo",
                            "-pixel_format", "yuv420p", "-video_size",
                            f"{info['width']}x{info['height']}", "-framerate", info["fps"],
                            "-i", "pipe:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
                           input=local.tobytes(), capture_output=True).stdout
    if len(raw) != n*info["width"]*info["height"]*3:
        raise ValueError("Raw MSR RGB conversion length mismatch")
    rgb = np.frombuffer(raw, np.uint8).reshape(n, info["height"], info["width"], 3)
    np.save(path / "source-rgb.npy", rgb, allow_pickle=False)
    Image.fromarray(rgb[0]).save(path / "anchor.png")
    source_info = dict(info, frames=n, audio_streams=0)
    full.write_json(path / "manifest.json", dict(
        source_info=source_info, holds=holds, expanded_frames=sum(holds),
        mode="msr_full_raw", seed=20261226, source_bounds=[lo, hi],
        motion_scores=None if scores is None else scores.tolist()))
    return dict(source_info, frames=sum(holds))


def recover_raw(path, rendered):
    """Return recovered YUV frames directly, avoiding lossless re-encode/decode."""
    manifest = json.loads((path / "manifest.json").read_text())
    info = manifest["source_info"]
    actual = full.probe(rendered)
    if (actual["frames"] != manifest["expanded_frames"]
            or any(actual[k] != info[k] for k in ("width", "height", "fps"))):
        raise ValueError("Raw MSR render geometry mismatch")
    indices = full.recovery_indices(manifest["holds"])
    if len(indices) != info["frames"] or max(indices) >= actual["frames"]:
        raise ValueError("Raw MSR recovery indices mismatch")
    return full.decode(rendered, actual)[indices]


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


def run_batch(job, paths, options, config, uuid, raw=False):
    """One offline process, exact anchor-to-input routing, unique output names."""
    anchors = {}
    for path, opts in zip(paths, options):
        digest = file_anchor_digest(path / "anchor.png")
        if digest in anchors:
            raise ValueError("Identical window anchors are ambiguous in this batch experiment")
        source_name = "source-rgb.npy" if raw else "expanded.mp4"
        anchors[digest] = str((path / source_name).relative_to(job))
        opts["output_filename"] = f"msr-{path.name}"
        full.write_json(path / "settings.json", opts)
    full.write_json(job / "anchor-manifest.json", dict(version=1, anchors=anchors))
    full.write_json(job / "queue.json", options)
    render = job / "render"
    render.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid,
               WAN2GP_LTX25_MSR_QUEUE_MANIFEST=str(job / "anchor-manifest.json"))
    env.pop("WAN2GP_LTX25_MSR_INIT_VIDEO", None)
    cmd = [sys.executable, "-u", "wgp.py", "--offline", "--config", str(config),
           "--process", str(job / "queue.json"), "--output-dir", str(render),
           "--gpu", "cuda:0", "--profile", "1", "--attention", "sdpa",
           "--no-prevent-power-throttling", "--no-deepy-scheduler"]
    t = time.monotonic()
    with (job / "batch.log").open("w") as log:
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise RuntimeError("Batched MSR generation failed")
    queue_seconds = time.monotonic()-t
    log = (job / "batch.log").read_text()
    n = len(paths)
    if (f"Queue completed: {n}/{n} tasks" not in log
            or log.count("[LTX25_MSR_REGEN]") != n
            or log.count("[LTX25_MSR_QUEUE]") != n
            or LORA not in log):
        raise RuntimeError("Not all batched MSR tasks were confirmed")
    if raw and log.count("[LTX25_MSR_RAW]") != n:
        raise RuntimeError("Not all raw MSR inputs were confirmed")
    expected = {f"msr-{path.name}.mp4" for path in paths}
    if {p.name for p in render.glob("*.mp4")} != expected:
        raise RuntimeError("Unexpected or missing uniquely named batch outputs")
    clips = []
    t = time.monotonic()
    for path in paths:
        source_name = "source-rgb.npy" if raw else "expanded.mp4"
        if f"{file_anchor_digest(path / 'anchor.png')} {path / source_name}" not in log:
            raise RuntimeError(f"Missing exact anchor routing marker: {path}")
        rendered = render / f"msr-{path.name}.mp4"
        if raw:
            clips.append(recover_raw(path, rendered))
        else:
            recovered = path / "recovered.mp4"
            full.recover(path, rendered, recovered)
            clips.append(full.decode(recovered, full.probe(recovered)))
    return clips, dict(queue_wall_seconds=queue_seconds,
                       recovery_wall_seconds=time.monotonic()-t,
                       checkpoint_load_messages=log.count("Loading Model '"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--baseline-job", type=Path, required=True)
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--batch", action="store_true", help="Keep all MSR windows in a single WanGP process")
    p.add_argument("--serial-job", type=Path, help="Completed serial full-video MSR comparison")
    p.add_argument("--raw", action="store_true", help="Use exact RGB array input and in-memory recovery (requires --batch)")
    p.add_argument("--batch-baseline", type=Path, help="Previous MP4-based batch run for an exact comparison")
    p.add_argument("--adaptive", action="store_true", help="Motion-ranked 4-frame blocks, with a bounded raw frame budget")
    p.add_argument("--adaptive-frames", type=int, choices=(65, 73, 81), default=73)
    p.add_argument("--raw-baseline", type=Path, help="Completed uniform raw MSR comparison")
    a = p.parse_args()
    if (a.adaptive and not a.raw) or (a.raw_baseline is not None and not a.adaptive):
        p.error("--adaptive requires --raw; --raw-baseline is for the adaptive comparison")
    if (a.raw and not a.batch) or (a.batch_baseline is not None and not a.raw):
        p.error("--raw requires --batch; --batch-baseline is for the raw comparison")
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
    if a.batch:
        cfg.update(keep_models_loaded=True, keep_loras_loaded="on")
    frames = full.decode(source, info)
    windows = plan_windows(info["frames"])
    serial = None
    if a.serial_job is not None:
        if not a.batch:
            p.error("--serial-job requires --batch")
        serial = a.serial_job.resolve(strict=True)
        serial_meta = json.loads((serial / "benchmark.json").read_text())
        if (serial_meta["source_sha256"] != meta["sha256"]
                or serial_meta["windows"] != [list(w) for w in windows]
                or full.probe(serial / "msr-full.mp4") != info):
            p.error("Serial comparison source or windows do not match")
    batch_baseline = None
    if a.batch_baseline is not None:
        batch_baseline = a.batch_baseline.resolve(strict=True)
        old = json.loads((batch_baseline / "benchmark.json").read_text())
        if (not old.get("batch") or old.get("raw")
                or old["source_sha256"] != meta["sha256"]
                or old["windows"] != [list(w) for w in windows]
                or full.probe(batch_baseline / "msr-batch.mp4") != info):
            p.error("Previous MP4 batch baseline geometry or source mismatch")
    raw_baseline = None
    if a.raw_baseline is not None:
        raw_baseline = a.raw_baseline.resolve(strict=True)
        old = json.loads((raw_baseline / "benchmark.json").read_text())
        if (not old.get("raw") or old.get("adaptive")
                or old["source_sha256"] != meta["sha256"]
                or old["windows"] != [list(w) for w in windows]
                or old["expanded_frames"] != [sum(window_holds(hi-lo)) for lo, hi in windows]
                or full.probe(raw_baseline / "msr-raw.mp4") != info):
            p.error("Previous uniform raw baseline does not match source or window plan")
    prefix = "msr-adaptive-" if a.adaptive else "msr-raw-" if a.raw else "msr-batch-" if a.batch else "msr-full-"
    job = root / "head2head/market" / time.strftime(prefix + "%Y%m%d-%H%M%S")
    job.mkdir()
    config = job / "config"
    config.mkdir()
    full.write_json(config / "wgp_config.json", cfg)
    durations, clips = [], []
    paths, options = [], []
    batch_metrics = {}
    expanded_counts = []
    t0 = time.monotonic()
    motion = full.motion_scores(frames, info["width"], info["height"]) if a.adaptive else None
    print(f"MSR full job: {job}; source windows: {windows}", flush=True)
    for i, (lo, hi) in enumerate(windows, 1):
        path = job / f"window-{i:02d}"
        t = time.monotonic()
        if a.adaptive:
            scores = motion[lo:hi]
            holds = adaptive_holds(scores, a.adaptive_frames)
            e_info = prepare_window_raw(path, frames, info, lo, hi, holds=holds, scores=scores)
            print(f"Adaptive holds: {sum(h == 2 for h in holds[:-1])} motion-dilated source frames", flush=True)
        else:
            e_info = (prepare_window_raw if a.raw else prepare_window)(path, frames, info, lo, hi)
        expanded_counts.append(e_info["frames"])
        opts = dict(settings, image_start=str(path / "anchor.png"),
                    video_length=e_info["frames"], output_filename="")
        print(f"Window {i}/{len(windows)} [{lo},{hi}): {e_info['frames']} render frames", flush=True)
        if a.batch:
            paths.append(path)
            options.append(opts)
        else:
            clips.append(run_window(path, opts, config, a.gpu_uuid))
        durations.append(time.monotonic()-t)
        print(f"Window {i} {'prepared' if a.batch else 'complete'} in {durations[-1]:.1f}s", flush=True)
    if a.batch:
        clips, batch_metrics = run_batch(job, paths, options, config, a.gpu_uuid, raw=a.raw)
        batch_metrics["preparation_wall_seconds"] = sum(durations)
    fused = fuse_windows(info["frames"], windows, clips)
    result = job / ("msr-adaptive.mp4" if a.adaptive else "msr-raw.mp4" if a.raw else "msr-batch.mp4" if a.batch else "msr-full.mp4")
    full.encode(result, fused, range(info["frames"]), info, source)
    if full.probe(result, limit=121) != info:
        raise RuntimeError("Full clip frame/audio validation failed")
    shutil.copy2(source, job / "original.mp4")
    shutil.copy2(baseline_video, job / "msr-targeted.mp4")
    shutil.copy2(base / "generation.log", job / "targeted.log")
    full.write_json(job / "benchmark.json", dict(windows=windows,
        expanded_frames=expanded_counts,
        window_wall_seconds=durations if not a.batch else None, total_wall_seconds=time.monotonic()-t0,
        source_info=info, source_sha256=meta["sha256"], batch=a.batch, raw=a.raw,
        adaptive=a.adaptive, adaptive_frame_budget=a.adaptive_frames if a.adaptive else None, **batch_metrics))
    names = ["original.mp4", "msr-targeted.mp4", result.name, "benchmark.json", "targeted.log"]
    if a.batch:
        names += ["batch.log", "queue.json", "anchor-manifest.json"]
    if serial is not None:
        shutil.copy2(serial / "msr-full.mp4", job / "msr-serial.mp4")
        shutil.copy2(serial / "benchmark.json", job / "serial-benchmark.json")
        names += ["msr-serial.mp4", "serial-benchmark.json"]
    if batch_baseline is not None:
        shutil.copy2(batch_baseline / "msr-batch.mp4", job / "msr-batch-baseline.mp4")
        shutil.copy2(batch_baseline / "benchmark.json", job / "batch-baseline-benchmark.json")
        names += ["msr-batch-baseline.mp4", "batch-baseline-benchmark.json"]
    if raw_baseline is not None:
        shutil.copy2(raw_baseline / "msr-raw.mp4", job / "msr-uniform.mp4")
        shutil.copy2(raw_baseline / "benchmark.json", job / "uniform-benchmark.json")
        names += ["msr-uniform.mp4", "uniform-benchmark.json"]
    archive_path = job / ("msr-adaptive-comparison.zip" if a.adaptive else "msr-raw-comparison.zip" if a.raw else "msr-batch-comparison.zip" if a.batch else "msr-full-comparison.zip")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_STORED) as archive:
        for name in names:
            archive.write(job / name, name)
        for path in sorted(job.glob("window-*")):
            for name in ("generation.log", "settings.json", "manifest.json"):
                if (path / name).is_file():
                    archive.write(path / name, f"{path.name}/{name}")
    print((job / "benchmark.json").read_text(), flush=True)
    print("Comparison ZIP:", archive_path, flush=True)


if __name__ == "__main__":
    main()
