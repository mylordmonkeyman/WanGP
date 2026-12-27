"""Opt-in single-process T2V -> adaptive MSR qualification.

Keeps the original encoded video as the exact MSR input, and uses the ordinary
WanGP queue/LoRA loader. This avoids a second checkpoint load without changing
the denoising algorithm. CLI only; no UI or global defaults changed.
"""
import json
import os
import shutil
from pathlib import Path
import time
import weakref
from fractions import Fraction

import numpy as np

from scripts import ltx25_motion_desmear as full
from scripts.ltx25_msr_full import (adaptive_holds, plan_windows, prepare_window_raw,
                                   recover_raw, fuse_windows)
from scripts.ltx25_msr_test import MODEL, LORA
from shared.utils.ltx25_msr_queue import file_anchor_digest


def validate_source_settings(settings):
    if (not isinstance(settings, dict) or settings.get("model_type") != MODEL
            or settings.get("image_mode", 0) != 0
            or settings.get("video_length") != 121
            or settings.get("resolution") not in ("832x480", "832x448")
            or type(settings.get("seed")) is not int or settings["seed"] < 0
            or settings.get("num_inference_steps") != 8
            or settings.get("repeat_generation", 1) != 1):
        raise ValueError("MSR chain currently requires one seeded LTX 2.5 distilled T2V task, 121 frames, 832x480 or 832x448, 8 steps")
    forbidden = ("activated_loras", "image_start", "image_end", "image_prompt_type",
                 "video_prompt_type", "audio_prompt_type", "spatial_upsampling",
                 "temporal_upsampling", "postprocess_audio", "custom_sigmas",
                 "overrides", "skip_steps_cache_type", "alt_prompt")
    if any(settings.get(k) for k in forbidden):
        raise ValueError("MSR chain does not support other guides, LoRAs, custom schedules or postprocessing")
    if not settings.get("prompt") or settings.get("output_filename") != "msr-source":
        raise ValueError("MSR chain requires a prompt and output_filename=msr-source")


def prepare_followup(job, source, settings):
    info = full.probe(source, limit=121)
    if (info["frames"] != 121 or info["fps"] != "24" or info["audio_streams"] != 1
            or info["width"] != 832 or info["height"] not in (448, 480)):
        raise ValueError("Unexpected source geometry/audio; MSR chain stopped")
    frames = full.decode(source, info)
    scores = full.motion_scores(frames, info["width"], info["height"])
    render_info = info
    request = os.environ.get("WAN2GP_LTX25_MSR_ROI")
    if request:
        from shared.utils.ltx25_msr_roi import select_box, crop_frames
        decision = None
        if request in ("auto", "auto-skip"):
            from shared.utils.ltx25_msr_faces import scan_source_faces
            decision = scan_source_faces(source, frames, info["width"], info["height"],
                                  settings.get("prompt", ""), allow_skip=request=="auto-skip")
            box, reason = decision["box"], decision["reason"]
        else:
            box, reason = select_box(request, frames, info["width"], info["height"])
        if box is not None:
            frames = crop_frames(frames, info["width"], info["height"], box)
            render_info = dict(info, width=box[2], height=box[3])
        roi = dict(request=request, box=box, reason=reason, render_info=render_info,
                   area_fraction=render_info["width"]*render_info["height"]/(info["width"]*info["height"]),
                   feather=64)
        if decision:
            roi["face_decision"] = decision
        full.write_json(job / "roi.json", roi)
        print("[LTX25_MSR_ROI]", json.dumps(roi), flush=True)
        if decision and decision["route"] == "skip":
            return info, [], [], []
    windows = plan_windows(info["frames"])
    mixed_steps = os.environ.get("WAN2GP_LTX25_MSR_ADAPTIVE_STEPS") == "1"
    if mixed_steps:
        from shared.utils.ltx25_msr_steps import plan_steps, POLICY
        means, steps = plan_steps([scores[lo:hi] for lo, hi in windows])
        print(f"[LTX25_MSR_STEPS_PLAN] means={means} steps={steps}", flush=True)
    anchors, paths, options, counts = {}, [], [], []
    for i, (lo, hi) in enumerate(windows, 1):
        path = job / f"window-{i:02d}"
        holds = adaptive_holds(scores[lo:hi], 73)
        expanded = prepare_window_raw(path, frames, render_info, lo, hi, holds, scores[lo:hi])
        if mixed_steps:
            manifest_path = path / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest.update(msr_steps=steps[i-1], msr_steps_policy=POLICY,
                            msr_mean_motion=means[i-1])
            full.write_json(manifest_path, manifest)
        digest = file_anchor_digest(path / "anchor.png")
        if digest in anchors:
            raise ValueError("Identical window anchors are ambiguous")
        anchors[digest] = str((path / "source-rgb.npy").relative_to(job))
        # Same settings as the qualified adaptive MSR, not the source T2V settings.
        opt = dict(settings, model_type=MODEL, image_mode=0, image_prompt_type="S",
                   image_start=str(path / "anchor.png"), image_end=None,
                   video_prompt_type="", audio_prompt_type="", input_video_strength=1.0,
                   resolution=f"{render_info['width']}x{render_info['height']}",
                   video_length=expanded["frames"], force_fps=info["fps"],
                   guidance_phases=1, num_inference_steps=8, custom_sigmas="",
                   guidance_scale=1.0, audio_guidance_scale=1.0,
                   activated_loras=[LORA], loras_multipliers="1",
                   spatial_upsampling="", temporal_upsampling="", repeat_generation=1,
                   postprocess_audio="", output_filename=f"msr-{path.name}")
        full.write_json(path / "settings.json", opt)
        paths.append(path)
        options.append(opt)
        counts.append(expanded["frames"])
    full.write_json(job / "anchor-manifest.json", dict(version=1, anchors=anchors))
    full.write_json(job / "queue.json", options)
    return info, windows, paths, counts


class DirectWindowSink:
    """Recover only kept RGB frames, convert once to YUV for the existing fusion.

    No intermediate H.264 or audio files. The original T2V MP4 is unchanged,
    but the refined pixels need not be byte-identical to the encoded control.
    """
    def __init__(self, paths, info):
        self.info = info
        self.manifests = {f"msr-{p.name}": json.loads((p / "manifest.json").read_text())
                          for p in paths}
        self.clips = {}
        self.seconds = 0.0

    def __call__(self, name, rgb, fps):
        t = time.monotonic()
        if name not in self.manifests or name in self.clips:
            raise ValueError("Unexpected or duplicate MSR direct output")
        manifest = self.manifests[name]
        info = self.info
        expected = (manifest["expanded_frames"], info["height"], info["width"], 3)
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != expected
                or Fraction(str(fps)) != Fraction(info["fps"])):
            raise ValueError("MSR direct RGB geometry, dtype or FPS mismatch")
        indices = full.recovery_indices(manifest["holds"])
        if len(indices) != manifest["source_info"]["frames"] or max(indices) >= len(rgb):
            raise ValueError("MSR direct recovery indices mismatch")
        selected = np.ascontiguousarray(rgb[indices])
        raw = full.run_command(["ffmpeg", "-v", "error", "-f", "rawvideo",
                                "-pixel_format", "rgb24", "-video_size",
                                f"{info['width']}x{info['height']}", "-framerate", info["fps"],
                                "-i", "pipe:0", "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"],
                               input=selected.tobytes(), capture_output=True).stdout
        size = info["width"] * info["height"] * 3 // 2
        if len(raw) != len(indices) * size:
            raise RuntimeError("MSR direct YUV conversion length mismatch")
        self.clips[name] = np.frombuffer(raw, np.uint8).reshape(len(indices), size)
        self.seconds += time.monotonic() - t
        print(f"[LTX25_MSR_DIRECT] {name}: {len(rgb)} -> {len(indices)} frames", flush=True)

    def finish(self, paths):
        names = [f"msr-{p.name}" for p in paths]
        if set(self.clips) != set(names):
            raise RuntimeError("Missing direct MSR window output")
        return [self.clips[name] for name in names]


def run_chain(queue, state, args, config, parse_settings, process, get_model):
    """Called only by the CLI after ordinary initial settings parsing."""
    if (not args.offline or not args.output_dir or len(queue) != 1
            or not args.process.lower().endswith(".json")
            or not config.get("keep_models_loaded") or config.get("keep_loras_loaded") != "on"
            or config.get("enabled_plugins") or config.get("preload_model_policy")
            or any(os.environ.get(k) for k in ("WAN2GP_LTX25_MSR_INIT_VIDEO",
                                              "WAN2GP_LTX25_MSR_QUEUE_MANIFEST"))):
        raise ValueError("MSR chain requires one offline task, a dedicated output directory, retained models/LoRAs and no plugins, preload or other MSR override")
    settings = json.loads(Path(args.process).read_text())
    validate_source_settings(settings)
    job = Path(args.output_dir).resolve(strict=True)
    if any(job.iterdir()):
        raise ValueError("MSR chain requires an empty output directory")
    direct = os.environ.get("WAN2GP_LTX25_MSR_DIRECT") == "1"
    if os.environ.get("WAN2GP_LTX25_MSR_ROI") and (
            not direct or os.environ.get("WAN2GP_LTX25_MSR_ADAPTIVE_STEPS") == "1"):
        raise ValueError("MSR ROI requires direct window capture and the two-step schedule")
    request = os.environ.get("WAN2GP_LTX25_MSR_ROI")
    if request and request not in ("auto", "auto-skip"):
        from shared.utils.ltx25_msr_roi import select_box
        width, height = (int(v)//64*64 for v in settings["resolution"].split("x"))
        select_box(request, None, width, height)
    t0 = time.monotonic()
    state["gen"]["_ltx25_msr_retain"] = True
    try:
        if not process(queue, state, retain_for_followup=True) or state["gen"].get("abort"):
            return False
    finally:
        state["gen"].pop("_ltx25_msr_retain", None)
    source = job / "msr-source.mp4"
    if not source.is_file():
        raise RuntimeError("Original T2V did not produce msr-source.mp4")
    if get_model() is None:
        raise RuntimeError("Initial generation did not retain the loaded model")
    loaded = weakref.ref(get_model())
    t1 = time.monotonic()
    info, windows, paths, counts = prepare_followup(job, source, settings)
    roi = json.loads((job / "roi.json").read_text()) if (job / "roi.json").is_file() else None
    if roi and roi.get("face_decision", {}).get("route") == "skip":
        t2 = time.monotonic()
        result = job / "msr-adaptive-chained.mp4"
        shutil.copyfile(source, result)
        metrics = dict(source_info=info, windows=[], expanded_frames=[],
                       source_wall_seconds=t1-t0, preparation_wall_seconds=t2-t1,
                       msr_queue_wall_seconds=0.0, recovery_wall_seconds=time.monotonic()-t2,
                       total_wall_seconds=time.monotonic()-t0, checkpoint_instance_reused=False,
                       direct_windows=False, window_capture_wall_seconds=None,
                       msr_skipped=True, roi=roi)
        full.write_json(job / "benchmark.json", metrics)
        print("[LTX25_MSR_SKIP]", json.dumps(metrics), flush=True)
        return True
    followup, error = parse_settings(str(job / "queue.json"), state)
    if error or len(followup or []) != len(paths):
        raise RuntimeError(f"MSR follow-up validation failed: {error}")
    t2 = time.monotonic()
    render_info = roi["render_info"] if roi else info
    sink = DirectWindowSink(paths, render_info) if direct else None
    if sink is not None:
        state["gen"]["_ltx25_msr_frame_sink"] = sink
    env = "WAN2GP_LTX25_MSR_QUEUE_MANIFEST"
    os.environ[env] = str(job / "anchor-manifest.json")
    try:
        if not process(followup, state) or state["gen"].get("abort"):
            return False
    finally:
        os.environ.pop(env, None)
        state["gen"].pop("_ltx25_msr_frame_sink", None)
    t3 = time.monotonic()
    if loaded() is None or get_model() is not loaded():
        raise RuntimeError("Checkpoint instance changed during MSR; reuse was not demonstrated")
    print("[LTX25_MSR_CHAIN] transformer model instance reused", flush=True)
    if sink is not None:
        if list(job.glob("msr-window-*.mp4")):
            raise RuntimeError("Direct MSR unexpectedly wrote intermediate MP4 files")
        clips = sink.finish(paths)
    else:
        clips = [recover_raw(path, job / f"msr-{path.name}.mp4") for path in paths]
    fused = fuse_windows(info["frames"], windows, clips)
    if roi and roi["box"] is not None:
        from shared.utils.ltx25_msr_roi import compose_roi
        fused = compose_roi(full.decode(source, info), fused, info["width"], info["height"],
                            roi["box"], feather=roi["feather"])
    result = job / "msr-adaptive-chained.mp4"
    full.encode(result, fused, range(info["frames"]), info, source)
    if full.probe(result, limit=121) != info:
        raise RuntimeError("Chained MSR output validation failed")
    metrics = dict(source_info=info, windows=windows, expanded_frames=counts,
                   source_wall_seconds=t1-t0, preparation_wall_seconds=t2-t1,
                   msr_queue_wall_seconds=t3-t2, recovery_wall_seconds=time.monotonic()-t3,
                   total_wall_seconds=time.monotonic()-t0, checkpoint_instance_reused=True,
                   direct_windows=direct, window_capture_wall_seconds=sink.seconds if direct else None)
    if roi:
        metrics["roi"] = roi
        metrics["msr_skipped"] = False
    if os.environ.get("WAN2GP_LTX25_MSR_ADAPTIVE_STEPS") == "1":
        metrics["msr_steps"] = [json.loads((path / "manifest.json").read_text())["msr_steps"] for path in paths]
        metrics["msr_steps_policy"] = "relative_mean_motion_v1"
    full.write_json(job / "benchmark.json", metrics)
    print("[LTX25_MSR_CHAIN]", json.dumps(metrics), flush=True)
    return True
