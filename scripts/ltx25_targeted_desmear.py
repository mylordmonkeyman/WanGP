#!/usr/bin/env python3
"""Target one high-motion interval for LTX-2.5 temporal regeneration.

Reuses the GPU-qualified standalone de-smear harness. No model or UI changes.
Run as python -m scripts.ltx25_targeted_desmear from the repo.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from scripts import ltx25_motion_desmear as full


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def roi_scores(frames, width, height, roi=None):
    """Motion proxy in an optional normalized rectangle, not face detection."""
    if roi is None:
        return full.motion_scores(frames, width, height)
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("ROI must be normalized x0 y0 x1 y1")
    a, b, c, d = int(x0*width), int(y0*height), int(x1*width), int(y1*height)
    if c-a < 8 or d-b < 8:
        raise ValueError("ROI must cover at least 8x8 pixels")
    luma = frames[:, :width*height].reshape(-1, height, width)
    luma = luma[:, b:d:8, a:c:8].astype(np.float32)
    changes = np.abs(np.diff(luma, axis=0)).mean(axis=(1, 2))
    scores = np.zeros(len(frames), np.float32)
    scores[:-1] = changes
    scores[1:] = np.maximum(scores[1:], changes)
    return scores


def make_plan(scores, core=24, context=8, fade=4, start=None):
    """Only the core can change; context is rendered but discarded.

    Choose a contiguous core of 8-aligned frames to maximize average motion
    unless an explicit start (0-based source frame) is supplied.
    """
    n = len(scores)
    if not 8 <= core <= 32 or core % 8 or not 0 <= context <= 16:
        raise ValueError("Core must be 8..32 in steps of 8; context 0..16")
    if n < core or not 0 <= fade <= core//2:
        raise ValueError("Clip too short or invalid fade")
    if start is None:
        starts = range(0, n-core+1, 8)
        start = max(starts, key=lambda a: float(np.mean(scores[a:a+core])))
        if float(np.mean(scores[start:start+core])) < 0.5:
            raise ValueError("Motion threshold not met; use explicit start if desired")
    if not 0 <= start <= n-core:
        raise ValueError("Target interval outside clip")
    stop = start+core
    lo, hi = max(0, start-context), min(n, stop+context)
    holds = [2 if start <= i < stop else 1 for i in range(lo, hi)]
    # Tail-only legal LTX grid padding, no change to recovery indices.
    holds[-1] += (1-sum(holds)) % 8
    if sum(holds) > 97:
        raise ValueError("Targeted clip exceeds 97-frame budget")
    return dict(start=start, stop=stop, lo=lo, hi=hi, fade=fade,
                holds=holds, expanded_frames=sum(holds))


def blend_core(source_frames, segment_frames, plan):
    """Return a copy with only the target interval changed, luma/chroma blended."""
    lo, hi, a, b, fade = (plan[k] for k in ("lo", "hi", "start", "stop", "fade"))
    if not (0 <= lo <= a < b <= hi <= len(source_frames)
            and len(segment_frames) == hi-lo
            and source_frames.shape[1:] == segment_frames.shape[1:]
            and 0 <= fade <= (b-a)//2):
        raise ValueError("Incorrect segment or blend bounds")
    out = source_frames.copy()
    for i in range(a, b):
        # Fade within core at internal cuts only, not across the actual clip edge.
        weight = 1.0
        if fade and a > 0:
            weight = min(weight, (i-a+1)/(fade+1))
        if fade and b < len(source_frames):
            weight = min(weight, (b-i)/(fade+1))
        weight = (1-np.cos(np.pi*weight))/2
        original = source_frames[i]
        repaired = segment_frames[i-lo]
        out[i] = np.rint(original*(1-weight)+repaired*weight).astype(np.uint8)
    return out


def prepare(source, job, core=24, context=8, fade=4, start=None,
            roi=None, seed=20261226):
    source = source.resolve(strict=True)
    info = full.probe(source, limit=121)
    frames = full.decode(source, info)
    scores = roi_scores(frames, info["width"], info["height"], roi)
    plan = make_plan(scores, core, context, fade, start)
    job.mkdir(parents=True, exist_ok=False)
    segment = job / "segment"
    segment.mkdir()
    lo, hi = plan["lo"], plan["hi"]
    local = frames[lo:hi]
    clip = segment / "context.mp4"
    expanded = segment / "expanded.mp4"
    full.encode(clip, local, range(len(local)), info)
    full.encode(expanded, local, np.repeat(np.arange(len(local)), plan["holds"]), info)
    if full.probe(expanded)["frames"] != plan["expanded_frames"]:
        raise RuntimeError("Expanded segment frame count mismatch")
    segment_info = full.probe(clip, limit=121)
    full.write_json(segment / "manifest.json", dict(
        version=1, source=str(clip), source_info=segment_info,
        holds=plan["holds"], expanded_frames=plan["expanded_frames"],
        mode="targeted", seed=seed))
    full.write_json(segment / "dilated.json", full.settings(expanded, seed))
    full.write_json(job / "target.json", dict(
        version=1, source=str(source), sha256=file_hash(source), source_info=info,
        seed=seed, roi=roi, scores=scores.tolist(), plan=plan))
    print(f"Target [{plan['start']}, {plan['stop']}) of {info['frames']} frames; "
          f"context [{lo}, {hi}); render {plan['expanded_frames']} frames", flush=True)
    return plan


def compose(job, segment_result, output):
    meta = json.loads((job / "target.json").read_text())
    source, info, plan = Path(meta["source"]), meta["source_info"], meta["plan"]
    if file_hash(source) != meta["sha256"] or full.probe(source, limit=121) != info:
        raise ValueError("Original source changed")
    actual = full.probe(segment_result, limit=121)
    if (actual["frames"] != plan["hi"]-plan["lo"]
            or any(actual[k] != info[k] for k in ("width", "height", "fps"))):
        raise ValueError("Recovered segment shape/time mismatch")
    original = full.decode(source, info)
    patch = full.decode(segment_result, actual)
    composed = blend_core(original, patch, plan)
    full.encode(output, composed, range(info["frames"]), info, source)
    if full.probe(output, limit=121) != info:
        raise RuntimeError("Composited frame/audio validation failed")
    print(f"Composited target [{plan['start']}, {plan['stop']}) into {output}; "
          "original timing and audio preserved", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--job", type=Path, required=True)
    prep.add_argument("--core", type=int, default=24)
    prep.add_argument("--context", type=int, default=8)
    prep.add_argument("--fade", type=int, default=4)
    prep.add_argument("--start-frame", type=int)
    prep.add_argument("--roi", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    prep.add_argument("--seed", type=int, default=20261226)
    gpu = subs.add_parser("run")
    gpu.add_argument("--job", type=Path, required=True)
    gpu.add_argument("--config", type=Path, required=True)
    gpu.add_argument("--gpu-uuid", required=True)
    gpu.add_argument("--execute", action="store_true")
    gpu.add_argument("--rebuild", action="store_true")
    rec = subs.add_parser("compose")
    rec.add_argument("--job", type=Path, required=True)
    rec.add_argument("--segment", type=Path, required=True)
    rec.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    try:
        if a.action == "prepare":
            prepare(a.source, a.job.resolve(), a.core, a.context, a.fade,
                    a.start_frame, a.roi, a.seed)
        elif a.action == "run":
            if not a.execute:
                raise ValueError("GPU work requires explicit --execute on an idle server")
            job = a.job.resolve(strict=True)
            segment = job / "segment"
            # Same qualified refiner, INT8 models, config, GPU guards.
            full.execute(segment, a.config.resolve(strict=True), a.gpu_uuid,
                         a.rebuild, skip_control=True)
            compose(job, segment / "dilated-recovered.mp4", job / "targeted-recovered.mp4")
        else:
            compose(a.job.resolve(strict=True), a.segment, a.output)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as e:
        p.exit(1, f"Targeted de-smear stopped: {e}\n")


if __name__ == "__main__":
    main()
