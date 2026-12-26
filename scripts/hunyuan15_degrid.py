"""Experimental CPU-only comparison of periodic luma correction at native size.

Run on an existing constant-frame-rate 8-bit Hunyuan 1.5 video. No model
loads, resizing, retraining or modifications to the original. The 4/8-pixel
frequency hypothesis is experimental, not a demonstrated root-cause fix.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter


# Positive-frequency half-plane, in cycles per native pixel.
FREQUENCIES = tuple(
    (x / 8, y / 8)
    for x, y in (
        (1, 0), (0, 1), (1, 1), (1, -1),
        (2, 0), (0, 2), (2, 2), (2, -2),
        (1, 2), (1, -2), (2, 1), (2, -1),
    )
)


def local_average(a):
    # Two period-aligned box filters: triangular, smooth local envelope.
    # Opposite origins center the even-width windows on the source pixel.
    return uniform_filter(uniform_filter(a, 24, mode="reflect", origin=0),
                          24, mode="reflect", origin=-1)


class Degrid:
    def __init__(self, height, width, max_delta=16.0):
        x = np.arange(width, dtype=np.float32)[None, :]
        y = np.arange(height, dtype=np.float32)[:, None]
        self.carriers = []
        for fx, fy in FREQUENCIES:
            phase = 2 * np.pi * (fx * x + fy * y)
            self.carriers.append((np.cos(phase), np.sin(phase)))
        self.max_delta = max_delta

    def estimate(self, luma):
        a = luma.astype(np.float32)
        hp = a - gaussian_filter(a, 3.0, mode="reflect")
        rms = np.sqrt(np.maximum(local_average(hp * hp), 0))
        # A soft threshold favors coherent periodicity over ordinary texture.
        floor = 0.45 + 0.12 * rms
        correction = np.zeros_like(a)
        for c, s in self.carriers:
            real = 2 * local_average(hp * c)
            imag = 2 * local_average(hp * s)
            amp = np.hypot(real, imag)
            gain = np.maximum(amp - floor, 0) / np.maximum(amp, 1e-6)
            correction += gain * (real * c + imag * s)
        return np.clip(correction, -self.max_delta, self.max_delta)

    @staticmethod
    def apply(luma, correction, strength):
        return np.clip(np.rint(luma.astype(np.float32) - strength * correction),
                       0, 255).astype(np.uint8)


class PhaseDegrid:
    """Estimate the complete local 8x8 phase template (all harmonics).

    This deliberately stronger diagnostic has no per-frequency gate. It
    may suppress real phase-coherent detail, so keep it opt-in.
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

    apply = staticmethod(Degrid.apply)


def self_test():
    rng = np.random.default_rng(42)
    h, w = 128, 192
    y, x = np.mgrid[:h, :w]
    clean = (110 + 25 * np.sin(2*np.pi*x/53)
             + 12*np.cos(2*np.pi*(x+y)/91)
             + rng.normal(0, 1.3, (h, w)))
    artifact = 7*np.cos(2*np.pi*x/4) + 5*np.sin(2*np.pi*(x+y)/8)
    contaminated = np.rint(clean + artifact).astype(np.uint8)
    reference = np.rint(clean).astype(np.uint8)
    d = Degrid(h, w)
    restored = d.apply(contaminated, d.estimate(contaminated), 1.0)
    untouched = d.apply(reference, d.estimate(reference), 1.0)
    # Ignore reflected boundaries when measuring the known synthetic signal.
    core = np.s_[24:-24, 24:-24]
    def rmse(a, b):
        return float(np.sqrt(np.mean((a[core].astype(float) - b[core])**2)))
    before, after = rmse(contaminated, reference), rmse(restored, reference)
    clean_delta = rmse(untouched, reference)
    print(json.dumps({"synthetic_rmse_before": before,
                      "synthetic_rmse_after": after,
                      "clean_control_rmse": clean_delta}, indent=2))
    assert after < before * 0.40, "Periodic suppression regression"
    assert clean_delta < 0.5, "Unexpected clean-control changes"
    assert np.array_equal(d.apply(contaminated, d.estimate(contaminated), 0),
                          contaminated)
    phase = PhaseDegrid(h, w)
    restored_phase = phase.apply(contaminated, phase.estimate(contaminated), 1)
    phase_after = rmse(restored_phase, reference)
    phase_clean = rmse(phase.apply(reference, phase.estimate(reference), 1), reference)
    print(json.dumps({"phase_rmse_after": phase_after,
                      "phase_clean_control_rmse": phase_clean}, indent=2))
    assert phase_after < before * 0.4
    assert phase_clean < 0.6
    print("Self-test PASS (synthetic signal only)")


def probe(path):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                   "-of", "json", str(path)])
    streams = json.loads(raw)["streams"]
    v = next(s for s in streams if s["codec_type"] == "video")
    rate = Fraction(v["r_frame_rate"])
    avg = Fraction(v["avg_frame_rate"])
    if rate <= 0 or avg != rate:
        raise ValueError("This diagnostic requires nominal constant frame rate")
    if v["pix_fmt"] not in ("yuv420p", "yuvj420p"):
        raise ValueError("Expected native 8-bit yuv420p/yuvj420p input")
    if v["width"] % 2 or v["height"] % 2:
        raise ValueError("Expected even native dimensions")
    return v


def run(args):
    src = args.input.resolve(strict=True)
    out = args.output_dir.resolve()
    v = probe(src)
    w, h = v["width"], v["height"]
    rate = v["r_frame_rate"]
    pix_fmt = v["pix_fmt"]
    out.mkdir(parents=True, exist_ok=False)
    d = (PhaseDegrid if args.method == "phase" else Degrid)(h, w, args.max_delta)
    frame_size = w*h*3//2
    print(f"Input: {src} | {w}x{h} @ {rate} | {pix_fmt}", flush=True)
    dec = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error",
                            "-i", str(src), "-map", "0:v:0", "-an",
                            "-fps_mode", "passthrough", "-pix_fmt", pix_fmt,
                            "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    encoders = []
    n = 0
    total_sq = 0.0
    t = time.monotonic()
    try:
        for strength in args.strengths:
            dest = out / f"degrid-{strength:g}.mp4"
            cmd = ["ffmpeg", "-nostdin", "-v", "error", "-n",
                   "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{w}x{h}",
                   "-framerate", rate, "-i", "-", "-i", str(src),
                   "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy",
                   "-c:v", "libx264", "-preset", "fast", "-crf", str(args.crf),
                   "-threads", "2", "-pix_fmt", pix_fmt]
            for field, option in (("color_range", "-color_range"),
                                  ("color_space", "-colorspace"),
                                  ("color_primaries", "-color_primaries"),
                                  ("color_transfer", "-color_trc")):
                if v.get(field) not in (None, "unknown", "unspecified", "reserved"):
                    cmd += [option, v[field]]
            sar = v.get("sample_aspect_ratio")
            if sar not in (None, "N/A", "0:1"):
                cmd += ["-vf", "setsar=" + sar.replace(":", "/")]
            cmd += ["-movflags", "+faststart", str(dest)]
            encoders.append((strength, dest, subprocess.Popen(cmd, stdin=subprocess.PIPE)))
        while True:
            raw = dec.stdout.read(frame_size)
            if not raw:
                break
            if len(raw) != frame_size:
                raise RuntimeError("Incomplete decoded frame")
            y = np.frombuffer(raw, dtype=np.uint8, count=w*h).reshape(h, w)
            correction = d.estimate(y)
            total_sq += float(np.mean(correction**2))
            for strength, _, enc in encoders:
                enc.stdin.write(d.apply(y, correction, strength).tobytes() + raw[w*h:])
            n += 1
            if n % 24 == 0:
                print(f"Processed {n} frames ({time.monotonic()-t:.1f}s)", flush=True)
        if dec.wait() or not n:
            raise RuntimeError("Input decode failed or no frames")
        for _, dest, enc in encoders:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError(f"Output encode failed: {dest}")
        for _, dest, _ in encoders:
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror",
                            "-i", str(dest), "-f", "null", "-"], check=True)
        print(json.dumps({"frames": n, "seconds": round(time.monotonic()-t, 2),
                          "full_strength_correction_rms_luma_codes":
                              round((total_sq/n)**0.5, 3),
                          "outputs": [str(dest) for _, dest, _ in encoders]},
                         indent=2), flush=True)
    finally:
        dec.stdout.close()
        if dec.poll() is None:
            dec.kill()
        dec.wait()
        for _, _, enc in encoders:
            if enc.poll() is None:
                enc.kill()
            if not enc.stdin.closed:
                enc.stdin.close()
            enc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--input", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--strengths", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--method", choices=("notch", "phase"), default="notch")
    p.add_argument("--max-delta", type=float, default=16)
    p.add_argument("--crf", type=int, default=12)
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.input or not args.output_dir:
        p.error("--input and --output-dir required")
    if not all(0 <= s <= 1 for s in args.strengths) or len(set(args.strengths)) != len(args.strengths):
        p.error("strengths must be unique values between 0 and 1")
    if not 0 <= args.crf <= 51 or not 0 < args.max_delta <= 64:
        p.error("invalid CRF or max-delta")
    run(args)


if __name__ == "__main__":
    main()
