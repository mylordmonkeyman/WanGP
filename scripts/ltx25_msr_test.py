"""Bounded MSR LoRA low-noise regeneration experiment, not the full MAINodes graph."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

from scripts import ltx25_motion_desmear as full
from scripts import ltx25_targeted_desmear as targeted

LORA = "LTX-2.5-Licon-MSR-V1_bf16.safetensors"
MODEL = "ltx2_25_22B_distilled"


def prepare_undilated(job, plan):
    """Keep all 40 context frames; only pad the end to the LTX 8n+1 grid."""
    segment = job / "segment"
    clip = segment / "context.mp4"
    info = full.probe(clip)
    n = info["frames"]
    pad = (1 - n) % 8
    holds = [1] * n
    holds[-1] += pad
    source = segment / "undilated.mp4"
    full.encode(source, full.decode(clip, info), list(range(n)) + [n-1]*pad, info)
    if full.probe(source)["frames"] != n + pad:
        raise RuntimeError("Undilated control frame count mismatch")
    updated = dict(plan, holds=holds, expanded_frames=n+pad)
    manifest = json.loads((segment / "manifest.json").read_text())
    manifest.update(holds=holds, expanded_frames=n+pad, mode="msr_undilated")
    full.write_json(segment / "manifest.json", manifest)
    target = json.loads((job / "target.json").read_text())
    target.update(plan=updated, mode="msr_undilated")
    full.write_json(job / "target.json", target)
    print(f"Undilated control: {n} context frames + {pad} tail padding; no motion holds", flush=True)
    return source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--undilated", action="store_true", help="No temporal dilation; tail pad only")
    p.add_argument("--baseline-job", type=Path, help="Completed dilated MSR job to include in comparison")
    a = p.parse_args()
    if not a.execute or not a.gpu_uuid.startswith("GPU-"):
        p.error("GPU work requires --execute and a GPU UUID")
    root = a.run_dir.resolve(strict=True)
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", a.gpu_uuid, "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
        text=True).strip().split(",")
    if "V100" not in gpu[0] or int(gpu[1]) > 512:
        p.error("Expected an idle Tesla V100")
    sources = list((root / "head2head/market/ltx25").glob("*.mp4"))
    if len(sources) != 1:
        p.error("Expected exactly one original market video")
    original = json.loads((root / "head2head-ltx25-market.json").read_text())
    if original.get("model_type") != MODEL or original.get("seed") != 20261226:
        p.error("Unexpected original market settings")
    cfg = json.loads((root / "config/wgp_config.json").read_text())
    repo = Path.cwd()
    lora_root = (repo / cfg.get("loras_root", "loras")).resolve()
    if not (lora_root / "ltx2" / LORA).is_file():
        p.error(f"Download {LORA} to {lora_root / 'ltx2'} first")
    cfg["checkpoints_paths"] = [str((repo / v).resolve()) for v in cfg["checkpoints_paths"]]
    cfg.update(loras_root=str(lora_root), enabled_plugins=[], preload_model_policy=[],
               transformer_quantization="int8", text_encoder_quantization="int8")
    prefix = "msr-undilated-" if a.undilated else "msr-"
    job = root / "head2head/market" / time.strftime(prefix + "%Y%m%d-%H%M%S")
    plan = targeted.prepare(sources[0], job, start=40)
    segment = job / "segment"
    expanded = prepare_undilated(job, plan) if a.undilated else segment / "expanded.mp4"
    info = full.probe(expanded)
    anchor = job / "anchor.png"
    full.run_command(["ffmpeg", "-v", "error", "-n", "-i", expanded,
                      "-frames:v", "1", anchor])
    settings = dict(original)
    settings.update(model_type=MODEL, image_mode=0, image_prompt_type="S",
                    image_start=str(anchor), image_end=None, video_prompt_type="",
                    audio_prompt_type="", input_video_strength=1.0,
                    resolution=f"{info['width']}x{info['height']}",
                    video_length=info["frames"], force_fps=str(info["fps"]),
                    guidance_phases=1, num_inference_steps=8, custom_sigmas="",
                    activated_loras=[LORA], loras_multipliers="1",
                    spatial_upsampling="", temporal_upsampling="", repeat_generation=1,
                    postprocess_audio="", output_filename="")
    full.write_json(job / "settings.json", settings)
    baseline = None
    if a.baseline_job is not None:
        if not a.undilated:
            p.error("--baseline-job is for the undilated control")
        baseline = a.baseline_job.resolve(strict=True)
        previous = json.loads((baseline / "settings.json").read_text())
        target = json.loads((job / "target.json").read_text())
        prior_target = json.loads((baseline / "target.json").read_text())
        excluded = {"image_start", "video_length"}
        if ({k: v for k, v in previous.items() if k not in excluded}
                != {k: v for k, v in settings.items() if k not in excluded}
                or prior_target["sha256"] != target["sha256"]
                or any(prior_target["plan"][k] != target["plan"][k]
                       for k in ("start", "stop", "lo", "hi", "fade"))
                or prior_target["plan"]["expanded_frames"] <= info["frames"]
                or not (baseline / "msr-recovered.mp4").is_file()
                or "[LTX25_MSR_REGEN]" not in (baseline / "generation.log").read_text()
                or "Queue completed: 1/1" not in (baseline / "generation.log").read_text()):
            p.error("Baseline settings, source, bounds, or completion marker do not match")
    config = job / "config"
    config.mkdir()
    full.write_json(config / "wgp_config.json", cfg)
    render = job / "render"
    render.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu_uuid,
               WAN2GP_LTX25_MSR_INIT_VIDEO=str(expanded))
    cmd = [sys.executable, "-u", "wgp.py", "--offline", "--config", str(config),
           "--process", str(job / "settings.json"), "--output-dir", str(render),
           "--gpu", "cuda:0", "--profile", "1", "--attention", "sdpa",
           "--no-prevent-power-throttling", "--no-deepy-scheduler"]
    print("MSR job:", job, flush=True)
    start = time.monotonic()
    with (job / "generation.log").open("w") as log:
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise RuntimeError("Generation exited unsuccessfully")
    log = (job / "generation.log").read_text()
    if "[LTX25_MSR_REGEN]" not in log or "Queue completed: 1/1" not in log:
        raise RuntimeError("MSR regeneration was not confirmed; inspect generation.log")
    videos = list(render.glob("*.mp4"))
    if len(videos) != 1:
        raise RuntimeError("Expected exactly one MSR render")
    full.recover(segment, videos[0], segment / "recovered.mp4")
    result = job / ("msr-undilated.mp4" if a.undilated else "msr-recovered.mp4")
    targeted.compose(job, segment / "recovered.mp4", result)
    shutil.copy2(sources[0], job / "original.mp4")
    names = ["original.mp4", result.name, "generation.log", "settings.json", "target.json"]
    if baseline is not None:
        shutil.copy2(baseline / "msr-recovered.mp4", job / "msr-dilated.mp4")
        shutil.copy2(baseline / "generation.log", job / "dilated.log")
        names += ["msr-dilated.mp4", "dilated.log"]
    with zipfile.ZipFile(job / "msr-comparison.zip", "w", zipfile.ZIP_STORED) as archive:
        for name in names:
            archive.write(job / name, name)
    print(f"MSR render and recovery: {time.monotonic()-start:.1f}s; {result}", flush=True)
    print("Comparison ZIP:", job / "msr-comparison.zip", flush=True)


if __name__ == "__main__":
    main()
