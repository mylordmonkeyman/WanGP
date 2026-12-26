"""Manual V100 qualification helpers; offline model policy, no service launch.

prepare is CPU-only; probe/native/selective/dry-run/video require --execute
and a currently idle Tesla V100 UUID. Run from a dedicated staging checkout.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
MODELS = {
    "ltx2_25_22B_distilled": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors",
    "ltx2_25_22B": "ltx-2.5-22b-dev_diffusion_model_int8_convrot.safetensors",
    "hunyuan15_v100_t2v_480_fp16_experiment": "hunyuanvideo1.5_480p_t2v_fp16.safetensors",
    "hunyuan15_v100_i2v_480_step_fp16_experiment": "hunyuanvideo1.5_480p_i2v_step_distilled_fp16.safetensors",
    "hunyuan15_v100_t2v_720_fp16_experiment": "hunyuanvideo1.5_720p_t2v_fp16.safetensors",
    "hunyuan15_v100_i2v_720_fp16_experiment": "hunyuanvideo1.5_720p_i2v_fp16.safetensors",
    "hunyuan15_v100_t2v_480_lightx2v_4step_fp16_experiment": "hy1.5_t2v_480p_lightx2v_4step.safetensors",
}
UUID = re.compile(r"GPU-[0-9a-fA-F-]{36}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_only(path):
    return bool(os.statvfs(path).f_flag & os.ST_RDONLY)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2)
        out.write("\n")


def build_view(source, dest):
    """Independent directory entries; only file links into read-only storage."""
    require(source.is_dir() and read_only(source), f"Not a read-only source: {source}")

    def fail(error):
        raise error

    for folder, dirs, files in os.walk(source, onerror=fail, followlinks=False):
        folder = Path(folder)
        target = dest / folder.relative_to(source)
        target.mkdir(parents=True, exist_ok=True)
        for name in dirs:
            path = folder / name
            require(not path.is_symlink() and read_only(path), f"Unsafe directory: {path}")
        for name in files:
            path = folder / name
            require(not path.is_symlink() and path.is_file() and read_only(path),
                    f"Unsafe source file: {path}")
            (target / name).symlink_to(path)


def prepare(args):
    root = args.run_dir.resolve()
    sources = [p.resolve(strict=True) for p in args.checkpoints]
    require(not root.exists(), "Run directory must be new")
    require(all(not root.is_relative_to(p) for p in sources), "Run dir is inside source")
    require(all(p.is_dir() and read_only(p) for p in sources), "All checkpoint roots must be read-only mounts")
    root.mkdir(parents=True)
    views = []
    for i, source in enumerate(sources):
        view = root / f"checkpoints-{i}"
        build_view(source, view)
        views.append(str(view))
    for folder in ("config", "loras", "outputs", "logs", "cache"):
        (root / folder).mkdir()
    # Private writable first root for generated metadata; never the original store.
    (root / "scratch-checkpoints").mkdir()
    settings = {
        "attention_mode": "sdpa", "transformer_types": list(MODELS),
        "transformer_quantization": "int8", "text_encoder_quantization": "int8",
        "compile": "disabled", "int8_kernels": "auto", "fp8_kernels": "auto",
        "kernel_precision": "fast", "vae_config": 0,
        "checkpoints_paths": [str(root / "scratch-checkpoints"), *views],
        "loras_root": str(root / "loras"), "save_path": str(root / "outputs"),
        "preload_model_policy": [], "keep_models_loaded": False,
        "background_video_save": False, "enabled_plugins": [],
        "prevent_power_throttling": False, "save_queue_if_crash": 0,
    }
    write_json(root / "config/wgp_config.json", settings)
    write_json(root / "manifest.json", {"sources": [str(p) for p in sources],
               "views": views, "repo": str(REPO), "models": MODELS})
    for model, filename in MODELS.items():
        present = [v for v in views if (Path(v) / filename).is_file()]
        print(f"{model}: {filename}: {'FOUND' if present else 'NOT FOUND at root'}")
    print(f"Prepared {root}; inspect missing assets, config and view before GPU use.")


def rows(query, fields):
    result = subprocess.run(["nvidia-smi", f"--query-{query}={fields}",
                             "--format=csv,noheader,nounits"], check=True,
                            capture_output=True, text=True, timeout=15)
    return [[cell.strip() for cell in row] for row in csv.reader(result.stdout.splitlines()) if row]


def check_gpu(uuid, gpu_rows, app_rows):
    require(UUID.fullmatch(uuid), "Use the full GPU UUID, not an index")
    require(all(len(row) == 5 for row in gpu_rows), "Unexpected GPU query output")
    matches = [row for row in gpu_rows if row[0] == uuid]
    require(len(matches) == 1, "Selected GPU missing or ambiguous")
    _, name, total, used, temperature = matches[0]
    require("V100" in name and int(total) >= 30000, "Expected a 32GB V100")
    require(all(len(row) == 2 and UUID.fullmatch(row[0]) and row[1].isdigit()
                for row in app_rows), "Cannot establish compute-process state")
    require(not any(row[0] == uuid for row in app_rows), "V100 already has a compute process")
    require(0 <= int(used) <= 512 and 0 <= int(temperature) < 80,
            "V100 not idle/cool enough for qualification")
    return matches[0]


def verify_view(root):
    manifest = json.loads((root / "manifest.json").read_text())
    require(manifest["repo"] == str(REPO), "Run directory belongs to another checkout")
    sources = [Path(p) for p in manifest["sources"]]
    require(all(p.is_dir() and read_only(p) for p in sources), "Read-only source mount missing")
    for view, source in zip(manifest["views"], sources, strict=True):
        require(Path(view).is_dir() and not Path(view).is_symlink(), "Missing/unsafe view")
        for folder, dirs, files in os.walk(view, followlinks=False):
            require(not any((Path(folder) / d).is_symlink() for d in dirs), "Unsafe view directory")
            for name in files:
                path = Path(folder) / name
                if path.is_symlink():
                    target = path.resolve(strict=True)
                    require(target.is_relative_to(source) and read_only(target),
                            f"Unsafe checkpoint link: {path}")
    return manifest


def command(mode, root, settings):
    python = sys.executable
    if mode in ("native", "selective"):
        return [python, "-u", "-m", f"benchmarks.v100_runtime.smoke_{mode}", "--device", "cuda:0"]
    if mode == "probe":
        return [python, "-u", "-c", (
            "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list()); "
            "assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(7,0); "
            "assert torch.version.cuda and torch.version.cuda.startswith('12.'); "
            "assert 'sm_70' in torch.cuda.get_arch_list(); "
            "x=torch.ones((128,128),device='cuda',dtype=torch.float16); "
            "assert (x@x).eq(128).all().item(); torch.cuda.synchronize(); print('SM70 probe passed')")]
    return [python, "-u", "wgp.py", "--offline", "--config", str(root / "config"),
            "--process", str(settings), "--output-dir", str(root / "outputs"),
            "--gpu", "cuda:0", "--attention", "sdpa", "--no-prevent-power-throttling",
            "--no-deepy-scheduler"] + (["--dry-run"] if mode == "dry-run" else [])


def run(args):
    require(args.execute, "GPU operations require explicit --execute on an idle server")
    require(UUID.fullmatch(args.gpu_uuid), "Use the full GPU UUID")
    root = args.run_dir.resolve(strict=True)
    verify_view(root)
    settings = args.settings.resolve(strict=True) if args.settings else None
    if args.action in ("video", "dry-run"):
        # Upstream FFmpeg setup can fetch independently of the model download
        # policy. On Linux require working PATH tools and no local override.
        for binary in ("ffmpeg", "ffprobe"):
            require(not (REPO / "ffmpeg_bins" / binary).exists() and not (REPO / binary).exists(),
                    f"Remove local FFmpeg override from staging checkout: {binary}")
            executable = shutil.which(binary)
            require(executable is not None, f"Install/locate existing {binary} before qualification")
            subprocess.run([executable, "-version"], check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10)
        require(settings is not None and settings.suffix == ".json", "Use one settings JSON")
        data = json.loads(settings.read_text())
        require(isinstance(data, dict) and data.get("model_type") in MODELS, "Use a registered single model")
        require("memory_profile" not in data, "Do not override native Hunyuan profile")
        cfg = json.loads((root / "config/wgp_config.json").read_text())
        manifest = verify_view(root)
        require(cfg["checkpoints_paths"] == [str(root / "scratch-checkpoints"), *manifest["views"]],
                "Unexpected checkpoint paths")
        require(cfg["loras_root"] == str(root / "loras"), "Unexpected LoRA root")
        require(not cfg.get("enabled_plugins") and not cfg.get("preload_model_policy"), "Disable plugins/preload")
        require(cfg.get("transformer_quantization") == "int8", "Expected INT8 selection")
        expected = MODELS[data["model_type"]]
        require(any((Path(p) / expected).is_file() for p in manifest["views"]),
                f"Missing expected primary checkpoint: {expected}")
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=args.gpu_uuid, HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               HF_HOME=str(root / "cache/hf"), TORCH_HOME=str(root / "cache/torch"),
               GRADIO_ANALYTICS_ENABLED="False", HF_HUB_DISABLE_TELEMETRY="1")
    # Existing caches can instead be prepared in this private cache before running.
    # All modes use the same advisory, per-user lock, not a service reservation.
    lock_dir = Path.home() / ".cache/wangp-v100-qualification"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / (args.gpu_uuid + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu = check_gpu(args.gpu_uuid, rows("gpu", "uuid,name,memory.total,memory.used,temperature.gpu"),
                        rows("compute-apps", "gpu_uuid,pid"))
        cmd = command(args.action, root, settings)
        stamp = str(time.time_ns())
        log = root / "logs" / f"{args.action}-{stamp}.log"
        print(f"GPU: {gpu}; log: {log}", flush=True)
        started = time.monotonic()
        with log.open("x") as out:
            result = subprocess.run(cmd, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT)
        record = {"command": cmd, "gpu": gpu, "returncode": result.returncode,
                  "seconds": time.monotonic()-started, "log": str(log),
                  "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                  "overrides": {k:v for k,v in env.items() if k.startswith("WAN2GP_LTX25_")}}
        write_json(root / "logs" / f"{args.action}-{stamp}.json", record)
        print(f"Exit {result.returncode}; inspect log and output; no quality verdict.")
        return result.returncode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--run-dir", type=Path, required=True)
    pp.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    for action in ("probe", "native", "selective", "dry-run", "video"):
        child = sub.add_parser(action)
        child.add_argument("--run-dir", type=Path, required=True)
        child.add_argument("--gpu-uuid", required=True)
        child.add_argument("--execute", action="store_true")
        if action in ("video", "dry-run"):
            child.add_argument("--settings", type=Path, required=True)
        else:
            child.set_defaults(settings=None)
    args = p.parse_args()
    try:
        if args.action == "prepare":
            prepare(args)
            return 0
        return run(args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        p.exit(1, f"Qualification stopped: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
