"""Cold-process A/B comparison of integrated Stage 2 and native Stage 3 MSR."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from shared.utils.ltx25_msr_stage2 import CASES, LORA, MODE_ENV, LATENT_SIGMAS, DFR_CASES, DFR_LORA, DFR_POSITIONS, adapter_for, dfr_stage2_positions, stage2_steps
from scripts import ltx25_motion_desmear as video

MODEL = "ltx2_25_22B_distilled"
CASES_EXPECTED = ("control","all","late")


def settings_for(base, mode):
    if mode not in CASES or (base.get("model_type") != MODEL
            or base.get("video_length")!=121 or base.get("num_inference_steps")!=8
            or base.get("resolution") not in ("832x480","832x448")
            or type(base.get("seed")) is not int or base["seed"]<0
            or base.get("image_mode",0)!=0 or not base.get("prompt")):
        raise ValueError("Expected qualified market-like LTX 2.5 T2V settings")
    forbidden=("activated_loras","image_start","image_end","image_prompt_type",
               "video_prompt_type","audio_prompt_type","custom_sigmas","skip_steps_cache_type",
               "spatial_upsampling","temporal_upsampling","postprocess_audio","overrides",
               "alt_prompt")
    if any(base.get(k) for k in forbidden) or base.get("repeat_generation",1)!=1:
        raise ValueError("Comparison requires unmodified base T2V settings")
    if base.get("config"):
        raise ValueError("Comparison requires the default VAE unless explicitly selected by the case")
    return dict(base,guidance_phases=2,force_fps="24",repeat_generation=1,
                activated_loras=[] if mode=="control" else [adapter_for(mode)],
                loras_multipliers=CASES[mode],output_filename=mode,
                config="vae=NAD Diffusion Decoder" if mode=="dfr-nad" else "")


def verify_log(log,mode):
    expected1="[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]"
    expected2=str([0.5]*stage2_steps(mode)) if mode in DFR_CASES else {"control":"[0.0, 0.0, 0.0]","all":"[1.0, 1.0, 1.0]","late":"[0.0, 1.0, 1.0]","latent":"[0.0, 0.0, 0.0]"}[mode]
    stages = [(1,expected1),(2,expected2)]
    if mode == "latent":
        stages.append((3, str([1.0]*(len(LATENT_SIGMAS)-1))))
        if (log.count(f"sigmas={list(LATENT_SIGMAS)} anchor=first-latent audio=frozen vae_roundtrips=0") != 1
                or log.count("anchor=verified audio=original") != 1):
            raise RuntimeError("Native Stage 3 latent-only completion not verified")
    elif "[LTX25_MSR_LATENT]" in log:
        raise RuntimeError("Unexpected native Stage 3 in a Stage 2/control run")
    if mode in DFR_CASES:
        decoder = "nad-keyframes" if mode == "dfr-nad" else "standard"
        positions2 = dfr_stage2_positions(mode)
        count2 = len(positions2)
        if mode not in ("dfr", "dfr-nad"):
            marker = f"[LTX25_DFR_FAST] stage=2 positions={list(positions2)} steps={stage2_steps(mode)} sigmas="
            if log.count(marker) != 1:
                raise RuntimeError("DFR fast schedule not verified")
            sigmas = json.loads(log.split(marker, 1)[1].splitlines()[0])
            if (len(sigmas) != stage2_steps(mode)+1 or sigmas[-1] != 0
                    or not all(a > b for a,b in zip(sigmas,sigmas[1:]))):
                raise RuntimeError("DFR fast sigma geometry invalid")
        for marker in (f"[LTX25_DFR] stage=1 positions={list(DFR_POSITIONS)}",
                       "[LTX25_DFR] stage=1 planes=5 verified",
                       f"[LTX25_DFR] stage=2 reference=half-res downscale=2 seeded_planes={count2} sampler=ancestral",
                       f"[LTX25_DFR] stage=2 planes={count2} verified decode={decoder} audio=stage1"):
            if log.count(marker) != 1:
                raise RuntimeError(f"DFR marker not verified: {marker}")
    elif "[LTX25_DFR]" in log:
        raise RuntimeError("Unexpected DFR outside DFR comparison")
    for phase,schedule in stages:
        if log.count(f"[LTX25_MSR_STAGE2_TEST] case={mode} stage={phase} schedule={schedule}")!=1:
            raise RuntimeError(f"{mode}: stage {phase} schedule not verified")
    if "Queue completed: 1/1 tasks" not in log or "[ERROR]" in log:
        raise RuntimeError(f"{mode}: generation failed")
    counts = re.findall(r"transformer pass([123]): ([0-9.]+)s \((\d+) calls\)",log)
    expected_counts = [("1","8"),("2",str(stage2_steps(mode)))]
    if mode == "latent":
        expected_counts.append(("3", str(len(LATENT_SIGMAS)-1)))
    if [(stage,n) for stage,_,n in counts] != expected_counts:
        raise RuntimeError(f"{mode}: expected transformer calls {expected_counts}; found {counts}")
    return {f"stage{stage}_transformer_seconds":float(seconds) for stage,seconds,_ in counts}


def run_case(job,base,config,mode,uuid):
    case=job/mode
    case.mkdir()
    out=case/"render"
    out.mkdir()
    cfg=case/"config"
    shutil.copytree(config,cfg)
    p=case/"settings.json"
    video.write_json(p,settings_for(base,mode))
    env={k:v for k,v in os.environ.items() if not k.startswith("WAN2GP_LTX25_MSR_")}
    env.update({MODE_ENV:mode,"CUDA_VISIBLE_DEVICES":uuid,
                "WAN2GP_LTX2_BENCH_TRANSFORMER":"1"})
    start=time.monotonic()
    with (case/"generation.log").open("w") as log:
        args=[sys.executable,"-u","wgp.py","--offline","--config",str(cfg),
              "--process",str(p),"--output-dir",str(out),"--gpu","cuda:0",
              "--profile","1","--attention","sdpa","--no-prevent-power-throttling",
              "--no-deepy-scheduler"]
        with subprocess.Popen(args,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors="replace") as proc:
            for line in proc.stdout:
                print(line,end="",flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise RuntimeError(f"{mode}: generation process failed")
    wall=time.monotonic()-start
    timing=verify_log((case/"generation.log").read_text(),mode)
    mp4s=list(out.glob("*.mp4"))
    if len(mp4s)!=1:
        raise RuntimeError(f"{mode}: expected exactly one generated video")
    info=video.probe(mp4s[0],limit=121)
    if info!=dict(width=832,height=448,frames=121,fps="24",audio_streams=1):
        raise RuntimeError(f"{mode}: unexpected video format: {info}")
    video.run_command(["ffmpeg","-v","error","-xerror","-i",mp4s[0],"-f","null","-"])
    shutil.copyfile(mp4s[0],job/f"{mode}.mp4")
    result=dict(mode=mode,wall_seconds=wall,source_info=info,**timing)
    video.write_json(case/"benchmark.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--gpu-uuid",required=True)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=CASES_EXPECTED)
    a=parser.parse_args()
    if not a.execute or not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}",a.gpu_uuid):
        parser.error("Explicit --execute and full GPU UUID required")
    if len(set(a.cases)) != len(a.cases):
        parser.error("Duplicate comparison cases")
    base=json.loads(a.settings.read_text())
    settings_for(base,"control")
    cfg=a.config.resolve(strict=True)
    config=json.loads((cfg/"wgp_config.json").read_text())
    if config.get("enabled_plugins") or config.get("preload_model_policy"):
        parser.error("Use a qualification config with plugins/preload disabled")
    if any(mode in DFR_CASES for mode in a.cases):
        from safetensors import safe_open
        lora_path = Path(config.get("loras_root", "loras")) / "ltx2" / DFR_LORA
        if not lora_path.is_file():
            parser.error(f"DFR detailing adapter not found: {lora_path}")
        with safe_open(str(lora_path), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
        if str(metadata.get("reference_downscale_factor", "")) != "2":
            parser.error(f"DFR requires reference_downscale_factor=2 in adapter metadata; got {metadata.get('reference_downscale_factor')!r}")
    results=[]
    job=a.output_dir.resolve()
    job.mkdir(parents=True,exist_ok=False)
    for mode in a.cases:
        results.append(run_case(job,base,cfg,mode,a.gpu_uuid))
        video.write_json(job/"benchmark.json",results)
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
