# Experimental LTX-2.5 motion-adaptive regeneration (V100)

This standalone qualification tool tests whether temporally giving motion more
frames before regeneration reduces smearing in an existing generated T2V clip.
It does not change normal T2V or I2V, and results are not automatically accepted.

The experimental design is inspired by the general slow/regenerate/recover
idea described by [MAINodes Motion Lab](https://github.com/matlowai/ComfyUI-MAINodes)
and its [LTX adaptation](https://github.com/sillylilithhh/ComfyUI-LTX23-MAINodes).
No source from either GPL repository is incorporated. This is **not** an exact
port of their latent jerk oracle, MSR conditioning, or custom workflow.

## Implementation

* CPU monitor: calculate mean adjacent-frame differences on subsampled decoded
  luma, rank 8-frame groups and allocate a bounded number of doubled frames to
  high-motion groups. Uniform mode tries to double every group within the cap.
  This measures global motion (including camera motion), not facial smear or
  latent jerk. Static clips abstain in adaptive mode. A legal 8k+1 sequence is
  produced by padding the end only.
* Encode both the expanded input and undilated control losslessly in YUV420P
  without audio. Both use identical preprocessing.
* Regenerate each with WanGP's existing **LTX 2.5 Detail Refiner x1**
  (`ltx25_refine*1`), using the existing INT8 ConvRot distilled model and
  INT8 text encoder. This uses the existing Refine Details IC-LoRA, not
  the MSR LoRA. Gentle mode runs three steps; `--rebuild` requests eight.
* Recover the first regenerated frame corresponding to each input frame.
  No optical-flow interpolation or independent face filter. Reject changed
  spatial dimensions, frame rates or frame counts. Remux the **original**
  audio streams without re-encoding; this preserves the soundtrack timing
  but new mouth motion is not guaranteed to be lip-synchronized.
* Neither the original clip nor the existing qualification configuration is
  modified. Outputs, manifest, settings, logs and copied config are isolated
  in a new job directory.

Limits: one CFR video stream, even dimensions, at most 121 source frames,
1280x768 pixel area, at most 241 expanded frames, 49-frame refiner windows
with 17-frame overlap and one tile per model call. These are memory-oriented
bounds, not proof of 32 GB GPU fit or improved facial quality. Source H264
8-bit SDR is the intended test format; HDR and VFR are not qualified.
The CPU mapper does not know the VAE's causal latent alignment. Repeated
frames may induce discontinuities or excessive blur. The cost of additional
refinement should be measured on target hardware.

## Run on mdsserver

From the unified checkout, with the V100 idle:

```bash
cd /opt/ai/wangp-v100-unified
source .venv/bin/activate

RUN="$PWD/qualification-unified"
JOB="$RUN/head2head/market/motion-desmear-$(date +%Y%m%d-%H%M%S)"
SOURCE=$(find "$RUN/head2head/market/ltx25" -maxdepth 1 -type f -name '*.mp4' -print -quit)
test -n "$SOURCE"

# Existing refiner LoRA (download only if missing). The default LTX LoRA
# directory in the qualification config is RUN/loras/ltx2.
LORA=ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors
if [ ! -s "$RUN/loras/ltx2/$LORA" ]; then
    hf download DeepBeepMeep/LTX-2 "$LORA" --local-dir "$RUN/loras/ltx2"
fi

export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export XDG_CACHE_HOME="$RUN/cache"
GPU=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/V100/{print $2}')
sudo nvidia-smi -i "$GPU" -pl 200

python scripts/ltx25_motion_desmear.py prepare \
    --source "$SOURCE" --job "$JOB"

python -u scripts/ltx25_motion_desmear.py run \
    --job "$JOB" --config "$RUN/config" --gpu-uuid "$GPU" --execute
```

Both runs are offline. Check the read-only checkpoint mounts first if
WanGP reports missing weights. If the refiner needs other files, download
only the files reported missing into the existing model directories.
If configuration maps the LTX LoRA directory elsewhere, place the LoRA there.

Compare the original, `control-recovered.mp4` (refinement without dilation)
and `dilated-recovered.mp4`. Check facial consistency throughout the clip,
motion, framing, timing and speech lip synchronization. The control
distinguishes improvement from the LoRA alone versus the temporal treatment.
If gentle mode is too conservative, use a **new** job with `--rebuild` on run;
both control and treatment will receive the same stronger refinement.

`prepare --mode uniform` gives a near-uniform two-frame hold where the cap
allows. `--quantile 0.85` concentrates adaptive dilation. `run --skip-control`
is faster but cannot isolate the dilation contribution. The recovery subcommand
also accepts an externally produced regenerated MP4 with exactly the same
frame count, FPS and dimensions as the expanded input.

## Validation

```bash
python -m unittest discover -s benchmarks/v100_runtime -p test_ltx25_motion_desmear.py -v
```

The CPU tests check frame-budget, motion prioritization, frame-index inverses,
a synthetic ffmpeg lossless round trip with copied AAC audio, and failure for
wrong output length. In a CPU preparation run on the real 121-frame market
sample, the default adaptive plan selected 153 expanded frames. GPU regeneration
and actual image-quality improvement have **not** yet been established. No
production default or kernel policy is changed.
