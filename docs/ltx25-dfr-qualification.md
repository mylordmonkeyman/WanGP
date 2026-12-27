# Experimental LTX-2.5 DFR spatial pipeline on Volta

Based on Lightricks' DFR spatial stages at
https://github.com/Lightricks/LTX-2/tree/main/packages/ltx-pipelines/src/ltx_pipelines
and the officially published detailing adapter:
https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler

This is a bounded experimental port inside the existing WanGP resident
distilled pipeline, not a second inference engine. It does not modify existing
default generation, MSR modes, quantization, checkpoint files, or Hunyuan.
The qualifying geometry is one 121-frame 832x448 T2V clip at 24 fps.

* Stage 1: 8 ancestral steps at 416x224; generate five additional single-frame
  latent keyframe planes at pixel frames 24, 48, 72, 96 and 120. The detailing
  adapter is disabled.
* Stage 2: native latent 2x upsampler for video and generated planes; append the
  clean half-resolution Stage 1 video as a fixed IC reference with scale 2;
  append the seeded generated slots last, as required by this WanGP version's
  slot layout. Three ancestral refinement steps with the official detailing
  LoRA at strength 0.5. The V100 Stage 2 kernel policy remains in use.
* Return Stage 1 audio as in the reference DFR pipeline.
* `dfr` tests the spatial transformer path with the existing standard VAE.
  That VAE does not receive the final slot planes as separate decoding inputs.
* Optional `dfr-nad` selects existing WanGP NAD decoder config and supplies the
  five final generated planes through DecodeKeyframes for keyframe-aware
  rendering. This needs the NAD checkpoint and could be substantially slower.
* No optional temporal densification or additional spatial epilogue implemented.

The reference's ordering of slots and IC reference is adapted to the older
WanGP implementation, which extracts appended slot tokens via their recorded
range and requires slots to be last. This, device math, and V100 optimized
kernels mean numerical equivalence to official DFR is not claimed.

## Run

Install the official adapter in the qualification configuration's existing
`loras_root/ltx2` directory. The runner checks its safetensors metadata for
reference_downscale_factor=2. For NAD, also make
`ltx-2.5-22b_diffusion_video_vae_bf16.safetensors` available via configured
checkpoints. These models are not included in this branch.

```bash
RUN="$PWD/qualification-unified"
GPU=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/V100/{print $2}')
JOB="$RUN/head2head/market/dfr-$(date +%Y%m%d-%H%M%S)"
python -m scripts.ltx25_msr_stage2_compare \
  --settings "$RUN/head2head-ltx25-market.json" \
  --config "$RUN/config" --output-dir "$JOB" \
  --gpu-uuid "$GPU" --cases dfr --execute
```

Use `--cases dfr dfr-nad` in a new output directory if the NAD checkpoint
is locally available. Optionally add control; previous native-MSR benchmark
control already measures the same prompt and seed. The runner checks exact
8+3 transformer calls, correct LoRA schedules, both five-plane results,
decoder selection, final audio presence, video shape and decodability.
No GPU test has been run in the development workspace.

## Faster Stage 2 candidates (standard VAE)

The initial V100 benchmark measured 199.58 s cold wall clock (39.745 s
Stage 1 and 97.874 s Stage 2 transformer), vs 115.92 s cold control
(34.118 s / 20.738 s). The new cases retain the same five Stage 1 slots,
full clean half-resolution video reference, original audio, IC-LoRA 0.5,
ancestral sampler and normal SM70 dispatch:

| Case | Stage 1 slots | Stage 2 slots | Stage 2 evaluations |
|---|---:|---:|---:|
| dfr | 5 | 5 | 3 |
| dfr-2step | 5 | 5 | 2 |
| dfr-sparse | 5 | 3 | 3 |
| dfr-fast | 5 | 3 | 2 |

Two-step mode preserves the first and last nonzero sigmas and zero endpoint,
omitting the intermediate evaluation (current schedule 0.85, 0.725,
0.4219, 0 becomes 0.85, 0.4219, 0). This is experimental, not a
separately trained two-step schedule. Sparse mode selects slots at pixel
frames 24, 72, 120 only **after** Stage 1, rather than changing Stage 1's
random sequence or base composition. In Stage 2 it removes two 14x26
latent planes (728 video tokens with unit latent patches); it does not
truncate the IC reference. The usual decoder is unchanged, as are
dfr and dfr-nad. The full-resolution slot count and call count are checked
from generation logs. Quality equivalence is not guaranteed, especially
between the retained keyframes.

Recommended first comparison (reuse the already measured dfr.mp4):

```bash
JOB="$RUN/head2head/market/dfr-fast-$(date +%Y%m%d-%H%M%S)"
python -m scripts.ltx25_msr_stage2_compare \
  --settings "$RUN/head2head-ltx25-market.json" \
  --config "$RUN/config" --output-dir "$JOB" --gpu-uuid "$GPU" \
  --cases dfr-2step dfr-fast --execute
```

Optionally run dfr-sparse alone in a fresh directory to isolate the effect
of slot thinning, or dfr for a repeat baseline. Compare face quality,
temporal consistency, motion, background details, and wall time. This
change does not claim any measured speedup before a V100 run.
