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
