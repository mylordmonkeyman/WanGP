# LTX-2.5 native latent MSR (Candidate 2)

Experimental qualification only. Normal generation and Candidate 1 are unchanged
unless the existing qualification environment variable selects `latent`.

## Algorithm

1. Perform ordinary two-stage distilled T2V (8 first-stage and 3 second-stage
   transformer evaluations); the MSR LoRA has zero multiplier throughout both.
2. Reuse the final full-resolution latent and the resident transformer/context.
   The original first causal latent frame is fixed by upstream latent-index
   conditioning. The original audio latent is cloned for frozen conditioning;
   the original audio state is retained for output.
3. Enable LTX-2.5-Licon-MSR-V1 at strength 1 for two Euler ancestral steps with
   sigmas `[0.725, 0.421875, 0.0]`, as in the prior two-step MSR schedule.
   Independently seed the Stage 3 initial and ancestral noise streams; reuse
   the high-resolution Stage 2 V100 kernel policy.
4. Check finite latents, unchanged shape and exact latent anchor; decode video
   and original audio once at the end of normal pipeline execution.

This does NOT reproduce the current automatic ROI MSR's temporal holds, face
tracking, overlap blending or per-window RGB VAE encoding. It operates on the
original full 121-frame latent at 832x448, so there is no intermediate encode,
decode or video file. The first anchor is fixed in latent space, not a guarantee
of pixel-identical decoded first frames. Higher strength noise can change
composition, identity, movement and synchronization with original audio.
The two additional full-frame steps might be slower than anticipated. V100
runtime/quality/VRAM are unqualified until the server benchmark completes.

## Benchmark

Run from the tested unified checkout with the existing offline qualification
config, checkpoint view, and MSR LoRA. The original comparison tool now takes
`--cases control latent`; the default remains `control all late`.

```bash
RUN="$PWD/qualification-unified"
GPU=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/V100/{print $2}')
JOB="$RUN/head2head/market/native-msr-$(date +%Y%m%d-%H%M%S)"
python -m scripts.ltx25_msr_stage2_compare \
  --settings "$RUN/head2head-ltx25-market.json" \
  --config "$RUN/config" --output-dir "$JOB" \
  --gpu-uuid "$GPU" --cases control latent --execute
```

Outputs are `control.mp4`, `latent.mp4`, `benchmark.json` and per-case
settings/logs. The runner checks 8+3+2 calls for the native experiment versus
8+3 for control, exact adapter schedules, latent completion markers, audio,
video shape, frame count and decodability. Both are cold Python processes;
wall timings include startup and load overhead. Compare with the prior
`all.mp4` and `current-auto-msr.mp4` (previously about 129 and 200 seconds,
respectively). Do not promote based on speed alone: inspect matching frames
and continuous playback for eye/mouth smearing, identity drift, temporal
artifacts, the background and audio alignment. No changes to existing models,
default profiles, or the previous automatic MSR branch are required.
