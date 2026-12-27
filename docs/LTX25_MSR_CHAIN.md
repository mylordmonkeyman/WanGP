# Experimental single-process T2V + adaptive MSR

Set `WAN2GP_LTX25_MSR_CHAIN=1` for a WanGP CLI `--process` run only.
It first generates the original T2V using the normal model and original
settings, then builds three overlapping adaptive raw MSR windows and runs
the ordinary same-model LoRA-equipped queue without leaving the process.
The original file is retained; the final result is
`msr-adaptive-chained.mp4`. The original audio is remuxed without re-encoding.
No change to the default inference path or the two-step MSR schedule.

This experiment is intentionally bounded to one seeded 121-frame LTX 2.5
distilled T2V clip, 832x480 or 832x448 request, 8 source steps, 24 fps
with audio. Use an empty output directory and config with
keep_models_loaded=true, keep_loras_loaded="on", no enabled plugins or preload.
Set the source output_filename to "msr-source". The standard MSR LoRA must
already be present in the configured LoRA directory; use offline mode.

The initial queue retains the model and defers final RAM-cache release.
The follow-up uses the existing LoRA lifecycle, exact anchor routing,
73-frame adaptive budget, raw RGB input and two-step Euler ancestral
MSR schedule. It deliberately retains the original encoded MP4 boundary
for comparison fidelity; it is not yet an in-memory denoising-stage
integration or a merged checkpoint. It verifies reuse of the original
model object via weak reference; confirm exactly one Loading Model marker
in the log, three MSR regeneration markers, and successful queues.

The benchmark JSON contains source-generation, preparation, MSR queue,
recovery and total wall times. Compare the latter three against the prior
178.425 s adaptive MSR-only benchmark, not the end-to-end total.
The original generated clip may differ from the historic source even
with the same seed. Compare output quality visually before adoption.
CPU tests do not establish CUDA behavior, runtime savings or quality.
