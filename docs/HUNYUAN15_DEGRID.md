# Hunyuan 1.5 phase degrid

The native FP16 LightX2V 480p T2V experimental model uses a CPU-only
8×8 phase-lattice filter on decoded RGB video bytes before subsequent
WanGP postprocessing and encoding. It defaults to strength 1.0 for this
specific model; other Hunyuan 1.5 models remain off unless explicitly enabled.
No other model family or still image is affected.

Set the process-wide environment variable WAN2GP_HUNYUAN15_DEGRID_STRENGTH
to a number between 0 and 1 (inclusive). Examples:

    WAN2GP_HUNYUAN15_DEGRID_STRENGTH=0 python wgp.py ...
    WAN2GP_HUNYUAN15_DEGRID_STRENGTH=0.5 python wgp.py ...

An unset variable uses the model-specific default. The generation log
prints [HY15_DEGRID] phase correction strength=1 when applied.
No separate encode or postprocessing command is required. The original
standalone YUV diagnostic remains available:

    python scripts/hunyuan15_degrid.py --method phase --input input.mp4 --output-dir corrected --strengths 1

The runtime uses the same phase estimator, with a common RGB channel
offset to approximate the validated luma-domain correction without
unnecessary YUV encoding. It can soften phase-coherent genuine detail and
does not establish the underlying cause of the model's grid. The default
was validated visually on one 480p dog prompt; broader quality and integrated
GPU qualification remain pending. To reproduce unfiltered benchmarks,
explicitly set the strength to zero.
