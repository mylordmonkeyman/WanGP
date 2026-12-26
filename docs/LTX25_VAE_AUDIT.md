# LTX-2.5 distilled VAE audit

The audit is off by default. Set WAN2GP_LTX25_VAE_AUDIT_DIR to a new
directory for a single two-stage SDR 22B distilled generation. The regular
decode runs first, and the audit saves a short middle latent excerpt before
the normal decoder consumes the latent. It then decodes the exact excerpt
via a whole-frame streamed single tile and the conventional decoder. If
the configured spatial tile budget might split the frame, it also compares
that path. No output frame from the ordinary generation is replaced.

WAN2GP_LTX25_VAE_AUDIT_LATENTS defaults to 2 (9 decoded frames).
Use 1 for a one-frame test, including 1280x704. Two-latent tests are capped
at a spatial area of 832x480, and all tests at 1280x704. The conservative
CUDA free-memory guard is 12 GiB for two latent frames and 8 GiB for one.
These bounds are not a guarantee against OOM; errors are reported and the
audit does not deliberately abort the normal output. Keep the usual GPU
power limit and avoid parallel GPU workloads.

The directory contains latent.pt, streamed-NNN.png, direct-NNN.png,
optional configured-NNN.png, and metrics.json (including byte-domain PSNR
and absolute differences). A missing or incomplete audit must not be
interpreted as agreement. The excerpt begins with reset temporal context
in both paths, so compare the two audit outputs with each other, not
as exact corresponding frames of the full video.

Run CPU tests with:

    python -m unittest discover -s benchmarks/v100_runtime -p 'test_ltx25_vae_compare.py' -v

The GPU path and memory guard require qualification on the target server.
