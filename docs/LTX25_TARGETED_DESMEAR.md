# Experimental targeted LTX-2.5 motion regeneration

This is an optional accelerator for the standalone
[LTX-2.5 motion de-smear experiment](LTX25_MOTION_DESMEAR.md), not a change to
ordinary T2V or I2V. Rather than refining all the original frames, it chooses
one 24-frame high-motion interval, includes up to 8 frames of original context
on each side, doubles only core frames, and pads the resulting clip to the
legal 8k+1 grid. The existing GPU-qualified 3-step Detail Refiner processes
that clip. Exact frame selection restores the segment's timing; context
frames are discarded, and only the target interval is blended-into the
original. A raised-cosine 4-frame fade inside each internal boundary avoids
abrupt repaired/unrepaired changes. Pixels outside the core are preserved in
the lossless YUV420P output and source audio is remuxed without recoding.

The motion metric remains a decoded-luma proxy, not a latent jerk oracle
or a facial-smear detector. An optional normalized ROI can restrict scoring
to a manually chosen part of the image; crop-free regeneration still processes
the full spatial frame. Explicit `--start-frame` bypasses the motion selector.
A one-interval limit prevents repeated model loads in this first experiment.
The existing full-clip experiment is unchanged.

On the original 121-frame market sample, the default CPU planner selected
source frames [40,64), context [32,72), and 65 expanded frames, versus 153
in the prior full-clip run. Refiner tail padding/windowing may change its
actual GPU workload; do not treat the 57.5% reduction in submitted frames as a
measured runtime speedup. CPU tests validate index inversion, blended
boundaries, no exterior edits, valid ROI behavior and exact identity round
trip including audio-stream preservation. Visual quality and GPU runtime are
not yet qualified for this segmented approach.

## Server test

Ensure the existing Refine Details IC-LoRA and INT8 model files are present.
On the experimental branch, from the checkout:

```bash
cd /opt/ai/wangp-v100-unified
source .venv/bin/activate
RUN="$PWD/qualification-unified"
JOB="$RUN/head2head/market/targeted-desmear-$(date +%Y%m%d-%H%M%S)"
SOURCE=$(find "$RUN/head2head/market/ltx25" -maxdepth 1 -name '*.mp4' -print -quit)
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export XDG_CACHE_HOME="$RUN/cache"
GPU=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/V100/{print $2}')
sudo nvidia-smi -i "$GPU" -pl 200

python -m scripts.ltx25_targeted_desmear prepare --source "$SOURCE" --job "$JOB"
python -u -m scripts.ltx25_targeted_desmear run --job "$JOB" \
    --config "$RUN/config" --gpu-uuid "$GPU" --execute
```

Compare `targeted-recovered.mp4` with original and previous full adaptive
de-smear in the repaired interval (roughly 1.67–2.67s for market).
Inspect transitions and all other frames; exterior frames are intentionally
unaltered, so this mode will not improve other defective faces. The actual
regeneration log is `segment/dilated.log`. To target another interval,
create a fresh job and supply `--start-frame` (zero-based). Use
`--roi X0 Y0 X1 Y1` to focus the motion proxy on a fixed normalized rectangle,
e.g. a manually located subject. `--core` (8, 16, 24, 32), `--context`
(0–16) and `--fade` allow experimentation within a maximum 97-frame
expanded segment. Use `--rebuild` at run only to opt into the slower
8-step refiner. No default model/config changes are made.

CPU tests:

```bash
python -m unittest discover -s benchmarks/v100_runtime -p 'test_ltx25_targeted_desmear.py' -v
```
