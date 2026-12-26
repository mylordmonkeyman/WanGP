# Step 10A — staging and qualification on mdsserver

Candidate: `optimization/v100-upstream-v24` (upstream v24.01,
`339dd1d7e6927d17ec4f2ef5838bf043996b3b58`). Step 08 runtime:
`a8878207557b13a2909e46ab47fe7259c2201dc1`. This is a manual runbook,
not a deployment or proof of GPU performance. Do not modify the old installation,
services, Git branches or checkpoint storage during qualification. Steps 09/11
remain optional and deferred; do not sweep Hunyuan MMGP profiles.

## 1. Inspect, stage and preserve rollback

On mdsserver, identify the active WanGP checkout, venv, launcher/service, config,
existing model roots, LoRA roots and caches. Record the old commit, working-tree
status, exact service command and Python environment locally (do not share secrets).
Inspect via `nvidia-smi`, `nvidia-smi -L`, `nvcc --version`, `free -h`,
`df -h`. Do not stop or kill existing inference. The V100 PCIe 32GB is SM70,
not the Quadro M2000; use its full UUID, not an assumed GPU index.

Example **new, unused** staging location (adjust ownership/path to your server):

```bash
STAGE="$HOME/wangp-v100-stage"
git clone --single-branch --branch optimization/v100-upstream-v24 \
  https://github.com/mylordmonkeyman/WanGP.git "$STAGE"
cd "$STAGE"
git rev-parse HEAD
git status --short
# Set OLD_PY to the actual, working WanGP Python, not the LLM engine's Python.
"$OLD_PY" -m pip freeze > "$HOME/wangp-old-venv-packages.txt"
"$OLD_PY" -c 'import sys,torch; print(sys.version,torch.__version__,torch.version.cuda,torch.cuda.get_arch_list())'
"$OLD_PY" -m venv "$STAGE/.venv"
source "$STAGE/.venv/bin/activate"
```

The venv starts empty. Reuse the known-good CUDA 12.x Torch, torchvision and
torchaudio wheels from a local wheelhouse if available; constrain all three to
their tested compatible exact versions. Verify actual SM70 code, not just
driver/toolkit version; never blindly follow upstream CUDA 13 or newer-GPU
wheel advice. CUDA toolkit 12.8 and Torch cu126 can coexist if their runtime
and native build actually work. Install remaining pinned `requirements.txt`
in *this venv only*, using an explicit reviewed constraints file and wheel
sources. Review direct URL dependencies: even pip --no-index does not disable
direct URL fetches. Network package installation needs separate approval if
the wheels are not cached. Do not install another model. Check `pip check`,
FFmpeg/ffprobe on PATH, TorchCodec import/decode and nvcc before proceeding.
If the selected current dependencies cannot coexist with a working SM70
Torch build, stop and resolve the compatibility issue rather than upgrade
the old environment. Capture `pip freeze`, CUDA/compiler versions and Git SHA.

## 2. Reuse existing weights safely (no copies or hardlinks)

Upstream startup can remove obsolete checkpoints or rename aliases; passing
the original writable directory directly as a checkpoint root is unsafe.
Expose **only existing checkpoint directories**, not the whole live checkout,
through dedicated Linux read-only bind mounts. These mounts require authorized
sudo; do not remount the original directory or touch its permissions. Example:

```bash
# Set OLD_CKPTS to the verified absolute existing checkpoint directory.
RO="$HOME/wangp-v100-models-ro"
mkdir "$RO"
sudo mount --bind "$OLD_CKPTS" "$RO"
sudo mount -o remount,bind,ro "$RO"
findmnt -T "$RO" -o TARGET,SOURCE,OPTIONS
RUN="$HOME/wangp-v100-qualification-01"
python scripts/v100_qualify.py prepare --run-dir "$RUN" --checkpoints "$RO"
```

Repeat for each distinct model root and pass all read-only mount locations
after --checkpoints, in priority order. The helper refuses writable roots,
symlink source files/directories and existing run directories. It creates
real private directories with **file symlinks** into the read-only mount,
so a legacy unlink or rename affects only private entries and in-place
writes to backing files fail. It fails on writable nested mounts. If the
existing layout already uses symlinks, manually identify its real model roots
and mount them separately; do not bypass the safety check. If preparation
fails, inspect the partial directory and retry with a new run directory.
Avoid shared mutable cache directories. Review private config and inventory;
main weights must be directly visible under one configured checkpoint root.
Missing ancillary weights, tokenizer, audio VAE, upsampler, LoRA or text
encoder are blockers, not permission to download. If they already exist
elsewhere, mount their actual roots read-only too, preserving relative layout.
A private HF cache is used; existing needed HF cache assets can be provisioned
as read-only views after reviewing their layout, not by hardlinking or
writing into the current installation. Do not assume all resources are cached.
The offline flags cover normal model/HF downloads, not an OS network firewall;
for strict isolation use an administrator-approved network isolation policy.
FFmpeg setup is separate; the runner requires working existing PATH binaries
and rejects local FFmpeg overrides in the stage. No live cache/queue/config
is copied. Put only audited, authorized adapters into the private LoRA tree
(e.g. file symlinks to read-only mounted LoRA artifacts); no LoRA is required
for the initial Hunyuan baseline.

## 3. G0 — CPU checks and integrity

```bash
python -m unittest discover -s benchmarks/v100_runtime -p 'test_*.py' -v
python scripts/hunyuan15_checkpoint_audit.py \
  "$RUN/checkpoints-0/hunyuanvideo1.5_480p_t2v_fp16.safetensors" --native-fp16
```

Run the metadata audit for each actual native base, including 720p, step-distilled
and optional full LightX2V. Compare key sets with an authorized matching
reference only if available; different key layouts require explicit investigation.
Use the conversion and range audit tools from Step 07 for each selected LoRA/base
pair; no global adapter casting or unqualified 720p reuse. Capture main/ancillary
checkpoint paths, sizes and SHA256 (streamed; expensive). Verify registered
model names and INT8 ConvRot variants, version of Quanto/MMGP, clean checkout,
and every required artifact. No synthetic test proves real model compatibility.

## 4. G1 — explicit idle V100 only

```bash
GPU=GPU-REPLACE-WITH-ACTUAL-V100-UUID
python scripts/v100_qualify.py probe --run-dir "$RUN" --gpu-uuid "$GPU" --execute
python scripts/v100_qualify.py native --run-dir "$RUN" --gpu-uuid "$GPU" --execute
python scripts/v100_qualify.py selective --run-dir "$RUN" --gpu-uuid "$GPU" --execute
```

The helper checks full UUID, 32GB V100, no compute process, at most 512 MiB
used and temperature below 80C; conservative initial operational thresholds,
not validated performance limits. It serializes cooperating processes with a
per-user GPU lock and exposes only that UUID to CUDA. This is advisory:
reserve an idle maintenance window and coordinate with other GPU services;
the check cannot prevent unrelated jobs starting afterward. Probe validates
Torch 12.x, SM70, FP16 matrix multiply and one visible card. Smoke tests are
synthetic, not video quality proof. Native build requires the local CUDA
toolkit and compiler. Preserve logs, including fallback/error causes; do not
silently treat an unavailable native library as G1 pass. No GPU jobs start
without explicit invocation and --execute.

## 5. G2 — short generation matrix

Create individual JSON settings files (one registered model per file), either
from known-good saved settings reviewed against this revision or from the
example below. No queue, plugin, upsampling, enhancement, forced global dtype,
forced VAE geometry or profile override. Start with the pinned defaults plus
these task fields; the Dev default uses the distilled_8_steps_ancestral solver
and explicit guidance fields in its upstream definition. Do not confuse that
default Dev workflow with a full high-CFG Dev quality comparison.

| Model ID | Resolution / frames | Baseline |
| --- | --- | --- |
| ltx2_25_22B_distilled | 1024x576 / 49 then 73 | 8 steps, compare optimizations off/on |
| ltx2_25_22B | 1024x576 / 49 then 73 | upstream Dev default 8-step workflow, off/on |
| hunyuan15_v100_t2v_480_fp16_experiment | 832x480 / 33 | 30 steps, CFG 6, shift 5 |
| hunyuan15_v100_i2v_480_step_fp16_experiment | 832x480 / 33 | 8 steps, CFG 1, shift 5 |
| hunyuan15_v100_t2v_720_fp16_experiment | 1280x720 / 33 | base 30 steps, CFG 6, shift 9 |
| hunyuan15_v100_i2v_720_fp16_experiment | 1280x720 / 33 | base 30 steps, CFG 6, shift 7 |
| hunyuan15_v100_t2v_480_lightx2v_4step_fp16_experiment | 832x480 / 33 | optional distinct full distilled model, 4 steps, CFG 1, shift 8 |

Test LTX each in T2V and I2V. 720p base baseline explicitly uses the upstream
base settings instead of the historical experimental 4-step LoRA preset;
test the latter separately only with an audited matched LoRA. Native Hunyuan
must resolve profile 1 without --profile or per-task memory_profile;
do not profile sweep. Example short T2V JSON:

```json
{
  "model_type": "hunyuan15_v100_t2v_480_fp16_experiment",
  "prompt": "A red sailboat on a calm lake, gentle camera pan, daylight.",
  "negative_prompt": "",
  "seed": 20261225,
  "resolution": "832x480",
  "video_length": 33,
  "num_inference_steps": 30,
  "guidance_scale": 6,
  "flow_shift": 5,
  "image_mode": 0,
  "image_prompt_type": "",
  "video_prompt_type": "",
  "activated_loras": [],
  "loras_multipliers": "",
  "skip_steps_cache_type": "",
  "spatial_upsampling": "",
  "temporal_upsampling": ""
}
```

For I2V use a fixed existing authorized image, absolute path in `image_start`,
and `image_prompt_type: "S"`. Match resolution and prompt to the actual image.
For LTX use the same seed, text, reference image and solver across controls;
use an explicit audio-bearing prompt and verify the generated audio stream.
Dry-run validates the task and may initialize CUDA/other startup resources;
it is not a pure CPU test.

```bash
python scripts/v100_qualify.py dry-run --run-dir "$RUN" --gpu-uuid "$GPU" --settings "$CASE" --execute
python scripts/v100_qualify.py video --run-dir "$RUN" --gpu-uuid "$GPU" --settings "$CASE" --execute
```

For LTX, run a fresh process each time under the same inputs:
- both off: WAN2GP_LTX25_CUBLAS_E_MODE=off WAN2GP_LTX25_FP16_GEMM=0
- Candidate E only: WAN2GP_LTX25_CUBLAS_E_MODE=fp32rot WAN2GP_LTX25_FP16_GEMM=0
- selective only: WAN2GP_LTX25_CUBLAS_E_MODE=off WAN2GP_LTX25_FP16_GEMM=1
- defaults: unset both variables and any old WAN2GP_LTX25 tuning overrides.
The stage-specific 4096x2048 safeguards remain enabled. Record actual routing,
not merely env flags. Use eager compile disabled initially; only after a known
baseline, compare current upstream CUDA Graph configuration in a fresh
private run (do not promise candidate capture/replay).

Validate new unique output with ffprobe and full decode (not just exit code):
```bash
ffprobe -v error -count_frames -show_streams -show_format -of json "$VIDEO"
ffmpeg -v error -xerror -i "$VIDEO" -f null -
```
Check actual expected resolution/frames (document any model temporal
alignment), audio when expected, durations, visible drift/seams/motion,
finite model diagnostics, actual routing/fallbacks in logs, and no OOM.
Keep the exact settings JSON and outputs per case. CLI starts a fresh
process, so it is a **cold** test; repeated CLI runs are not hot timings.
A zero exit code is not a quality verdict.

## 6. G3/G4 — scale, qualify, then roll out separately

After short gates: LTX 241f T2V/I2V, Hunyuan 97f, and same-process
LTX→Hunyuan→LTX switches plus cancellation/restart using the isolated UI or
queue on an approved idle server. Test the ordinary pinned upstream models
and the original combined branch as separate baselines, under identical
inputs when supported. Do not treat BF16 stock Hunyuan as the same native
FP16 experiment. Record 1 cold + at least 3 hot measurements per comparable
case, denoise/decode/encode/total time, allocated/reserved and sampled device
VRAM, host/pinned memory, thermals, output quality and routing. Suggested
engineering targets: no unexplained >5% median regression, >=2 GiB free
VRAM routine headroom; not contractual or measured yet. Record exact
decoded frame/PCM hashes when exact parity is expected; otherwise inspect
quality and compare quantitative error alongside human review.

| Gate | Evidence required | Status |
| --- | --- | --- |
| G0 | CPU tests, actual checkpoint/adapter audits, env lock | CPU suite only |
| G1 | Actual SM70 build, probe, native/selective smoke logs | Pending |
| G2 | Short case JSON/logs/video/audio and routing | Pending |
| G3 | Long/mixed/switch/cancellation/headroom | Pending |
| G4 | Old fork/upstream/feature controls, cold/hot quality and speed | Pending |

Sample record per case: Git SHA, Torch/CUDA/compiler/driver, GPU UUID, checkpoint
and adapter SHA256, full settings and config snapshot, feature flags, output
path/ffprobe report, peak memory and temperature, dispatch counters, cold/hot
timings, observations, PASS/FAIL/BLOCKED reason. The helper records command,
device, exit code, duration, commit and LTX overrides; the operator must attach
the other evidence. No automatic promotion or benchmark scheduling.

## 7. Abort / rollback

A missing artifact, non-finite output, unsupported wheel, failure, unexpected
dispatch, active competing process, OOM or quality regression blocks promotion.
Stop only your qualification process normally (Ctrl-C); never kill the other
service. Keep logs. Isolate LTX feature flags first; Hunyuan rollback is the
old combined branch/launcher, not the retired 384px VAE flag. Leave staging
separate until all gates pass and a deliberate, separately authorized cutover
is agreed. If a future cutover fails, restore the recorded original launcher,
venv, configuration and commit; no model deletion or reset necessary.
After staging is no longer needed and all jobs are stopped, unmount just the
new read-only mounts (`sudo umount "$RO"`); this leaves original files
untouched. Retain logs and rollback installation until acceptance.
