# V100 unified rebase: integration ledger and feature contract

**Status:** Step 05 — scoped Stage 2 selective FP16 GEMM integrated with Candidate E; CPU tests pass; CUDA build and GPU tests pending.  
**Target branch:** `optimization/v100-upstream-v24`  
**Target:** Tesla V100 PCIe 32 GB (SM70), CUDA 12.8, Ubuntu 24.04, 128 GB host RAM.  
**Recorded:** December 25, 2026 (US Central).

## Immutable source anchors

| Role | Commit |
| --- | --- |
| Common November 12 ancestor | [`c8d47da27023476777a0874300bbc9a4126acca6`](https://github.com/deepbeepmeep/WanGP/commit/c8d47da27023476777a0874300bbc9a4126acca6) |
| Upstream main (v24.01 plus Manager update) | [`339dd1d7e6927d17ec4f2ef5838bf043996b3b58`](https://github.com/deepbeepmeep/WanGP/commit/339dd1d7e6927d17ec4f2ef5838bf043996b3b58) |
| Fork main, production LTX baseline | [`57cf1c4eec3bcba4d20a32a9161cbc94eb2de5c1`](https://github.com/mylordmonkeyman/WanGP/commit/57cf1c4eec3bcba4d20a32a9161cbc94eb2de5c1) |
| Combined Hunyuan + LTX source | [`8ac10df2b2411f840b1a8b5f8c0c70cdb610b347`](https://github.com/mylordmonkeyman/WanGP/commit/8ac10df2b2411f840b1a8b5f8c0c70cdb610b347) |

GitHub comparisons confirm the combined source is 213 commits ahead of fork main, zero behind, and shares its exact tip as merge base. The combined source is 842 commits ahead and 44 behind upstream, with the November 12 common ancestor. The new branch was created directly at the pinned upstream commit, not at either November fork tip.

The source refs are historical anchors, not moving targets. Re-query upstream and redo the inventory if deliberately changing the base before qualification. Preserve all existing branches; no force-push, main update or deployment is part of this step.

## Conflict reconnaissance

Compared full **non-truncated** recursive Git trees at the four pinned commits, excluding directory entries and comparing object SHA plus mode for each path. Counts represent changed, added or removed tracked paths, not commit counts or line counts. Renames count as old and new paths. This avoids the 300-file limit of the GitHub compare endpoint.

| Delta | Changed paths |
| --- | ---: |
| Common ancestor → upstream | 1557 |
| Common ancestor → fork main (LTX) | 251 |
| Fork main → combined Hunyuan branch | 107 |
| Common ancestor → combined fork | 356 |
| Both upstream and combined fork changed from ancestor | 13 |

All overlapping paths (semantic review required; overlap is not necessarily a textual conflict):

- `README.md`
- `mmgp/offload.py`
- `models/hyvideo/diffusion/pipelines/pipeline_hunyuan_video.py`
- `models/hyvideo/modules/models.py`
- `models/hyvideo/vae/hunyuanvideo_15_vae.py`
- `models/ltx2/ltx2_handler.py`
- `models/ltx2/ltx_pipelines/distilled.py`
- `models/ltx2/ltx_pipelines/ti2vid_two_stages.py`
- `shared/attention.py`
- `shared/cli_args.py`
- `shared/kernels/int8_backend.py`
- `shared/qtypes/int8_convrot.py`
- `wgp.py`

Important: upstream `models/hyvideo/hunyuan.py` is not in the overlapping tree delta, but its surrounding dependencies have changed; the native FP16 loader cannot be ported without reviewing those interfaces. Verify the final inventory with a local `git diff` when a Git checkout is available. No local binary patches or separate worktrees were created by the documentation step.

### Integration strategy

Start at upstream and transplant the minimum semantic changes, in focused commits. Do not replay hundreds of research workflow commits, replace overlapping files wholesale, or merge an old branch's entire tree. Retain upstream MMGP, VAE, quantization, chunking, UI/API and model architecture. Cite source commits in the new commits. Keep the ledger current as features are ported.

## Implementation ledger

**Pending** means no code has been ported. **Superseded** means intentionally use upstream's replacement, pending validation. **Deferred** means do not enable by default in the initial release.

| Feature and source | Proposed integration | Status | Acceptance / deviation |
| --- | --- | --- | --- |
| Candidate E SM70: `benchmarks/ltx25_convrot/ltx25_cublas_e.cu`, `shared/kernels/ltx25_cublas_sm70.py` (LTX anchor) | Preserve native source, build/cache and ctypes bindings; use exact SM70 capability. | Ported (03), G1 pending | CUDA 12.8 SM70 build and real dispatch; no permanent expanded FP16 weights. |
| Vector8 cast, FP32 radix-4 Hadamard, fused scale/range/output; `shared/kernels/ltx25_workspace_sm70.py` | Original production math, bounded scratch and stream ownership. | Ported (03), G1 pending | Finite/exceptional-row tests, exact parity for exact-only refactors, no stale scratch. |
| ConvRot native adapter: `shared/qtypes/int8_convrot.py`, `shared/kernels/int8_backend.py`, `models/ltx2/ltx2_handler.py` | Narrow eligible dense hook to current upstream; retain column/row-offset, fused/routed, LoRA and graph-aware APIs. | Integrated (04), G1/G2 pending | Nonzero Candidate E dispatch on LTX and valid fallback on incompatible paths; no double quantization or LoRA. |
| Shape 4096×2048 (both stages) | Retain independent stage opt-outs. | Pending (04) | Prior 15/15 strict per-GEMM failures. Start qualification with both opt-outs on; enable only with documented quality review. |
| `shared/kernels/ltx25_selective_fp16_gemm.py`, `models/ltx2/ltx_pipelines/{distilled,ti2vid_two_stages}.py` | Scoped Stage 2 Quanto FP16 via native call sites and optional thread-local dispatch. | Integrated (05), G1/G2 pending | Stage 1 off, Stage 2 nonzero when eligible, exception cleanup, no leaked process-wide hook. |
| Hunyuan native FP16: `models/hyvideo/{hunyuan.py,checkpoint_formats.py,modules/models.py,diffusion/pipelines/pipeline_hunyuan_video.py}` | Model-scoped FP16 loader, Comfy QKV view adapter, intentional FP32 locks; retain upstream cache, output and mask semantics. | Integrated (06); G0/G2 pending | Actual FP16 transformer weights and activations; preserve legacy BF16, VAE precision and other models. |
| Hunyuan five experimental finetune JSONs and `scripts/hunyuan15_*audit.py` / `scripts/hunyuan15_lora_convert.py` | Retain native 480p/720p T2V/I2V selections, exact checkpoint URLs and matching LightX2V LoRA. | Integrated (06–07); real files pending | Header/key/QKV layout audit against current upstream, correct LoRA alpha/rank, no new quantization or duplicate checkpoints. |
| Model-scoped profile 1 in `wgp.py` and finetune definitions | Default native-FP16 Hunyuan to profile 1; explicit user setting wins. | Integrated (07) | No global profile change or repeat of historical Hunyuan profile sweep. |
| Fixed 384px Hunyuan VAE, `shared/hunyuan15_vae384_default.py` and old VAE tile changes | Use upstream independent, budget-driven streamed encode/decode; legacy flags warn or migrate. | Superseded (08) | Old I2V conditioning drift; no claim of bit-exact old decoder restoration. |
| Upstream LTX VAE, attention kit, Smart/Extreme chunker | Retain upstream; inspect actual activation row/column representations and VAE tiling. | Preserved; CPU integration checks (08); GPU pending | Correct frames/audio, independent memory settings; no global chunker disable. |
| CUDA graph reuse/relocation and MMGP allocation | Retain upstream for supported paths; gate unsafe Candidate E/Quanto captures, use eager for required LTX routes initially. | Scope + per-call gate integrated (08); GPU pending | Verify actual dispatch: capture-time fallback alone is insufficient. Separate future graph-safe port (11). |
| Packed preload P1/P2 (`mmgp/offload.py`, [PR #1](https://github.com/mylordmonkeyman/WanGP/pull/1)) | Reassess current MMGP transfer lifecycle before narrowly adapting. | Deferred (09) | Only if matched workloads show meaningful net gain; exact video/audio and bounded pinned RAM. |
| P4, tiled epilogue, algo2, large-M expansion, 1Cat FlashAttention, Hunyuan P2B MLP divide, legacy profiling/dispatch workflows | Keep original research refs; no production promotion. | Deferred / archival | No established material end-to-end advantage or incomplete quality validation. |

### Non-benchmark, non-workflow source inventory

The following lists are derived from the pinned tree comparison, not an authorization to copy every file. Production CUDA source in the benchmark directory must also be included when implementing Candidate E. Benchmark scripts and CI signals are not wholesale port candidates.

<details><summary>LTX delta (19 paths)</summary>

- `README.md`
- `mmgp/offload.py`
- `models/ltx2/ltx2_handler.py`
- `models/ltx2/ltx_pipelines/distilled.py`
- `models/ltx2/ltx_pipelines/ti2vid_two_stages.py`
- `run_candidate_e_fusions_i2v_241.sh`
- `run_candidate_e_profile_i2v_241.sh`
- `run_ltx25_fp16_i2v_241_3way.sh`
- `run_ltx25_full_pipeline_profile_i2v_241.sh`
- `run_ltx25_selective_fp16_sweep_i2v_241.sh`
- `shared/kernels/int8_backend.py`
- `shared/kernels/ltx25_cublas_sm70.py`
- `shared/kernels/ltx25_cuda_trace_attribution.py`
- `shared/kernels/ltx25_pipeline_profile.py`
- `shared/kernels/ltx25_real_activation_audit.py`
- `shared/kernels/ltx25_selective_fp16_gemm.py`
- `shared/kernels/ltx25_stage_profiler.py`
- `shared/kernels/ltx25_workspace_sm70.py`
- `shared/qtypes/int8_convrot.py`
- `wgp.py`

</details>

<details><summary>Hunyuan delta (23 paths)</summary>

- `README.md`
- `docs/HUNYUAN15_V100_FP16_INVESTIGATION.md`
- `finetunes/hunyuan15_v100_i2v_480_step_fp16_experiment.json`
- `finetunes/hunyuan15_v100_i2v_720_fp16_experiment.json`
- `finetunes/hunyuan15_v100_t2v_480_fp16_experiment.json`
- `finetunes/hunyuan15_v100_t2v_480_lightx2v_4step_fp16_experiment.json`
- `finetunes/hunyuan15_v100_t2v_720_fp16_experiment.json`
- `models/hyvideo/checkpoint_formats.py`
- `models/hyvideo/diffusion/pipelines/pipeline_hunyuan_video.py`
- `models/hyvideo/hunyuan.py`
- `models/hyvideo/modules/models.py`
- `models/hyvideo/vae/hunyuanvideo_15_vae.py`
- `scripts/hunyuan15_checkpoint_audit.py`
- `scripts/hunyuan15_lora_convert.py`
- `scripts/hunyuan15_lora_fp16_range_audit.py`
- `scripts/hunyuan15_remote_header_probe.py`
- `scripts/hunyuan15_remote_t2v_header_probe.py`
- `shared/attention.py`
- `shared/cli_args.py`
- `shared/hunyuan15_fp16_profile.py`
- `shared/hunyuan15_p2b_mlp_policy.py`
- `shared/hunyuan15_p3c_tile_policy.py`
- `shared/hunyuan15_vae384_default.py`
- `wgp.py`

</details>

## Step 02: runtime policy foundation

- `shared/kernels/v100_runtime.py`: immutable validated production configuration, exact logical-device SM70 probe (HIP excluded), explicit model/pipeline/actual checkpoint-format eligibility, ContextVar request and denoising stage scoping, optional request-local counters and stable fallback reasons. Its import does not import Torch, inspect CUDA, set environment variables, or register a global hook.
- `benchmarks/v100_runtime/test_policy.py`: 23 CPU-only tests, verified under Python 3.12.16 via `python -m unittest discover -s benchmarks/v100_runtime -v`; both Python files also compiled successfully. GPU capabilities are mocked; this does not qualify real CUDA behavior.
- The LTX model IDs are the upstream stock `ltx2_25_22B` (two_stage) and `ltx2_25_22B_distilled` (distilled) with actual resolved INT8 ConvRot storage; specialized variants and other precisions are ineligible until qualified. Hunyuan loader eligibility requires native opt-in, a 1.5 T2V/I2V architecture, normalized resolved FP16 dtype and FP16 storage; caller still audits checkpoint contents. It does not parse unrelated LTX environment settings.
- The initial shape opt-outs default to 1 (conservative qualification) for both stages, differing deliberately from the historical fork default. Stage 2 selective FP16 is the only default group; explicit research overrides are parsed, not implicitly activated. Configuration is a lazy process snapshot on first eligible LTX request; invalid or retired flags raise, and explicit hardware flags cannot bypass SM70 or model gates. Historical empty-string aliases are not accepted as silently valid settings.
- Future code enters `request_scope` with a verified model and real device, `denoising_stage` before graph lookup/forward, and supplies actual operand device index, graph/capture/compile/autograd/precision and operand-layout facts to `Execution`. `candidate_e_decision` with no confirmed library availability is preflight only, not ready to launch (`Decision.ready`); implicit missing-native fallback returns a reason, explicit eligible fp32rot fails. Kernel-specific dtype/layout/range/stream validation and native failure logging remain future work. Never retry after a potentially partial launch.
- `requires_eager` is an unregistered predicate for future MMGP integration. A ContextVar is not a concurrency lock; direct Quanto interception must still be serialized/restored or replaced by a scoped hook in step 05. No production dispatcher, pipeline, model defaults, GPU code or CI workflows were changed in step 02.

## Step 03: native Candidate E and bounded workspace

- Ported the pinned LTX source `benchmarks/ltx25_convrot/ltx25_cublas_e.cu` with the original radix-4 rotation, exact vector4/vector8 INT8-to-FP16 casts, power-of-two row guard, FP32 cuBLAS accumulation, exceptional-row FP32 dot product, fused FP16/BF16 output and opt-in shape-specific Algo2. Changed only host handle selection/lifetime (thread-local, device-indexed, shared between algorithms); thread-exit handle destruction may synchronize, but no explicit per-linear host synchronization. The original device arithmetic is unchanged.
- `shared/kernels/ltx25_cublas_sm70.py`: request/stage-scoped eligibility, exact explicit device, actual packed-weight qtype/axis/group/shape/layout/dtype/scale and bias checks, vector alignment, no autograd/compile/capture/replay or strict precision bypass. Caller must furnish the upstream precision policy, graph replay state and producer-stream ordering; this does not install a hook. Binds all native ABI symbols before launch; failures are cached/logged once per library configuration, implicit fallback is prelaunch only, explicit eligible mode errors. Native compile is lazy, offline, locked, SM70 only, and atomically cached by source, resolved nvcc path/version, flags and Torch CUDA version. Explicit supplied libraries must be compatible with this source/ABI. No import-time environment mutation or global phase.
- `shared/kernels/ltx25_workspace_sm70.py`: one default-stream pool per logical GPU; request config determines the retained scratch cap (96 MiB default). Oversize, nondefault or concurrent lease misses use fresh current-stream scratch. Cap excludes transient growth overlap, rotated FP32 activations, cuBLAS internal scratch, and the per-linear transient FP16 weight (at most 128 MiB). External tensors record the consuming stream for allocator lifetime; producer ordering still belongs to caller. The dense Torch Hadamard alternatives are conservatively default-stream-only until their upstream constant cache is qualified on other streams. No persistent FP16 weight copies or shared output views.
- Removed the old global per-stage counters, import-time env parsing and atexit GPU scalar reads. Request-local policy diagnostics exist from step 02; the optional CUDA slow-row count remains available to manual tests (null for production); richer performance/census instrumentation can follow with G1/G4 testing. Both risky 4096×2048 stage opt-outs remain on by default.
- Validation: Python compilation and 37 CPU-only tests (23 policy + 14 native/workspace mocked checks), including bound signatures, missing library caching, implicit/explicit fallback, alignment, capture and lease handling. No Torch or nvcc installed in this execution environment; no CUDA compilation, real numerical result or timing is claimed. New manual synthetic test `python -m benchmarks.v100_runtime.smoke_native --device cuda:0` is intentionally not run automatically; use the actual explicit V100 index when idle. It checks row flags, exceptional/ordinary output and independent output ownership for FP16/BF16; its synthetic 1% relative-L2 threshold is not a checkpoint or video quality gate.
- Step 04 must wire the upstream dense ConvRot and LTX graph/phase scopes carefully; upstream dispatcher, model handlers and pipeline code remain unmodified here.

## Step 04: stock LTX-2.5 dense ConvRot integration

- `models/ltx2/ltx2.py` binds the normal generation pipeline using the exact model ID, base architecture and pipeline kind from the upstream handler, and the actual loaded transformer modules. `shared/kernels/ltx25_integration.py` tags only eligible `QLinearInt8ConvRot` layers with recognized packed INT8/FP32-scale storage and supported group/shape. A BF16 checkpoint, arbitrary renamed model, specialized LTX variant, text encoder or VAE is not tagged merely because its name contains ConvRot. Distinct model instances have distinct identity tokens; runtime context holds only that token, not the module or a tensor. Mixed checkpoint modules not meeting eligibility remain upstream. No loader flags, checkpoint files or model definitions changed.
- `shared/qtypes/int8_convrot.py` calls the narrow `int8_backend.maybe_v100_convrot` adapter only after upstream CPU, prepared/fused and fake-tensor exits and before ordinary dense dispatch. The normal rotation and F.linear, WGPKernels, Kitchen and Triton routes remain in original order when the candidate declines. Row/column/routed/grouped APIs are not replaced. The upstream native-linear LoRA wrapper calls its original forward for the base and applies ordinary additive LoRA deltas itself; the adapter does not add them. Exotic adapter formats, CUDA autocast, graph recording/warmup and compilation conservatively fall through. LoRA math and real dispatch with adapters still need G1/G2 verification.
- Backend selection tracks the upstream user choice: Auto can use Candidate E on eligible SM70 requests; explicit `fp32rot` may opt in with other non-disabled families; Disabled and Preserve Precision (strict) always win, even over explicit Candidate E. No global precision, backend, dtype or environment override.
- The four stock Dev/Distilled denoising loop functions use request-local stage decorators with preserved signatures. Scope begins before the first transformer or graph lookup, resets on exceptions and returns, and does not extend across text encoding, upsampling or VAE decoding. Direct standalone pipeline calls with no verified owner, HDR conversion, upscaler/refiner and other models remain upstream.
- MMGP's existing `register_eager` hook is registered idempotently for verified SM70 generation. It checks candidate policy before capture or cache/replay lookup, with an independent warmup/capture rejection at the adapter. The predicate is stage-scoped; Candidate E off/strict/non-SM70 restores the original graph path. Eager is conservative even when the shape or native library later falls back; avoiding that performance trade-off is deferred to step 08. The future selective path does not disable graphs yet. No MMGP source changes.
- Request summary `[LTX25_SM70]` reports tagged-layer count, policy decisions and successfully enqueued native calls by stage; enqueued is not synchronized GPU completion. No GPU scalar reads or benchmarking at exit.
- Validation: 48 CPU tests (23 policy, 14 native/workspace mocked, 11 new integration tests using extracted backend/qtype functions and mock loader/graph/LoRA objects), plus Python syntax checks. Tested the actual QLinear branch order, stage signature restoration, nested model ownership, packed storage tagging, backend/precision opt-outs, graph warmup/capture and additive-vs-exotic adapter handling. No real checkpoint, Torch, CUDA compiler or GPU is available; no actual runtime/performance claim. Integration has not been deployed. 
- Step 05 is Stage 2 selective FP16 with a scoped Quanto hook or serialized/restored adapter and corresponding eager policy; Stage 1 stays off by default.

## Step 05: selective FP16 Stage 2 integration

- Ported original LTX-2.5 selective GEMM arithmetic to `shared/kernels/ltx25_selective_fp16_gemm.py`: plain BF16 activations, actual INT8 matrix and BF16 per-output-row scale, **BF16 dequantization before** transient FP16 conversion, FP16 GEMM and BF16 output. Original qbytes operator contract verified against pinned upstream `optimum-quanto==0.2.7` ([qbytes_mm.py](https://github.com/huggingface/optimum-quanto/blob/v0.2.7/optimum/quanto/library/qbytes_mm.py), [qbytes.py](https://github.com/huggingface/optimum-quanto/blob/v0.2.7/optimum/quanto/tensor/weights/qbytes.py)). No persistent FP16 weights, no checkpoint mutation. Nonmatching dtype, scale, device, dimensions, subclasses, graph capture, compile, autograd, CUDA autocast and strict/Disabled policies fall back. No global dtype or kernel-family change.
- **Direct (default)** no longer temporarily replaces `torch.ops.quanto.qbytes_mm`. Instead, the existing WanGP native Quanto fallback in `shared/kernels/quanto_int8_inject.py` and native row projection in `shared/kernels/int8_backend.py` call the scoped selector at the existing operator site; compilation retains the original operator directly. Upstream still decides rotation/preparation, scale normalization, selected kernel families, output shape, bias, row offsets, and additive LoRA deltas. INT8 activation/scale paths and explicit protected blockwise call site are not changed by direct mode. If Candidate E already returned a result, the selector never processes that GEMM a second time. If the selected kernel family implements a call without native Quanto, direct mode cannot convert it; actual dispatch count must be measured.
- Scope is the real `X0Model.velocity_model` forward (used by both Dev and Distilled), after the stage decorator from step 04, before MMGP block calls. The loader tags the verified transformer root with its owner identity. ContextVar request/forward/stage identity and host-thread checks isolate nested and unrelated requests; finally restores scope even on exception. No process-wide namespace monkeypatch, no global phase, no serialized process-wide lock. The direct default does not install TorchDispatchMode; explicitly selected `dispatch` mode supports the historical qbytes/mm/addmm experiment using a thread-local mode. A direct config explicitly including mm/addmm uses that mode only for the requested dense operations (hybrid); default op list remains qbytes_mm only. Dense paths restrict to ordinary plain BF16 tensors and supported bias/alpha/beta; unusual layouts/subclasses and in-place/out overloads are not targeted.
- Guard modes `first` (default), `always`, `off`: first check is once **per generation/stage/op/M/N/K**, rather than process lifetime. The first or always mode checks narrowed operands and FP16 result (and final dense addmm output), blocks a failing shape for that request, and calls the original operator. A failed numerical guard only discards a private out-of-place result, never reruns after a CUDA launch exception. No host synchronization on unguarded calls; guarded checks use scalar reads and will affect timing. Finite checks do not detect all underflow/cancellation, and first does not protect against subsequent magnitude spikes. Explicit dense operation experiments are unqualified; use `guard=always` for numerical diagnostics, not benchmark timing.
- MMGP's eager predicate now includes the **actual** selective policy, independent of Candidate E: default Stage 2 stays eager even when Candidate E is off; Stage 1 is unaffected by selective unless explicitly selected. Disabling both routes or choosing strict/Disabled restores upstream graph eligibility. Actual qbytes counts and graph capture/replay require G1/G2 hardware verification.
- Preserve `WAN2GP_LTX25_FP16_GEMM=0`, stage groups, op list, row/dimension thresholds, exact shape allowlist, backend and guard controls parsed in step 02. Legacy global atexit statistics files, dispatch tracer, sham, shape census and per-shape audit flags are **not ported** in this commit; existing request summary emits per-stage enqueue/guard/fallback counts instead, not synchronized completion. Checkpoint-backed numerical/performance audits follow at G1/G4.
- Validation: 63 CPU-only tests (48 previous including updated graph policy test, plus 15 new selector tests of direct/dispatch, BF16 dequant order, per-generation guards, failed-guard native fallback, no retry on launch exceptions, nested/thread isolation, Stage 1 bypass, actual device/scale and scope checks), and Python compilation. No Torch, CUDA compiler or GPU available here; no claim of real numerical correctness, speed or checkpoint compatibility. New manual synthetic `python -m benchmarks.v100_runtime.smoke_selective --device cuda:0` (use explicit real V100 index) verifies actual Quanto direct/dispatch, normal output and first-guard failure/blocked fallback, not a video quality or speed gate. Not run automatically.
- Step 06: port the opt-in native-FP16 Hunyuan 1.5 transformer and checkpoint definitions onto upstream; it must not enter the LTX request scope.

## Step 06: native FP16 Hunyuan 1.5 transformer/checkpoints

- Five historical experimental finetune IDs/URLs retained (Comfy 480p T2V and step-distilled I2V, 720p T2V/I2V, full LightX2V 480p T2V). These are **opt-in, unqualified** definitions, not default replacements. The 720p four-step presets are retained for historical smoke/LoRA use, not represented as base-model quality presets. The LightX2V full checkpoint must independently pass the same actual FP16/layout verification; its storage and compatibility have not been established here. Profile 1 metadata is retained but automatic selection is step 07.
- The selected-definition flag in `get_transformer_dtype` precedes the base architecture dtype policy only for exact 1.5 T2V/I2V. Loader requires a true flag, FP16 transformer dtype, explicit no auto-quantize, no export/quantization, one unsharded safetensors checkpoint and actual selected CUDA SM70. Invalid native requests fail clearly, not silently BF16. Stock Hunyuan, upsamplers, LTX, and other devices/models retain their previous routes; the native loader never enters LTX request scope.
- Header-only preflight checks actual dense F16 storage, exact offsets/file extent, unique keys and no quantization/tied maps. Before MMGP materializes the meta transformer, expanded metadata must match every expected model key and shape; the three-argument MMGP preprocessor checks loaded tensors again and rejects quantized/tied maps. Only exact image/text double-block QKV weights/biases split into Q/K/V views on dim 0. Token refiner QKV and LoRA are not split. Known wrapper prefixes are normalized with collision rejection. Only the complete four unused MeanFlow time_r_in keys are dropped when absent in the expected model and matching corresponding time_in shapes; arbitrary extras/missing/shape-mismatched state is rejected. Strict checking may reject previously accepted checkpoints; actual headers and model layout must be qualified at G0/G2 on the server.
- Retained upstream FP32 numerical locks, mixed-precision latent option, true-caption-length handling, joint CFG/runtime logic, VAE encoding/decoding controls and memory-budgeted streaming. Only seven explicit transformer BF16 cast sites and pipeline transformer/latent/prompt dtype selection are conditional. Text encoder and VAE storage/precision are not overridden. No legacy 384px forced tiles, diagnostics or global dtype changes.
- Header-only offline tool: `python scripts/hunyuan15_checkpoint_audit.py /path/to/candidate.safetensors --native-fp16 --reference /path/to/same_variant_reference.safetensors --require-key-match`. Without reference, it verifies storage metadata only, not model layout. No checkpoint download or materialization.
- Validation: 77 CPU-only tests (63 previous plus 14 new; synthetic safetensors, metadata and mocked tensor views, collision/malformed/quant map and native architecture/device gates, selected-definition dtype policy and precision callsites), Python compilation. No real checkpoint, Torch runtime or V100 inference available here. Numerical overflow/underflow, VAE quality, actual storage and native inference are still unqualified.
- Step 07: integrate LightX2V LoRA conversion/audit and model-scoped MMGP profile 1 with explicit profile override precedence.

## Step 07: LightX2V adapter and model-scoped MMGP profile

- Retain the historical pinned Comfy-Org 480p T2V LightX2V rank-32 LoRA SHA256, unchanged default BF16 storage, offline layout conversion. Exact double-block fused QKV rank factors: replicate A/down, split B/up and bias/full deltas along output rows. Refiner QKV remains fused; canonical WanGP module names are checked against the **chosen** native FP16 base header after Step 06 expansion. Reject missing targets, alias collisions, incomplete/mixed/mismatched ranks, stray alpha, conflicting full and ranked updates, incompatible input projection (upsampler/other architecture), quantized/tied/row-specific adapter metadata, and nonfinite values. Preserve explicit per-module alpha and file-level alpha as supported by current MMGP; absent alpha retains upstream default scaling. No loader monkeypatch, auto-download, auto-activation or base checkpoint modification.
- Converter defaults to pinned source hash; alternate adapters require explicit `--allow-unverified-source` and still pass all structural checks. Optional `--fp16` pre-narrows non-alpha tensors, rejects actual overflow and nonzero-to-zero and counts rounding prior to replication; keeps alpha storage unchanged. It is not arithmetic or mixed-precision equivalence proof, and is not the default. Save to a verified temporary safetensors, check all saved tensors and metadata, publish exclusively without overwriting another file. No persistent duplicate base weights. Range audit scans every local adapter element on CPU, including alpha conservatively, distinguishing theoretical magnitude limits from actual cast overflow, zeroing, subnormal and rounding effects.
- Example commands (existing local paths only, in the normal WanGP environment with Torch/safetensors):
  ```sh
  python scripts/hunyuan15_lora_convert.py /path/to/original_lightx2v_lora.safetensors /path/to/selected_hunyuan15_fp16_base.safetensors /path/to/loras/hunyuan_1_5/lightx2v_wangp.safetensors --report /path/to/new_conversion_report.json
  python scripts/hunyuan15_lora_fp16_range_audit.py --source /path/to/original_lightx2v_lora.safetensors --converted /path/to/loras/hunyuan_1_5/lightx2v_wangp.safetensors --output /path/to/new_range_report.json --require-safe
  ```
  Select the converted adapter in the existing Hunyuan 1.5 LoRA directory (or configured override). Historical experiment: T2V 480p base, adapter multiplier 1.0, 4 steps, CFG 1, flow shift 8. Shape compatibility is not evidence of 720p/I2V cross-model fidelity; separately audit the exact base and qualify on GPU. Full LightX2V distilled checkpoint is still a distinct experimental model, not required for LoRA use.
- Default MMGP profile 1 only for registered native-FP16 Hunyuan 1.5 T2V/I2V video definitions with true opt-in, explicit FP16/no auto-quantize and configured integer default. Both main-slot load (including startup/switch preload) and generation cache comparison use the selected registered definition. Precedence: upstream active main-slot residency hold (preserved safety behavior), explicit per-generation memory_profile, explicit CLI --profile (recover from args.profile because upstream resets force_profile_no), native model default, otherwise ordinary global profile. Non-native, LTX, independent enhancer/extension/upsampler and nonvideo profile calls preserve upstream selection; global defaults untouched. Upstream init_pipe, offload.profile, preload budget and auto-preload flows receive the selected profile normally.
- Validation: 100 CPU-only tests (77 prior + 23 new): actual WGP profile resolver via AST, all five model definitions, CLI reset, explicit overrides/holds, independent scopes, metadata layout and collision checks, matched alpha/rank, NumPy-backed synthetic fused-vs-split scaled update and bias, FP16 overflow/zeroing and per-element range scanner. Python compilation and CLI help checked. No real Torch/safetensors library, adapter or checkpoint available; production serialization, actual MMGP loading, GPU inference, and 480p/720p quality remain G0/G2 work. No server or existing branch modified.
- Step 08: reconcile upstream VAE/streaming/chunking and graph policy, with targeted V100 regression checks; preserve upstream behavior unless supported by evidence.

## Step 08: upstream streamed VAE, chunker and graph-safe integration

- Rechecked the actual old combined Hunyuan branch and the pinned upstream. Old Hunyuan auto selected a 256/192/128 pixel blended tile depending on card capacity; the downstream fork promoted 384 over the 256 auto geometry for specific native-FP16 models. Historical P3C 832x480x33, four-step V100 experiment (old code) measured 34.08 s / 33.09 s median hot E2E and 11.57 s / 10.62 s decode/copy for 256/384, but all decoded H264 frame hashes differed and allocated peak increased from 5.64 to 9.53 GiB; these are historical measurements, not evidence of the new engine's speed or reserve/headroom. The old blended geometry and current streamed path are not interchangeable. Do not re-promote 384 or reset the new encoder, picture and decoder tiles to the same value; no MMGP profile sweep.
- Current Hunyuan VAE uses independent stream_tile (decode), encode_tile (video encode), picture_tile (single image), refreshed by each budget query, exact streamed spatial/causal chunks when applicable and blended/legacy fallback when warranted. SM70 uses the upstream non-Triton cost estimate when the convolution kernels are unavailable (owned Triton path requires SM80+); preserve VAE dtype and the final GPU-to-RAM byte sink, not a full-video FP32 GPU buffer. LTX uses independent decode/encode latent-area limits derived from actual VAE weights and VRAM budget, temporal tiling and bounded RAM writer (256 MiB transfer queue cap, not total video host memory). No VAE math, tiles, audio decoder, or upstream transfer implementation replaced. Avoid a forced fixed tile based on old speed measurements.
- The VAE sizing call previously read logical CUDA device 0 even though the allocator and capability probe use the current device. Read the current logical CUDA device for the card capacity instead, consistent with the later upstream capacity query. This fixes the V100/Quadro logical index mismatch without changing single-device behavior. It applies to all VAE families on a nonzero current logical device; it does not set or force a device, and does not change the upstream allocator's VRAM emulation or budget choices. Explicit selection/visibility and actual current device must be verified on mdsserver.
- Old `--hunyuan15-vae-384` / `--no-hunyuan15-vae-384` accepted only as deprecated compatibility flags, warn and do nothing; old P3C environment flags also warn if requested. Use the upstream VAE Tiling setting / `--vae-config` (0 auto, 1 three quarters, 2 half, 3 one third card), no old “exact 256px” rollback promise. No global chunker override; retain the original Smart Inputs Chunker, Extreme head planning, prepared/fused row/column dispatch and graph key containing the upstream chunker setting. Dense ordinary tensors may use scoped Candidate E or selective FP16 (actual M/N/K validated, including non-contiguous chunk rows); prepared/quantized activation subclasses still fall back. No graph-safe native capture/replay implementation added.
- MMGP's existing per-block eager predicate protected replay/cache lookup, but graph-pool setup (`is_enabled`, `free_buffer`, `pooled`) checks the scope gates earlier, not the per-block predicate. Register a second idempotent scope-level gate using the **same** model/SM70/stage policy so graph-only preparation does not borrow/resume buffers for an eager forward. Keep per-block and operator capture/recording checks as defense in depth. No change to upstream MMGP source, graph keys or caches. The gate is read at outer scope entry when first queried; an active native/selected stage stays conservatively eager until the safe boundary. A cached implicit native library prelaunch failure cannot later execute the kernel in this process: the read-only negative-cache check permits upstream graph reuse at later scope entry if selective is also ineligible. Unknown library state and explicit fp32rot requests remain eager (explicit eligible failure still errors), as do stages with any allowed selective shape. An allowlist containing no shape for a stage no longer disables graphs needlessly. Shapes not knowable at scope entry remain conservatively eager. Disabling both code paths or choosing strict/Disabled restores upstream graph eligibility; this is not a guarantee an upstream graph can capture.
- Verified 9 protected implementation files byte-identical by Git blob SHA against pinned upstream: Hunyuan VAE, LTX video VAE/streaming/tiling, shared VAE tiling, attention/attention_kit, shared VAE kernels, MMGP CUDA graphs. Validation: 115 CPU tests (100 prior + 15), including actual MMGP scope/pooled/free_buffer/block gate logic with mocked graph manager, cached negative status and allowlist, prepared/dense row layouts, independent budgets and current logical device, deprecated flag warnings, NumPy-backed Hunyuan/LTX RAM piece placement, LTX 241-frame order/crop and iterator cancellation, VAE precision/byte sink and chunker preservation. Python syntax checks pass. No real V100, Torch, checkpoint, actual GPU graph capture/replay, output video/audio, or performance measurements here. No claims of numerical parity or speed on the rebased branch.
- Optional P1/P2 remains deferred (step 09). Next core stage 10: qualification/rollout and rollback package. Respect the chosen Hunyuan profile 1, preserve existing checkpoint storage, use staged checkout and authorized idle server only, no automatic workflows or downloads.

## Step 10A: staged deployment and manual qualification package

- Added [V100 deployment runbook](V100_DEPLOYMENT.md) and manual helper
  `scripts/v100_qualify.py`: isolated checkout/venv, read-only backing mounts
  and per-file symlink checkpoint views (no hardlinks, no duplicate model
  weights), explicit UUID-selected idle V100 checks, gated probe/synthetic
  smokes/CLI dry-run/video, private logs and manual acceptance/rollback gates.
  Upstream startup deletes/renames some old checkpoints; never expose the
  writable production checkpoint directories to staging.
- 121 CPU tests pass (115 prior + 6 staging tests); Python compile and CLI help
  pass. No server commands, mount changes, GPU tests, actual checkpoint audits,
  new model downloads, deployment or service changes executed here. Step 10B
  is the actual authorized mdsserver qualification; do not promote before
  G0–G4. Native Hunyuan profile 1 remains fixed, optional steps 09/11 deferred.

## Runtime feature contract (target; scoped Candidate E and selective FP16 integrated)

- Scope model-specific optimization to LTX-2.5 Distilled/Dev INT8 ConvRot and tagged Hunyuan Video 1.5 native-FP16 T2V/I2V. Upstream behavior is authoritative elsewhere; no global dtype or hardware override.
- Candidate E: exact SM70 and supported packed weights, FP32 scales, rotation group, shape, layout and current device; FP32 range correction and exceptional-row fallback. Implicit native build failure falls back/logs once; explicit requested mode fails clearly. No capture, graph replay, unsupported prepared operands or unsafe stream reuse. Keep original checkpoint INT8; no persistent FP16 duplicate.
- Historical Candidate E defaults after qualification: implicit `fp32rot`, `radix4`, `vector8`, direct rotation input, fused output, workspace on and 64–8192 row bounds. Both stage-specific 4096×2048 opt-outs begin conservative as noted above. Algorithm tuning stays off.
- Selective Quanto: Stage 2 only by default (Stage 1 off); first-per-request-shape finite checks are not a universal precision guarantee. Direct mode uses upstream call sites with request/forward-local state instead of a shared operator monkeypatch; the explicit dispatch mode is thread-local.
- Hunyuan: opt-in `hunyuan15_native_fp16: true`, `dtype: fp16`, `auto_quantize: false`, model-scoped profile 1; keep intended FP32 numerical locks and VAE precision separate. Unfuse only Comfy image/text QKV (not token-refiner QKV or LoRA tensors); validate exact layouts on 480p and 720p.
- Current upstream VAE controls, independent encoding/decoding and budget-based streaming are the defaults; do not force legacy 384px behavior.
- WGPKernels native INT8 and SparseGP architecture lists start at SM75. Do not assume imported packages expose native SM70 code. Use measured supported SDPA/fallbacks; no CUDA 13-only kernel dependency for V100.

## Commit sequence and qualification gates

| Step | Scope | State |
| --- | --- | --- |
| 01 | Pin upstream and document V100 feature contract | This commit |
| 02 | Scoped capability, request/stage runtime dispatch and static tests | Implemented and CPU-tested; forward integration pending |
| 03 | Native SM70 Candidate E, build/cache and workspace | Ported; CPU tests pass; GPU build/qualification pending |
| 04 | Upstream ConvRot and model routing | Integrated; CPU tests pass; real dispatch pending |
| 05 | Selective FP16 Stage 2 in LTX Dev/Distilled | Integrated; CPU tests pass; GPU dispatch/quality pending |
| 06 | Native FP16 Hunyuan transformer/checkpoints | Integrated; synthetic metadata/CPU tests pass; real checkpoints and GPU quality pending |
| 07 | LightX2V and model-scoped profile | Integrated; synthetic CPU tests pass; real adapter/runtime qualification pending |
| 08 | Upstream VAE, chunker and safe graph policy integration | Integrated; CPU mock regressions pass; GPU qualification pending |
| 09 | Optional reimplementation P1/P2 | Deferred |
| 10 | Full unified V100 qualification and deployment/rollback package | 10A staging package implemented; 10B real hardware gates pending |
| 11 | Optional graph-safe Candidate E replay | Deferred |

- G0 CPU/static: compile/lint, flag/capability tests, schema/shape/layout audit, unchanged unrelated routes, exception restoration, explicit profile override.
- G1 idle SM70: compile native library, compare real shapes and range guards, row-boundary and fallback tests, true device/stream correctness.
- G2 short video: LTX Distilled and Dev T2V/I2V with matching checkpoint/LoRA (49/73f as appropriate), Hunyuan T2V/I2V 480p/720p 33f, check frames, audio where required, finite outputs and actual dispatch.
- G3 long/mixed: LTX 241f T2V/I2V, Hunyuan 97f after short gates, model switches LTX→Hunyuan→LTX, cancellation/cleanup; escalate longer/resolution cases only with headroom.
- G4 quality/performance: compare pinned old combined fork, stock pinned upstream, candidate off/on when comparable; record exact inputs, model hashes and env, cold/hot timings, VAE/denoise, GPU/device/pinned/host peak, dispatch and quality. Use exact decoded frame/PCM hashes for exact-only changes; assess visible I2V drift, seams, motion, audio and actual fidelity for intentional arithmetic/VAE changes. Proposed 5% regression/2 GiB routine free-VRAM targets are engineering recommendations rather than established user requirements. Do not claim native-FP16 Hunyuan is directly comparable to unsupported stock BF16 or infer current performance from November results.

Use separate staging checkout/venv and existing authorized checkpoint paths, no duplicate model files or automatic extra model downloads. Verify CUDA 12.8, actual Torch SM70 support, device UUID (V100, not Quadro M2000), GPU idle state, temperatures and host health. One shared GPU means serialized benchmarks; disable historical auto-dispatch triggers on this feature branch before introducing manual workflows. Never kill live inference to run tests. No server work until authorized.

## Rollback plan

Keep fork main and combined Hunyuan branch intact. Restore the old service launcher/venv and commit if staging fails; do not delete models, reset user changes, or replace live services without approval. Target feature controls (require process restart when read at import):

- `WAN2GP_LTX25_CUBLAS_E_MODE=off`: turn off Candidate E.
- `WAN2GP_LTX25_FP16_GEMM=0`: turn off selective FP16.
- `WAN2GP_LTX25_E_DISABLE_4096X2048_STAGE1=1` and `WAN2GP_LTX25_E_DISABLE_4096X2048_STAGE2=1`: isolate the risky shape.
- If P1/P2 is eventually ported, `WAN2GP_LTX25_MMGP_PACKED_PRELOAD=0` or independently `WAN2GP_LTX25_MMGP_PACKED_ADAPTIVE8=0`.
- Hunyuan: choose original upstream BF16 definition if appropriate; old combined native-FP16 branch remains the actual rollback for the former FP16/VAE behavior. Do not promise legacy tile flags recreate the old VAE after replacing it.

## Source evidence

- [LTX SM70 defaults and tests](https://github.com/mylordmonkeyman/WanGP/blob/57cf1c4eec3bcba4d20a32a9161cbc94eb2de5c1/benchmarks/ltx25_convrot/SM70_DEFAULT.md)
- [4096×2048 stage-specific flags and quality exception](https://github.com/mylordmonkeyman/WanGP/blob/57cf1c4eec3bcba4d20a32a9161cbc94eb2de5c1/benchmarks/ltx25_convrot/CANDIDATE_E_4096X2048_DEFAULT_STAGE_FLAGS.md)
- [Hunyuan combined branch README](https://github.com/mylordmonkeyman/WanGP/blob/8ac10df2b2411f840b1a8b5f8c0c70cdb610b347/README.md)
- [Hunyuan native FP16 investigation](https://github.com/mylordmonkeyman/WanGP/blob/8ac10df2b2411f840b1a8b5f8c0c70cdb610b347/docs/HUNYUAN15_V100_FP16_INVESTIGATION.md) (initial research status superseded by later live tests)
- [Upstream LTX VAE](https://github.com/deepbeepmeep/WanGP/blob/339dd1d7e6927d17ec4f2ef5838bf043996b3b58/models/ltx2/ltx2.py)
- [Upstream Hunyuan VAE](https://github.com/deepbeepmeep/WanGP/blob/339dd1d7e6927d17ec4f2ef5838bf043996b3b58/models/hyvideo/vae/hunyuanvideo_15_vae.py)
- [Upstream MMGP](https://github.com/deepbeepmeep/WanGP/blob/339dd1d7e6927d17ec4f2ef5838bf043996b3b58/mmgp/README.md)

No claim of successful merged runtime behavior or December benchmark superiority is made by this document.
