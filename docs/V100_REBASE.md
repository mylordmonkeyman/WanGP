# V100 unified rebase: integration ledger and feature contract

**Status:** Step 01 — upstream anchor and implementation contract; no runtime features ported or GPU tests run.  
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
| Candidate E SM70: `benchmarks/ltx25_convrot/ltx25_cublas_e.cu`, `shared/kernels/ltx25_cublas_sm70.py` (LTX anchor) | Preserve native source, build/cache and ctypes bindings; use exact SM70 capability. | Pending (03) | CUDA 12.8 SM70 build and real dispatch; no permanent expanded FP16 weights. |
| Vector8 cast, FP32 radix-4 Hadamard, fused scale/range/output; `shared/kernels/ltx25_workspace_sm70.py` | Original production math, bounded scratch and stream ownership. | Pending (03) | Finite/exceptional-row tests, exact parity for exact-only refactors, no stale scratch. |
| ConvRot native adapter: `shared/qtypes/int8_convrot.py`, `shared/kernels/int8_backend.py`, `models/ltx2/ltx2_handler.py` | Narrow eligible dense hook to current upstream; retain column/row-offset, fused/routed, LoRA and graph-aware APIs. | Pending (04) | Nonzero Candidate E dispatch on LTX and valid fallback on incompatible paths; no double quantization or LoRA. |
| Shape 4096×2048 (both stages) | Retain independent stage opt-outs. | Pending (04) | Prior 15/15 strict per-GEMM failures. Start qualification with both opt-outs on; enable only with documented quality review. |
| `shared/kernels/ltx25_selective_fp16_gemm.py`, `models/ltx2/ltx_pipelines/{distilled,ti2vid_two_stages}.py` | Scoped Stage 2 Quanto FP16 hook with serialization, restoration and upstream call sites. | Pending (05) | Stage 1 off, Stage 2 nonzero when eligible, exception cleanup, no leaked process-wide hook. |
| Hunyuan native FP16: `models/hyvideo/{hunyuan.py,checkpoint_formats.py,modules/models.py,diffusion/pipelines/pipeline_hunyuan_video.py}` | Model-scoped FP16 loader, Comfy QKV view adapter, intentional FP32 locks; retain upstream cache, output and mask semantics. | Pending (06) | Actual FP16 transformer weights and activations; preserve legacy BF16, VAE precision and other models. |
| Hunyuan five experimental finetune JSONs and `scripts/hunyuan15_*audit.py` / `scripts/hunyuan15_lora_convert.py` | Retain native 480p/720p T2V/I2V selections, exact checkpoint URLs and matching LightX2V LoRA. | Pending (06–07) | Header/key/QKV layout audit against current upstream, correct LoRA alpha/rank, no new quantization or duplicate checkpoints. |
| Model-scoped profile 1 in `wgp.py` and finetune definitions | Default native-FP16 Hunyuan to profile 1; explicit user setting wins. | Pending (07) | No global profile change or repeat of historical Hunyuan profile sweep. |
| Fixed 384px Hunyuan VAE, `shared/hunyuan15_vae384_default.py` and old VAE tile changes | Use upstream independent, budget-driven streamed encode/decode; legacy flags warn or migrate. | Superseded (08) | Old I2V conditioning drift; no claim of bit-exact old decoder restoration. |
| Upstream LTX VAE, attention kit, Smart/Extreme chunker | Retain upstream; inspect actual activation row/column representations and VAE tiling. | Preserved at base; integration gate pending (08) | Correct frames/audio, independent memory settings; no global chunker disable. |
| CUDA graph reuse/relocation and MMGP allocation | Retain upstream for supported paths; gate unsafe Candidate E/Quanto captures, use eager for required LTX routes initially. | Preserved at base; integration gate pending (08) | Verify actual dispatch: capture-time fallback alone is insufficient. Separate future graph-safe port (11). |
| Packed preload P1/P2 (`mmgp/offload.py`, [PR #1](https://github.com/mylordmonkeyman/WanGP/pull/1)) | Reassess current MMGP transfer lifecycle before narrowly adapting. | Deferred (09) | Only if matched workloads show meaningful net gain; exact video/audio and bounded pinned RAM. |
| P4, tiled epilogue, algo2, large-M expansion, 1Cat FlashAttention, Hunyuan P2B MLP divide, legacy profiling/dispatch workflows | Keep original research refs; no production promotion. | Deferred / archival | No established material end-to-end advantage or incomplete quality validation. |

### Non-benchmark, non-workflow source inventory

The following lists are derived from the pinned tree comparison, not an authorization to copy every file. Production CUDA source in the benchmark directory must also be included when implementing Candidate E. Benchmark scripts and CI signals are not wholesale port candidates.

<details><summary>LTX delta (91 paths)</summary>

- `.github/workflows/ltx25-241frame-i2v-cuda-gemm-profile.yml`
- `.github/workflows/ltx25-candidate-e-cutoff-sweep-v100.yml`
- `.github/workflows/ltx25-candidate-e-default-4096x2048-flags.yml`
- `.github/workflows/ltx25-candidate-e-maxm-241-v100.yml`
- `.github/workflows/ltx25-candidate-e-minm-abba-v100.yml`
- `.github/workflows/ltx25-candidate-e-weight-inventory-v100.yml`
- `.github/workflows/ltx25-candidate-pilot.yml`
- `.github/workflows/ltx25-cast-microbench.yml`
- `.github/workflows/ltx25-cast-width-sweep.yml`
- `.github/workflows/ltx25-cast8-abba.yml`
- `.github/workflows/ltx25-cast8-radix4-preflight.yml`
- `.github/workflows/ltx25-cleanup-73f-bitexact-v100.yml`
- `.github/workflows/ltx25-cpu-static-smoke.yml`
- `.github/workflows/ltx25-cublaslt-heuristic.yml`
- `.github/workflows/ltx25-cuda-kernel-attribution-v100.yml`
- `.github/workflows/ltx25-cuda-trace-attribution-static.yml`
- `.github/workflows/ltx25-default-config-diagnostic.yml`
- `.github/workflows/ltx25-dev-fp16-stage-default-v100.yml`
- `.github/workflows/ltx25-dev-lora8-inventory.yml`
- `.github/workflows/ltx25-dev-lora8-recover-video.yml`
- `.github/workflows/ltx25-dev-lora8-t2v73.yml`
- `.github/workflows/ltx25-distilled-bar73-stage-shape-v100.yml`
- `.github/workflows/ltx25-distilled-bar73-stage2-both-abba-v100.yml`
- `.github/workflows/ltx25-distilled-excluded-shape-audit.yml`
- `.github/workflows/ltx25-distilled-extra-shape49-abba.yml`
- `.github/workflows/ltx25-distilled-fixed64-excluded-shape-abba.yml`
- `.github/workflows/ltx25-distilled-maxm241-abba.yml`
- `.github/workflows/ltx25-distilled-minm49-abba.yml`
- `.github/workflows/ltx25-distilled-stock49-reference-psnr.yml`
- `.github/workflows/ltx25-e-fusions-abba.yml`
- `.github/workflows/ltx25-flat-mm-existing-video-gate.yml`
- `.github/workflows/ltx25-fp16-i2v-3way-script-check.yml`
- `.github/workflows/ltx25-fp16-m51-expanded-real-t2v.yml`
- `.github/workflows/ltx25-fp16-m51-microbench.yml`
- `.github/workflows/ltx25-fp16-shape-census.yml`
- `.github/workflows/ltx25-fused-int8-wmma-probe.yml`
- `.github/workflows/ltx25-gemm-algo-sweep.yml`
- `.github/workflows/ltx25-gemm-algo2-abba.yml`
- `.github/workflows/ltx25-gemm-live-sweep.yml`
- `.github/workflows/ltx25-gemm-parameter-matrix-v100.yml`
- `.github/workflows/ltx25-hadamard-microbench.yml`
- `.github/workflows/ltx25-hadamard-video-metrics.yml`
- `.github/workflows/ltx25-i2v-script-lint.yml`
- `.github/workflows/ltx25-i2v33-stock-e-fp16-v100.yml`
- `.github/workflows/ltx25-large-m-candidate-e-tile-pilot.yml`
- `.github/workflows/ltx25-nad-t2v73-two-model.yml`
- `.github/workflows/ltx25-neg04-t2v73-once.yml`
- `.github/workflows/ltx25-nonquanto-gemm-microbench-v100.yml`
- `.github/workflows/ltx25-original-upstream-stock-i2v33.yml`
- `.github/workflows/ltx25-profile-i2v-script-lint.yml`
- `.github/workflows/ltx25-publish-comparison-videos.yml`
- `.github/workflows/ltx25-quality-1024.yml`
- `.github/workflows/ltx25-recovered-clips-upload.yml`
- `.github/workflows/ltx25-release-ab-recover-v100.yml`
- `.github/workflows/ltx25-release-i2v241-rerun-v100.yml`
- `.github/workflows/ltx25-release-walltime-ab-v100.yml`
- `.github/workflows/ltx25-rot-direct-v100.yml`
- `.github/workflows/ltx25-runner-interruption-diagnostic.yml`
- `.github/workflows/ltx25-runtime-batch.yml`
- `.github/workflows/ltx25-selective-fp16-dispatch-trace.yml`
- `.github/workflows/ltx25-selective-fp16-gemm-sweep-lint.yml`
- `.github/workflows/ltx25-selective-fp16-real-t2v-smoke.yml`
- `.github/workflows/ltx25-selective-fp16-t2v-static.yml`
- `.github/workflows/ltx25-selective-fp16-v100-preflight.yml`
- `.github/workflows/ltx25-stage-support.yml`
- `.github/workflows/ltx25-t2v-73-241-fourway-v100.yml`
- `.github/workflows/ltx25-t2v-i2v-gemm-profiler-v100.yml`
- `.github/workflows/ltx25-t2v241-fourway-recovery-v100.yml`
- `.github/workflows/ltx25-v100-smoke.yml`
- `.github/workflows/ltx25-video-comparison.yml`
- `.github/workflows/ltx25-whole-pipeline-profile-lint.yml`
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

<details><summary>Hunyuan delta (69 paths)</summary>

- `.github/workflow-triggers/hunyuan15-final-i2v720-retry.txt`
- `.github/workflow-triggers/hunyuan15-fourway-smoke-run.txt`
- `.github/workflow-triggers/hunyuan15-native-profile-default-run.txt`
- `.github/workflow-triggers/hunyuan15-p0-kernel-run.txt`
- `.github/workflow-triggers/hunyuan15-p0-run.txt`
- `.github/workflow-triggers/hunyuan15-p1b-balanced-run.txt`
- `.github/workflow-triggers/hunyuan15-p1b-run.txt`
- `.github/workflow-triggers/hunyuan15-p2a-run.txt`
- `.github/workflow-triggers/hunyuan15-p2b-mlp-run.txt`
- `.github/workflow-triggers/hunyuan15-p2c-run.txt`
- `.github/workflow-triggers/hunyuan15-p3b-presets-run.txt`
- `.github/workflow-triggers/hunyuan15-p3c-custom-run.txt`
- `.github/workflow-triggers/hunyuan15-p3d-balanced-run.txt`
- `.github/workflow-triggers/hunyuan15-p4-attention-events-run.txt`
- `.github/workflow-triggers/hunyuan15-p5-attention-layout-run.txt`
- `.github/workflow-triggers/v100-stop-now.txt`
- `.github/workflows/hunyuan15-checkpoint-headers.yml`
- `.github/workflows/hunyuan15-fourway-smoke-recover.yml`
- `.github/workflows/hunyuan15-fp16-source-check.yml`
- `.github/workflows/hunyuan15-lightx2v-t2v4-v100.yml`
- `.github/workflows/hunyuan15-lora-convert-v100.yml`
- `.github/workflows/hunyuan15-lora-fp16-range-audit.yml`
- `.github/workflows/hunyuan15-lora-preconverted-fp16-ab-v100.yml`
- `.github/workflows/hunyuan15-p0-cpu.yml`
- `.github/workflows/hunyuan15-t2v-cached-walltime-v100.yml`
- `.github/workflows/hunyuan15-v100-720p-fp16-stage.yml`
- `.github/workflows/hunyuan15-v100-fourway-inventory.yml`
- `.github/workflows/hunyuan15-v100-fourway-vae384-smoke.yml`
- `.github/workflows/hunyuan15-v100-fp16-bar-smoke.yml`
- `.github/workflows/hunyuan15-v100-fp16-p0-hot.yml`
- `.github/workflows/hunyuan15-v100-i2v720-final-retry.yml`
- `.github/workflows/hunyuan15-v100-native-profile-default.yml`
- `.github/workflows/hunyuan15-v100-p0-kernel-profile.yml`
- `.github/workflows/hunyuan15-v100-p1b-balanced.yml`
- `.github/workflows/hunyuan15-v100-p1b.yml`
- `.github/workflows/hunyuan15-v100-p2a-seqlens.yml`
- `.github/workflows/hunyuan15-v100-p2b-mlp.yml`
- `.github/workflows/hunyuan15-v100-p2c-latent-io.yml`
- `.github/workflows/hunyuan15-v100-p3b-presets.yml`
- `.github/workflows/hunyuan15-v100-p3c-custom.yml`
- `.github/workflows/hunyuan15-v100-p3d-balanced.yml`
- `.github/workflows/hunyuan15-v100-p4-attention-events.yml`
- `.github/workflows/hunyuan15-v100-p5-attention-layout.yml`
- `.github/workflows/hunyuan15-v100-reboot-diagnostic.yml`
- `.github/workflows/v100-stop-now.yml`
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

## Runtime feature contract (target, not yet implemented)

- Scope model-specific optimization to LTX-2.5 Distilled/Dev INT8 ConvRot and tagged Hunyuan Video 1.5 native-FP16 T2V/I2V. Upstream behavior is authoritative elsewhere; no global dtype or hardware override.
- Candidate E: exact SM70 and supported packed weights, FP32 scales, rotation group, shape, layout and current device; FP32 range correction and exceptional-row fallback. Implicit native build failure falls back/logs once; explicit requested mode fails clearly. No capture, graph replay, unsupported prepared operands or unsafe stream reuse. Keep original checkpoint INT8; no persistent FP16 duplicate.
- Historical Candidate E defaults after qualification: implicit `fp32rot`, `radix4`, `vector8`, direct rotation input, fused output, workspace on and 64–8192 row bounds. Both stage-specific 4096×2048 opt-outs begin conservative as noted above. Algorithm tuning stays off.
- Selective Quanto: Stage 2 only (Stage 1 off); first-per-shape finite checks are not a universal precision guarantee. Restore the direct hook in finally; if no request-local supported upstream hook exists, serialize the scope and explicitly reject unsafe concurrency.
- Hunyuan: opt-in `hunyuan15_native_fp16: true`, `dtype: fp16`, `auto_quantize: false`, model-scoped profile 1; keep intended FP32 numerical locks and VAE precision separate. Unfuse only Comfy image/text QKV (not token-refiner QKV or LoRA tensors); validate exact layouts on 480p and 720p.
- Current upstream VAE controls, independent encoding/decoding and budget-based streaming are the defaults; do not force legacy 384px behavior.
- WGPKernels native INT8 and SparseGP architecture lists start at SM75. Do not assume imported packages expose native SM70 code. Use measured supported SDPA/fallbacks; no CUDA 13-only kernel dependency for V100.

## Commit sequence and qualification gates

| Step | Scope | State |
| --- | --- | --- |
| 01 | Pin upstream and document V100 feature contract | This commit |
| 02 | Scoped capability, request/stage runtime dispatch and static tests | Pending |
| 03 | Native SM70 Candidate E, build/cache and workspace | Pending |
| 04 | Upstream ConvRot and model routing | Pending |
| 05 | Selective FP16 Stage 2 in LTX Dev/Distilled | Pending |
| 06 | Native FP16 Hunyuan transformer/checkpoints | Pending |
| 07 | LightX2V and model-scoped profile | Pending |
| 08 | Upstream VAE, chunker and safe graph policy integration | Pending |
| 09 | Optional reimplementation P1/P2 | Deferred |
| 10 | Full unified V100 qualification and deployment/rollback package | Pending |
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
