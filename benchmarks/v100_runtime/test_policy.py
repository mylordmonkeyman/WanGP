"""CPU-only unit tests for the standalone SM70 policy, no Torch required.

Run: python -m unittest discover -s benchmarks/v100_runtime -v
Load the file directly; WanGP's shared package installs Triton helpers on import.
"""
import asyncio
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[2] / "shared/kernels/v100_runtime.py"
spec = importlib.util.spec_from_file_location("wangp_v100_policy_test", MODULE)
policy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = policy
spec.loader.exec_module(policy)


class FakeTorch:
    def __init__(self, *, hip=None, available=True, current=1):
        self.version = SimpleNamespace(hip=hip)
        self.cuda = self
        self.available = available
        self.current = current
        self.capabilities = {0: (7, 5), 1: (7, 0), 2: (8, 0), 3: (5, 2)}
        self.probes = []

    def device(self, value):
        kind, _, index = value.partition(":")
        return SimpleNamespace(type=kind, index=int(index) if index else None)

    def is_available(self):
        return self.available

    def current_device(self):
        return self.current

    def get_device_capability(self, index):
        self.probes.append(index)
        if index not in self.capabilities:
            raise RuntimeError("invalid CUDA index")
        return self.capabilities[index]


DEV = policy.Model("ltx2_25_22B", "ltx2_25_22B", "two_stage", "int8_convrot")
DISTILLED = policy.Model("ltx2_25_22B_distilled", "ltx2_25_22B", "distilled", "int8_convrot")
HY = policy.Model("custom_native", "hunyuan_1_5_i2v", checkpoint_format="fp16",
                  native_hunyuan_fp16=True, transformer_dtype="fp16")
SAFE = policy.Execution("cuda", 1, capturing=False, replaying=False, compiling=False,
                        grad_enabled=False, approximate_allowed=True, operands_supported=True)


def candidate(state=SAFE, **kwargs):
    return policy.candidate_e_decision(state, **({"m": 64, "n": 2048, "k": 2048,
                                                    "native_available": True} | kwargs))


def selective(state=SAFE, **kwargs):
    return policy.selective_fp16_decision(state, **({"op": "qbytes_mm", "m": 64,
                                                      "n": 2048, "k": 2048} | kwargs))


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.torch = FakeTorch()
        self.cfg = policy.RuntimeConfig.from_env({})

    def scope(self, model=DEV, device="cuda:1", config=None, diagnostics=None):
        return policy.request_scope(model, device, config=self.cfg if config is None else config,
                                    diagnostics=diagnostics, torch_api=self.torch)

    def tearDown(self):
        self.assertIsNone(policy.current_request())
        self.assertIsNone(policy.current_stage())
        policy.process_config.cache_clear()

    def test_cpu_import_does_not_import_torch_or_probe_cuda(self):
        self.assertNotIn("torch", vars(policy))
        self.assertEqual(self.torch.probes, [])

    def test_requested_device_not_gpu_zero_or_current(self):
        self.assertTrue(policy.inspect_device("cuda:1", torch_api=self.torch).sm70)
        self.assertFalse(policy.inspect_device("cuda:0", torch_api=self.torch).sm70)
        self.assertFalse(policy.inspect_device("cuda:2", torch_api=self.torch).sm70)
        self.assertFalse(policy.inspect_device("cuda:3", torch_api=self.torch).sm70)
        self.assertEqual(self.torch.probes, [1, 0, 2, 3])

    def test_bare_cuda_resolves_current_logical_index(self):
        self.torch.current = 2
        info = policy.inspect_device("cuda", torch_api=self.torch)
        self.assertEqual(info.index, 2)
        self.assertFalse(info.sm70)
        self.assertEqual(self.torch.probes, [2])

    def test_non_cuda_hip_and_missing_cuda_are_ineligible(self):
        for name in ("cpu", "mps"):
            self.assertFalse(policy.inspect_device(name, torch_api=self.torch).sm70)
        for fake in (FakeTorch(hip="6.0"), FakeTorch(available=False)):
            self.assertFalse(policy.inspect_device("cuda:1", torch_api=fake).sm70)
            self.assertEqual(fake.probes, [])
        self.assertFalse(policy.inspect_device("cuda:99", torch_api=self.torch).sm70)

    def test_exact_model_pipeline_and_checkpoint_identity(self):
        self.assertTrue(DEV.ltx)
        self.assertTrue(DISTILLED.ltx)
        for model in (replace(DEV, model_type="ltx2_25_22B_msr"),
                      replace(DISTILLED, model_type="ltx2_25_22B_distilled_nvfp4"),
                      replace(DEV, architecture="ltx2_22B"), replace(DEV, pipeline="distilled"),
                      replace(DEV, checkpoint_format="bf16"), replace(DEV, checkpoint_format="")):
            self.assertFalse(model.ltx)
            with self.scope(model), policy.denoising_stage("stage2"):
                self.assertEqual(candidate().reason, "model")

    def test_hunyuan_native_scope_is_opt_in_and_exact_fp16(self):
        device = policy.inspect_device("cuda:1", torch_api=self.torch)
        self.assertTrue(policy.native_hunyuan_eligible(HY, device))
        self.assertTrue(policy.native_hunyuan_eligible(replace(HY, architecture="hunyuan_1_5_t2v"), device))
        for model in (replace(HY, architecture="hunyuan_1_5_upsampler"),
                      replace(HY, native_hunyuan_fp16=False), replace(HY, transformer_dtype="bf16"),
                      replace(HY, checkpoint_format="int8")):
            self.assertFalse(policy.native_hunyuan_eligible(model, device))
        self.assertFalse(policy.native_hunyuan_eligible(HY, policy.Device("cuda", 0, (8, 0))))
        with self.scope(HY), policy.denoising_stage("stage2"):
            self.assertEqual(candidate().reason, "model")

    def test_no_stale_scope_or_default_stage(self):
        self.assertEqual(candidate().reason, "no_request")
        with self.scope():
            self.assertEqual(candidate().reason, "outside_denoising")
            self.assertFalse(policy.requires_eager(approximate_allowed=True))
            with policy.denoising_stage("stage1"):
                self.assertTrue(candidate().eligible)
            self.assertEqual(candidate().reason, "outside_denoising")
        self.assertEqual(candidate().reason, "no_request")

    def test_nested_request_and_exception_restore(self):
        with self.scope(), policy.denoising_stage("stage1"):
            original = policy.current_request()
            with self.assertRaisesRegex(ValueError, "cancel"):
                with self.scope(HY):
                    self.assertIsNone(policy.current_stage())
                    with policy.denoising_stage("stage2"):
                        raise ValueError("cancel")
            self.assertIs(policy.current_request(), original)
            self.assertEqual(policy.current_stage(), "stage1")
            self.assertTrue(candidate().eligible)

    def test_invalid_stage_or_no_request(self):
        with self.assertRaises(RuntimeError), policy.denoising_stage("stage1"):
            pass
        with self.scope():
            with self.assertRaises(ValueError), policy.denoising_stage("stage3"):
                pass

    def test_async_request_context_isolation(self):
        async def scoped(model, stage):
            with self.scope(model), policy.denoising_stage(stage):
                await asyncio.sleep(0)
                return policy.current_request().model, policy.current_stage(), candidate().eligible
        async def both():
            return await asyncio.gather(scoped(DEV, "stage1"), scoped(HY, "stage2"))
        self.assertEqual(asyncio.run(both()), [(DEV, "stage1", True), (HY, "stage2", False)])

    def test_all_execution_fallbacks(self):
        with self.scope(), policy.denoising_stage("stage2"):
            for changed, reason in [
                ({"device_type": "cpu"}, "operation_device"),
                ({"device_index": 0}, "operation_device"),
                ({"device_index": None}, "operation_device"),
                ({"capturing": True}, "graph_or_compile"),
                ({"replaying": True}, "graph_or_compile"),
                ({"compiling": True}, "graph_or_compile"),
                ({"grad_enabled": True}, "autograd"),
                ({"approximate_allowed": False}, "precision_policy"),
                ({"operands_supported": False}, "operands"),
            ]:
                state = replace(SAFE, **changed)
                self.assertEqual(candidate(state).reason, reason)
                self.assertEqual(selective(state).reason, reason)

    def test_explicit_flags_cannot_enable_other_devices(self):
        config = policy.RuntimeConfig.from_env({"WAN2GP_LTX25_CUBLAS_E_MODE": "fp32rot",
                                                "WAN2GP_LTX25_FP16_GEMM": "1"})
        with self.scope(device="cuda:0", config=config), policy.denoising_stage("stage2"):
            self.assertEqual(candidate(native_available=False).reason, "device")
            self.assertEqual(selective().reason, "device")

    def test_shape_and_row_boundaries(self):
        with self.scope(), policy.denoising_stage("stage2"):
            for m in (64, 8192):
                self.assertTrue(candidate(m=m).eligible)
            for m in (63, 8193):
                self.assertEqual(candidate(m=m).reason, "rows")
            for n, k in policy.CANDIDATE_SHAPES - {policy.RISKY_SHAPE}:
                self.assertTrue(candidate(n=n, k=k).eligible)
            self.assertEqual(candidate(n=4097).reason, "shape")
            self.assertEqual(candidate(m=True).reason, "shape")

    def test_risky_shape_is_conservative_and_independent(self):
        for stage in ("stage1", "stage2"):
            with self.scope(), policy.denoising_stage(stage):
                self.assertEqual(candidate(n=4096, k=2048).reason, "risky_shape_opt_out")
        cfg = policy.RuntimeConfig.from_env({"WAN2GP_LTX25_E_DISABLE_4096X2048_STAGE1": "0"})
        with self.scope(config=cfg), policy.denoising_stage("stage1"):
            self.assertTrue(candidate(n=4096, k=2048).eligible)
        with self.scope(config=cfg), policy.denoising_stage("stage2"):
            self.assertEqual(candidate(n=4096, k=2048).reason, "risky_shape_opt_out")

    def test_implicit_missing_library_fallback_and_preflight(self):
        with self.scope(), policy.denoising_stage("stage1"):
            result = candidate(native_available=None)
            self.assertEqual(result.reason, "preflight_only")
            self.assertTrue(result.eligible)
            self.assertFalse(result.ready)
            self.assertTrue(candidate(native_available=True).ready)
            self.assertEqual(candidate(native_available=False).reason, "native_unavailable")
            self.assertTrue(candidate(native_available=True).eligible)

    def test_explicit_missing_library_raises_only_when_eligible(self):
        cfg = policy.RuntimeConfig.from_env({"WAN2GP_LTX25_CUBLAS_E_MODE": "fp32rot"})
        with self.scope(config=cfg), policy.denoising_stage("stage1"):
            self.assertEqual(candidate(m=1, native_available=False).reason, "rows")
            self.assertEqual(candidate(replace(SAFE, capturing=True), native_available=False).reason, "graph_or_compile")
            with self.assertRaisesRegex(RuntimeError, "native library unavailable"):
                candidate(native_available=False)

    def test_disable_flags_are_independent(self):
        cfg = policy.RuntimeConfig.from_env({"WAN2GP_LTX25_CUBLAS_E_MODE": "off",
                                            "WAN2GP_LTX25_FP16_GEMM": "0"})
        with self.scope(config=cfg), policy.denoising_stage("stage2"):
            self.assertEqual(candidate().reason, "disabled")
            self.assertEqual(selective().reason, "disabled")
            self.assertFalse(policy.requires_eager(approximate_allowed=True))

    def test_stage2_default_and_shape_families(self):
        with self.scope(), policy.denoising_stage("stage1"):
            self.assertEqual(selective().reason, "stage_group")
        with self.scope(), policy.denoising_stage("stage2"):
            for n, k in ((2048, 2048), (8192, 2048), (2048, 8192)):
                self.assertTrue(selective(n=n, k=k).eligible)
            self.assertEqual(selective(op="mm").reason, "operation")
            self.assertEqual(selective(k=63).reason, "shape")

    def test_explicit_group_and_exact_allowlist(self):
        cfg = policy.RuntimeConfig.from_env({"LTX25_FP16_GEMM_GROUPS": "stage1:wide",
                                            "LTX25_FP16_GEMM_ALLOW_SHAPES": "stage1:64:4096:2048",
                                            "LTX25_FP16_GEMM_OPS": "mm"})
        with self.scope(config=cfg), policy.denoising_stage("stage1"):
            self.assertTrue(selective(op="mm", n=4096, k=2048).eligible)
            self.assertEqual(selective(op="mm", n=8192, k=2048).reason, "shape_allowlist")
            self.assertEqual(selective(op="mm", n=2048, k=4096).reason, "stage_group")

    def test_requires_eager_in_scope_only(self):
        self.assertFalse(policy.requires_eager(approximate_allowed=True))
        with self.scope(DISTILLED), policy.denoising_stage("stage2"):
            self.assertTrue(policy.requires_eager(approximate_allowed=True))
            self.assertFalse(policy.requires_eager(approximate_allowed=False))
        with self.scope(HY), policy.denoising_stage("stage2"):
            self.assertFalse(policy.requires_eager(approximate_allowed=True))

    def test_diagnostics_count_reasons_without_tensors(self):
        diag = policy.Diagnostics()
        with self.scope(diagnostics=diag), policy.denoising_stage("stage2"):
            candidate()
            candidate(m=1)
            candidate(native_available=False)
            selective()
        self.assertEqual(diag.snapshot(), {"candidate_e:eligible": 1, "candidate_e:rows": 1,
                                           "candidate_e:native_unavailable": 1, "selective_fp16:eligible": 1})

    def test_invalid_flags_and_obsolete_flags_rejected(self):
        for env in (
            {"WAN2GP_LTX25_CUBLAS_E_MODE": "typo"},
            {"WAN2GP_LTX25_E_DISABLE_4096X2048_STAGE1": "true"},
            {"WAN2GP_LTX25_E_MIN_M": "100", "WAN2GP_LTX25_E_MAX_M": "50"},
            {"WAN2GP_LTX25_E_MAX_M": "65537"},
            {"LTX25_FP16_GEMM_GUARD": "sometimes"},
            {"LTX25_FP16_GEMM_GROUPS": ""},
            {"LTX25_FP16_GEMM_OPS": "conv3d"},
            {"LTX25_FP16_GEMM_ALLOW_SHAPES": "stage2:0:4096:2048"},
            {"WAN2GP_LTX25_E_TEST_4096X2048": "1"},
            {"WAN2GP_LTX25_DEFAULT_ON": "1"},
        ):
            with self.subTest(env=env), self.assertRaises(ValueError):
                policy.RuntimeConfig.from_env(env)

    def test_env_snapshot_does_not_mutate_and_is_lazy(self):
        env = {"WAN2GP_LTX25_CUBLAS_E_MODE": "auto"}
        cfg = policy.RuntimeConfig.from_env(env)
        self.assertEqual(env, {"WAN2GP_LTX25_CUBLAS_E_MODE": "auto"})
        self.assertFalse(cfg.candidate_explicit)
        with patch.dict(os.environ, {"WAN2GP_LTX25_CUBLAS_E_MODE": "invalid"}, clear=True):
            with policy.request_scope(replace(DEV, model_type="wan"), "cuda:1", torch_api=self.torch):
                self.assertIsNone(policy.current_request().config)
            with policy.request_scope(HY, "cuda:1", torch_api=self.torch):
                self.assertIsNone(policy.current_request().config)
            with policy.request_scope(DEV, "cuda:0", torch_api=self.torch):
                self.assertIsNone(policy.current_request().config)
            with self.assertRaises(ValueError), policy.request_scope(DEV, "cuda:1", torch_api=self.torch):
                pass
        with patch.dict(os.environ, {"WAN2GP_LTX25_CUBLAS_E_MODE": "off"}, clear=True):
            first = policy.process_config()
        with patch.dict(os.environ, {"WAN2GP_LTX25_CUBLAS_E_MODE": "fp32rot"}, clear=True):
            self.assertIs(policy.process_config(), first)


if __name__ == "__main__":
    unittest.main()
