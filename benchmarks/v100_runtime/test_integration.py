"""CPU-only tests of the real integration functions with minimal mock imports.

Extract small functions from the upstream-heavy backend/qtype files to avoid
importing CUDA, Quanto, or MMGP. This checks the actual branch ordering, not
GPU execution or the full model loader.
"""
import ast
from dataclasses import replace
import inspect
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch, call

from shared.kernels import ltx25_integration as integ, v100_runtime as rt
import shared.kernels as kernels

ROOT = Path(__file__).resolve().parents[2]
MODEL = rt.Model("ltx2_25_22B", rt.LTX_ARCH, "two_stage", "int8_convrot")
DEVICE = rt.Device("cuda", 1, (7, 0))


def extract(path, names, namespace, cls=None):
    tree = ast.parse((ROOT / path).read_text())
    body = tree.body if cls is None else next(x.body for x in tree.body if isinstance(x, ast.ClassDef) and x.name == cls)
    nodes = [x for x in body if isinstance(x, ast.FunctionDef) and x.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.owner = object()
        self.binding = integ.Binding(MODEL, self.owner, 1)
        self.config = rt.RuntimeConfig()
        self.policy = Mock()
        self.policy.allow_approximate.return_value = True
        self.torch = NS(compiler=NS(is_compiling=lambda: False),
                        is_autocast_enabled=lambda _device: False)
        self.graphs = NS(recording=Mock(return_value=False), capturing=Mock(return_value=False),
                         register_eager=Mock(), register_gate=Mock())
        self.offload = NS(lora_active=Mock(return_value=False))
        self.native = NS(maybe_linear=Mock(return_value="candidate"), native_failure_cached=Mock(return_value=False))
        self.backend = extract("shared/kernels/int8_backend.py",
                               {"v100_candidate_allowed","v100_selective_allowed","maybe_v100_convrot","_v100_additive_lora_only"},
                               {"torch": self.torch, "kernel_policy": self.policy, "_selection": "auto"})
        self.backend_module = NS(v100_candidate_allowed=self.backend["v100_candidate_allowed"],
                                 v100_selective_allowed=self.backend["v100_selective_allowed"])
        mmgp = ModuleType("mmgp")
        mmgp.cuda_graphs, mmgp.offload = self.graphs, self.offload
        self.addCleanup(patch.stopall)
        patch.dict(sys.modules, {"mmgp":mmgp}).start()
        patch.object(kernels,"int8_backend",self.backend_module,create=True).start()
        patch.object(kernels,"ltx25_cublas_sm70",self.native,create=True).start()
        patch.object(rt,"inspect_device",return_value=DEVICE).start()
        patch.object(rt,"process_config",return_value=self.config).start()
        self.module = NS(_wangp_v100_owner=self.owner,_convrot_group_size=256,bias=None,
                         _mm_requires_native_linear_forward=True)

    def route(self, module=None):
        return self.backend["maybe_v100_convrot"](module or self.module,"input","weight")

    def test_owner_and_stage(self):
        with rt.request_scope(MODEL,"cuda:1",config=self.config,owner=self.owner):
            self.assertIsNone(self.route())
            with rt.denoising_stage("stage1"):
                self.assertEqual(self.route(),"candidate")
                self.assertIsNone(self.route(NS(_wangp_v100_owner=object())))
        self.assertIsNone(self.route())
        self.native.maybe_linear.assert_called_once_with("input","weight",None,256,approximate_allowed=True,replaying=False)

    def test_disabled_strict_family_and_explicit(self):
        allowed = self.backend["v100_candidate_allowed"]
        self.assertTrue(allowed(self.config))
        self.backend["_selection"]="disabled"
        self.assertFalse(allowed(replace(self.config,candidate_explicit=True)))
        self.backend["_selection"]="triton"
        self.assertFalse(allowed(self.config))
        self.assertTrue(allowed(replace(self.config,candidate_explicit=True)))
        self.policy.allow_approximate.return_value=False
        self.assertFalse(allowed(replace(self.config,candidate_explicit=True)))

    def test_graph_warmup_capture_autocast_fallback(self):
        with rt.request_scope(MODEL,"cuda:1",config=self.config,owner=self.owner),rt.denoising_stage("stage2"):
            self.graphs.recording.return_value=True
            self.assertIsNone(self.route())
            self.graphs.recording.return_value=False
            self.graphs.capturing.return_value=True
            self.assertIsNone(self.route())
            self.graphs.capturing.return_value=False
            self.torch.is_autocast_enabled=lambda _:True
            self.assertIsNone(self.route())
        self.native.maybe_linear.assert_not_called()

    def test_lora_base_preserves_wrapper(self):
        self.offload.lora_active.return_value=True
        self.module._mm_lora_model=NS(_loras_active_adapters=["distilled"])
        self.module._mm_lora_data={"distilled_GPU": (None,None,None,None,1,{"type":"lora"})}
        with rt.request_scope(MODEL,"cuda:1",config=self.config,owner=self.owner),rt.denoising_stage("stage2"):
            self.assertEqual(self.route(),"candidate")
            self.module._mm_lora_data["distilled_GPU"]=(None,None,None,object(),1,{"type":"lora"})
            self.assertIsNone(self.route())
            self.module._mm_lora_data["distilled_GPU"]=(None,None,None,None,1,{"type":"lokr"})
            self.assertIsNone(self.route())

    def test_eager_only_denoising_and_restored_after_exception(self):
        self.assertFalse(integ._candidate_eager())
        with self.assertRaisesRegex(ValueError,"abort"):
            with integ.generation_scope(self.binding,"cuda:1"):
                self.assertFalse(integ._candidate_eager())
                with rt.denoising_stage("stage2"):
                    self.assertTrue(integ._candidate_eager())
                    raise ValueError("abort")
        self.assertFalse(integ._candidate_eager())
        self.assertIsNone(rt.current_request())
        self.graphs.register_eager.assert_called_once_with(integ._candidate_eager)
        self.graphs.register_gate.assert_called_once_with(integ._candidate_graph_gate)

    def test_selective_eager_even_when_candidate_off(self):
        config = replace(self.config,candidate_mode="off")
        with rt.request_scope(MODEL,"cuda:1",config=config,owner=self.owner):
            with rt.denoising_stage("stage1"):
                self.assertFalse(integ._candidate_eager())
            with rt.denoising_stage("stage2"):
                self.assertTrue(integ._candidate_eager())
                self.policy.allow_approximate.return_value=False
                self.assertFalse(integ._candidate_eager())
        with rt.request_scope(MODEL,"cuda:1",config=replace(config,fp16_enabled=False),owner=self.owner),rt.denoising_stage("stage2"):
            self.assertFalse(integ._candidate_eager())

    def test_cached_implicit_failure_restores_only_safe_graph_stages(self):
        self.native.native_failure_cached.return_value = True
        with rt.request_scope(MODEL,"cuda:1",config=self.config,owner=self.owner):
            with rt.denoising_stage("stage1"):
                self.assertFalse(integ._candidate_eager())
                self.assertIsNone(integ._candidate_graph_gate())
            with rt.denoising_stage("stage2"):
                self.assertTrue(integ._candidate_eager())
                self.assertIsNotNone(integ._candidate_graph_gate())
        with rt.request_scope(MODEL,"cuda:1",config=replace(self.config,candidate_explicit=True),owner=self.owner),rt.denoising_stage("stage1"):
            self.assertTrue(integ._candidate_eager())
            self.assertIsNotNone(integ._candidate_graph_gate())

    def test_selective_allowlist_excludes_unlisted_stage(self):
        config=replace(self.config,candidate_mode="off",fp16_groups=rt.GROUPS,
                       fp16_allow_shapes=frozenset({("stage2",64,2048,2048)}))
        with rt.request_scope(MODEL,"cuda:1",config=config,owner=self.owner):
            with rt.denoising_stage("stage1"):
                self.assertIsNone(integ._candidate_graph_gate())
            with rt.denoising_stage("stage2"):
                self.assertIsNotNone(integ._candidate_graph_gate())

    def test_nested_unrelated_masks_owner(self):
        with rt.request_scope(MODEL,"cuda:1",config=self.config,owner=self.owner),rt.denoising_stage("stage1"):
            with integ.generation_scope(None,"cuda:1"):
                self.assertFalse(integ._candidate_eager())
                self.assertIsNone(self.route())
            self.assertTrue(integ._candidate_eager())

    def test_loop_decorator_restores_signature_and_stage(self):
        @rt.scoped_denoising_stage("stage2")
        def loop(sigmas, preview_tools=None):
            return rt.current_stage()
        self.assertIn("preview_tools",inspect.signature(loop).parameters)
        self.assertIsNone(loop(None))
        with rt.request_scope(MODEL,"cuda:1",config=self.config,owner=self.owner):
            self.assertEqual(loop(None),"stage2")
            self.assertIsNone(rt.current_stage())

    def test_loaded_weight_evidence_and_model_exclusions(self):
        class Packed:
            qtype=NS(name="qint8_convrot")
            axis=0
            activation_qtype=None
            _data=NS(dtype="i8",shape=(2048,2048))
            _scale=NS(dtype="f32",shape=(2048,1))
        class Linear:
            in_features=out_features=2048
            _convrot_group_size=256
            weight=Packed()
        valid=Linear()
        wrong=Linear()
        wrong.weight=NS(dtype="bf16")
        transformer=NS(modules=lambda:[valid,wrong])
        qtypes=ModuleType("shared.qtypes.int8_convrot")
        qtypes.QLinearInt8ConvRot,qtypes.Int8ConvRotWeightTensor=Linear,Packed
        with patch.dict(sys.modules,{"torch":NS(int8="i8",float32="f32"),qtypes.__name__:qtypes}):
            self.assertIsNone(integ.bind_loaded_transformer("ltx2_25_22B_msr",rt.LTX_ARCH,"two_stage",transformer))
            binding=integ.bind_loaded_transformer(MODEL.model_type,rt.LTX_ARCH,"two_stage",transformer)
            self.assertEqual(binding.layers,1)
            self.assertIs(valid._wangp_v100_owner,binding.owner)
            self.assertIs(transformer._wangp_v100_transformer_owner,binding.owner)
            self.assertFalse(hasattr(wrong,"_wangp_v100_owner"))
            self.assertIsNone(integ.bind_loaded_transformer(MODEL.model_type,rt.LTX_ARCH,"two_stage",NS(modules=lambda:[wrong])))

    def test_actual_qtype_forward_order(self):
        # Exercise the extracted forward with fake objects, including all
        # pre-existing early exits and the unchanged R0 fallthrough.
        weight=NS(_data=NS(device=NS(type="cuda"),shape=(2048,2048)),shape=(2048,2048))
        input=NS(is_cuda=True,dtype="bf16",shape=(64,2048))
        module=NS(qweight=weight,bias=None,weight_qtype="convrot",_convrot_group_size=256,
                  _wangp_v100_owner=self.owner)
        backend=Mock()
        backend.wgp_enabled.return_value=False
        backend.kitchen_enabled.return_value=False
        backend.rotated_triton_supported.return_value=False
        backend.maybe_v100_convrot.return_value=None
        torch=NS(Tensor=object,compiler=NS(is_compiling=lambda:False),
                 bfloat16="bf16",float16="f16",float32="f32",
                 nn=NS(functional=NS(linear=Mock(return_value="R0"))))
        rotate=Mock(return_value="rotated")
        inj=NS(FUSED_CONVROT_ENABLED=False)
        funcs=extract("shared/qtypes/int8_convrot.py",{"forward"},
                      {"torch":torch,"_QINT8_CONVROT_QTYPE":"convrot","int8_backend":backend,
                       "_is_fake_tensor":lambda _:False,"_rotate_activation":rotate,
                       "_debug_forward_dtype":Mock(),"quanto_int8_inject":inj},cls="QLinearInt8ConvRot")
        forward=funcs["forward"]
        self.assertEqual(forward(module,input),"R0")
        rotate.assert_called_once_with(input,256)
        torch.nn.functional.linear.assert_called_once_with("rotated",weight,bias=None)
        backend.maybe_v100_convrot.return_value="candidate"
        self.assertEqual(forward(module,input),"candidate")
        backend.maybe_v100_convrot.reset_mock()
        module._wangp_prequantized_input=("prepared",)
        forward(module,input)
        backend.linear_prequantized.assert_called_once_with(weight,None,"prepared")
        backend.maybe_v100_convrot.assert_not_called()
        del module._wangp_prequantized_input
        module._wangp_linear_fusion=("fused",)
        forward(module,input)
        backend.linear_fused.assert_called_once_with(input,weight,None,256,"fused")
        backend.maybe_v100_convrot.assert_not_called()

    def test_exact_four_loops_wrapped(self):
        for filename, expected in (
            ("distilled.py",{"denoising_loop_stage1":"stage1","denoising_loop_stage2":"stage2"}),
            ("ti2vid_two_stages.py",{"first_stage_denoising_loop":"stage1","second_stage_denoising_loop":"stage2"}),
        ):
            tree=ast.parse((ROOT/"models/ltx2/ltx_pipelines"/filename).read_text())
            seen={node.name:decor.args[0].value for node in ast.walk(tree)
                  if isinstance(node,ast.FunctionDef) for decor in node.decorator_list
                  if isinstance(decor,ast.Call) and isinstance(decor.func,ast.Name)
                  and decor.func.id=="scoped_denoising_stage"}
            self.assertEqual(seen,expected)


if __name__=="__main__":
    unittest.main()
