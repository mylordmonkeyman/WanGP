"""CPU mock tests for scoped selective FP16; no actual GPU math."""
import ast
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
from threading import Thread

from shared.kernels import v100_runtime as rt
import shared.kernels as kernels

ROOT = Path(__file__).resolve().parents[2]
MODEL = rt.Model("ltx2_25_22B_distilled",rt.LTX_ARCH,"distilled","int8_convrot")
DEVICE = rt.Device("cuda",1,(7,0))


class Tensor:
    def __init__(self,shape,dtype,device,tag="tensor"):
        self.shape,self.dtype,self.device,self.tag=shape,dtype,device,tag
        self.ndim,self.layout,self.requires_grad=len(shape),"strided",False

    def to(self,dtype):
        return Tensor(self.shape,dtype,self.device,self.tag+"->"+dtype)

    def t(self):
        return Tensor(self.shape[::-1],self.dtype,self.device,self.tag+".T")

    def __mul__(self,other):
        return Tensor((other.shape[0],other.shape[1]),self.dtype,self.device,self.tag+"*"+other.tag)


class DispatchMode:
    enters=0

    def __enter__(self):
        type(self).enters+=1
        return self

    def __exit__(self,*args):
        type(self).enters-=1


class SelectiveTests(unittest.TestCase):
    def setUp(self):
        self.owner=object()
        self.config=rt.RuntimeConfig()
        self.device=NS(type="cuda",index=1)
        self.a=Tensor((64,2048),"bf16",self.device,"a")
        self.b=Tensor((4096,2048),"i8",self.device,"b")
        self.scale=Tensor((4096,1),"bf16",self.device,"s")
        self.native=Mock(return_value="native")
        self.mm=Mock(return_value=Tensor((64,4096),"f16",self.device,"result"))
        self.addmm=Mock(return_value="native_addmm")
        self.torch=NS(Tensor=Tensor,strided="strided",bfloat16="bf16",float16="f16",int8="i8",
                      compiler=NS(is_compiling=Mock(return_value=False)),is_grad_enabled=Mock(return_value=False),
                      is_autocast_enabled=Mock(return_value=False),
                      cuda=NS(current_device=Mock(return_value=1),is_current_stream_capturing=Mock(return_value=False)),
                      ops=NS(quanto=NS(qbytes_mm=self.native),aten=NS(mm=NS(default=self.mm),addmm=NS(default=self.addmm))))
        dispatch=ModuleType("torch.utils._python_dispatch")
        dispatch.TorchDispatchMode=DispatchMode
        name="_v100_selective_mock_module"
        spec=importlib.util.spec_from_file_location(name, ROOT/"shared/kernels/ltx25_selective_fp16_gemm.py")
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{"torch":self.torch,dispatch.__name__:dispatch,name:module}):
            spec.loader.exec_module(module)
        self.s=module
        self.graph=Mock(return_value=False)
        self.allowed=Mock(return_value=True)
        patch.object(self.s,"_graph_recording",self.graph).start()
        patch.object(self.s,"_policy_allowed",self.allowed).start()
        patch.object(rt,"inspect_device",return_value=DEVICE).start()
        self.addCleanup(patch.stopall)

    def scope(self,config=None,owner=None,diagnostics=None):
        return rt.request_scope(MODEL,"cuda:1",config=config or self.config,
                                owner=self.owner if owner is None else owner,diagnostics=diagnostics)

    def call(self):
        return self.s.qbytes_mm(self.a,self.b,self.scale)

    def test_native_no_request_and_operator_unchanged(self):
        self.assertEqual(self.call(),"native")
        self.assertIs(self.torch.ops.quanto.qbytes_mm,self.native)

    def test_stage1_default_and_wrong_owner(self):
        with self.scope(),rt.denoising_stage("stage1"),self.s.transformer_scope(self.owner):
            self.assertIsNone(self.s._forward())
            self.assertEqual(self.call(),"native")
        with self.scope(),rt.denoising_stage("stage2"),self.s.transformer_scope(object()):
            self.assertEqual(self.call(),"native")

    def test_default_direct_and_no_global_mutation(self):
        with self.scope(),rt.denoising_stage("stage2"),self.s.transformer_scope(self.owner):
            self.assertEqual(self.s._forward().dispatch_ops,frozenset())
            self.assertIs(self.torch.ops.quanto.qbytes_mm,self.native)
            with patch.object(self.s,"_convert",return_value=("fp16","enqueued")):
                self.assertEqual(self.call(),"fp16")
        self.native.assert_not_called()
        self.assertIsNone(self.s._forward())

    def test_guards_check_once_per_request_and_reset(self):
        diag=rt.Diagnostics()
        with patch.object(self.s,"_convert",return_value=("fp16","enqueued")) as convert:
            with self.scope(diagnostics=diag),rt.denoising_stage("stage2"):
                for _ in range(2):
                    with self.s.transformer_scope(self.owner):
                        self.assertEqual(self.call(),"fp16")
            with self.scope(),rt.denoising_stage("stage2"),self.s.transformer_scope(self.owner):
                self.assertEqual(self.call(),"fp16")
            self.assertEqual([c.kwargs["check"] for c in convert.call_args_list],[True,False,True])
        self.assertEqual(diag.snapshot()["selective_fp16:stage2:enqueued"],2)

    def test_guard_failure_blocks_shape_then_calls_real_native(self):
        with self.scope(),rt.denoising_stage("stage2"),self.s.transformer_scope(self.owner):
            with patch.object(self.s,"_convert",return_value=(None,"guard_input_reference")) as convert:
                self.assertEqual(self.call(),"native")
                self.assertEqual(self.call(),"native")
                convert.assert_called_once()
        self.assertEqual(self.native.call_count,2)

    def test_always_and_off_guard(self):
        for guard,checks in (("always",[True,True]),("off",[False,False])):
            with self.scope(replace(self.config,fp16_guard=guard)),rt.denoising_stage("stage2"),self.s.transformer_scope(self.owner):
                with patch.object(self.s,"_convert",return_value=("fp16","enqueued")) as convert:
                    self.call()
                    self.call()
                    self.assertEqual([c.kwargs["check"] for c in convert.call_args_list],checks)

    def test_bf16_dequant_precedes_fp16_cast(self):
        with patch.object(self.s,"_finite",return_value=True):
            output,reason=self.s._convert("qbytes_mm",self.a,self.b,self.scale,None,1,1,check=True)
        a16,b16=self.mm.call_args.args
        self.assertEqual(a16.tag,"a->f16")
        self.assertEqual(b16.tag,"s*b->f16.T")
        self.assertEqual(output.dtype,"bf16")
        self.assertEqual(reason,"enqueued")

    def test_guard_output_nonfinite_and_runtime_exception_not_retried(self):
        with self.scope(),rt.denoising_stage("stage2"),self.s.transformer_scope(self.owner):
            with patch.object(self.s,"_convert",side_effect=RuntimeError("GPU launch failed")):
                with self.assertRaisesRegex(RuntimeError,"GPU launch failed"):
                    self.call()
            self.native.assert_not_called()
            with patch.object(self.s,"_finite",side_effect=[True,True,False]):
                self.assertEqual(self.call(),"native")
            self.native.assert_called_once()

    def test_wrong_operands_fp32_scale_int8_input_and_wrong_device(self):
        with self.scope(),rt.denoising_stage("stage2"),self.s.transformer_scope(self.owner):
            with patch.object(self.s,"_convert") as convert:
                self.scale.dtype="f32"
                self.assertEqual(self.call(),"native")
                self.scale.dtype="bf16"
                self.a.dtype="i8"
                self.assertEqual(self.call(),"native")
                self.a.dtype="bf16"
                self.torch.cuda.current_device.return_value=0
                self.assertEqual(self.call(),"native")
                convert.assert_not_called()

    def test_capture_and_autocast_fallthrough(self):
        with self.scope(),rt.denoising_stage("stage2"):
            self.graph.return_value=True
            with self.s.transformer_scope(self.owner):
                self.assertIsNone(self.s._forward())
            self.graph.return_value=False
            self.torch.is_autocast_enabled.return_value=True
            with self.s.transformer_scope(self.owner):
                self.assertIsNone(self.s._forward())
            self.torch.is_autocast_enabled.return_value=False
            with self.s.transformer_scope(self.owner):
                self.torch.cuda.is_current_stream_capturing.return_value=True
                self.assertEqual(self.call(),"native")

    def test_policy_revocation_and_scope_exception(self):
        with self.scope(),rt.denoising_stage("stage2"):
            with self.assertRaisesRegex(ValueError,"abort"):
                with self.s.transformer_scope(self.owner):
                    self.allowed.return_value=False
                    self.assertEqual(self.call(),"native")
                    raise ValueError("abort")
            self.assertIsNone(self.s._forward())

    def test_nested_and_concurrent_unrelated(self):
        values=[]
        with self.scope(),rt.denoising_stage("stage2"),self.s.transformer_scope(self.owner):
            with patch.object(self.s,"_convert",return_value=("fp16","enqueued")):
                with self.s.transformer_scope(None):
                    self.assertEqual(self.call(),"native")
                other=Thread(target=lambda:values.append(self.call()))
                other.start()
                other.join()
                self.assertEqual(values,["native"])
                self.assertEqual(self.call(),"fp16")

    def test_explicit_dispatch_and_dense_kwargs(self):
        config=replace(self.config,fp16_backend="dispatch",fp16_ops=frozenset({"mm","addmm","qbytes_mm"}))
        with self.scope(config),rt.denoising_stage("stage2"),self.s.transformer_scope(self.owner):
            state=self.s._forward()
            self.assertEqual(state.dispatch_ops,config.fp16_ops)
            mode=self.s._SelectiveMode(state)
            bias=Tensor((4096,),"bf16",self.device)
            b=Tensor((2048,4096),"bf16",self.device)
            with patch.object(self.s,"_maybe_convert",return_value="fp16") as conv:
                self.assertEqual(mode.__torch_dispatch__(self.mm,(),args=(self.a,b)),"fp16")
                self.assertEqual(mode.__torch_dispatch__(self.addmm,(),args=(bias,self.a,b),kwargs={"alpha":2,"beta":0}),"fp16")
                self.assertEqual(conv.call_args.kwargs["alpha"],2)
                self.assertEqual(conv.call_args.kwargs["beta"],0)
            with patch.object(self.s,"_maybe_convert",return_value=None):
                self.assertEqual(mode.__torch_dispatch__(self.addmm,(),args=(bias,self.a,b)),"native_addmm")

    def test_direct_explicit_dense_ops_hybrid(self):
        config=replace(self.config,fp16_ops=frozenset({"qbytes_mm","mm"}))
        with self.scope(config),rt.denoising_stage("stage2"),self.s.transformer_scope(self.owner):
            self.assertEqual(self.s._forward().dispatch_ops,frozenset({"mm"}))

    def test_direct_hook_preserves_native_calls_and_x0_scope(self):
        # Source audit: exact existing call sites retained for compiled route,
        # no global namespace assignments, and scope encloses velocity forward.
        for path in ("shared/kernels/quanto_int8_inject.py","shared/kernels/int8_backend.py"):
            tree=ast.parse((ROOT/path).read_text())
            matches=[node for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)
                     and node.module=="shared.kernels.ltx25_selective_fp16_gemm"]
            self.assertEqual(len(matches),1)
            self.assertEqual(matches[0].names[0].name,"qbytes_mm")
        tree=ast.parse((ROOT/"models/ltx2/ltx_core/model/transformer/model.py").read_text())
        x0=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="X0Model")
        self.assertTrue(any(isinstance(n,ast.With) and any(isinstance(i.context_expr,ast.Call) and
                                isinstance(i.context_expr.func,ast.Name) and i.context_expr.func.id=="transformer_scope"
                                for i in n.items) for n in ast.walk(x0)))


if __name__=="__main__":
    unittest.main()
