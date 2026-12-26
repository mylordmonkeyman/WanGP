"""CPU mock tests: never compile CUDA or allocate real tensors."""
import ctypes
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from shared.kernels import v100_runtime as rt


class Tensor:
    def __init__(self, shape, dtype, device, *, address=64, contiguous=True):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.ndim, self.layout = len(shape), "strided"
        self.is_cuda, self.requires_grad = device.type == "cuda", False
        self.address, self.contiguous = address, contiguous

    def numel(self):
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    def is_contiguous(self):
        return self.contiguous

    def data_ptr(self):
        return self.address

    def __getitem__(self, item):
        return self

    def view(self, *shape):
        return self


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.device = NS(type="cuda", index=1)
        self.stream = NS(device=self.device, cuda_stream=0)
        cuda = Mock()
        cuda.current_device.return_value = 1
        cuda.current_stream.return_value = self.stream
        cuda.default_stream.return_value = self.stream
        cuda.is_current_stream_capturing.return_value = False
        cuda.device.side_effect = lambda _: __import__("contextlib").nullcontext()
        self.torch = NS(Tensor=Tensor, strided="strided", float16="f16", float32="f32",
                        bfloat16="bf16", int8="i8", int32="i32", cuda=cuda,
                        compiler=NS(is_compiling=lambda: False),
                        is_grad_enabled=lambda: False,
                        empty=lambda shape, dtype, device: Tensor(shape, dtype, device))
        self.modname = "shared.kernels.ltx25_cublas_sm70"
        self.poolname = "shared.kernels.ltx25_workspace_sm70"
        self.patch = patch.dict(sys.modules, {"torch": self.torch})
        self.patch.start()
        self.addCleanup(self.patch.stop)
        # Isolate imports from any other test module.
        for name in (self.modname, self.poolname):
            sys.modules.pop(name, None)
        self.native = importlib.import_module(self.modname)
        self.pool = importlib.import_module(self.poolname)
        self.config = rt.RuntimeConfig()
        self.x = Tensor((64,2048), "bf16", self.device)
        self.q = Tensor((2048,2048), "i8", self.device)
        self.scale = Tensor((2048,1), "f32", self.device)
        self.weight = NS(_data=self.q, _scale=self.scale, axis=0, activation_qtype=None,
                         qtype=NS(name="qint8_convrot"), requires_grad=False)
        self.model = rt.Model("ltx2_25_22B_distilled", rt.LTX_ARCH, "distilled", "int8_convrot")

    def test_valid_operands(self):
        self.assertEqual(self.native._operands(self.x,self.weight,None,256,self.config)[2:], (64,2048,2048))

    def test_misaligned_and_noncontiguous_weight(self):
        self.q.address = 65
        self.assertIsNone(self.native._operands(self.x,self.weight,None,256,self.config))
        self.q.address, self.q.contiguous = 64, False
        self.assertIsNone(self.native._operands(self.x,self.weight,None,256,self.config))

    def test_wrong_scale_and_group(self):
        self.assertIsNone(self.native._operands(self.x,self.weight,None,64,self.config))
        self.scale.dtype = "bf16"
        self.assertIsNone(self.native._operands(self.x,self.weight,None,256,self.config))

    def test_wrong_device_and_bias(self):
        self.assertIsNone(self.native._operands(self.x,self.weight,Tensor((1,2048),"f32",self.device),256,self.config))
        self.q.device = NS(type="cuda",index=0)
        self.assertIsNone(self.native._operands(self.x,self.weight,None,256,self.config))

    def test_no_scope_no_load(self):
        with patch.object(self.native, "_resolve") as load:
            self.assertIsNone(self.native.maybe_linear(self.x,self.weight,None,256,approximate_allowed=True,replaying=False))
            load.assert_not_called()

    def _call(self, config, *, available, execute=None, capturing=False):
        dev = rt.Device("cuda",1,(7,0))
        self.torch.cuda.is_current_stream_capturing.return_value = capturing
        with patch.object(rt,"inspect_device",return_value=dev),              patch.object(self.native,"_resolve",return_value=(object() if available else None, RuntimeError("missing"))) as load,              patch.object(self.native,"_execute",side_effect=execute,return_value="output") as run:
            with rt.request_scope(self.model,self.device,config=config), rt.denoising_stage("stage2"):
                result = self.native.maybe_linear(self.x,self.weight,None,256,approximate_allowed=True,replaying=False)
            return result, load.call_count, run.call_count

    def test_prelaunch_missing_native(self):
        self.assertEqual(self._call(self.config,available=False),(None,1,0))

    def test_explicit_missing_native_is_error(self):
        with self.assertRaisesRegex(RuntimeError,"native library unavailable"):
            self._call(rt.RuntimeConfig(candidate_explicit=True),available=False)

    def test_capture_skips_native_load(self):
        self.assertEqual(self._call(self.config,available=True,capturing=True),(None,0,0))

    def test_confirmed_native_calls_execution(self):
        self.assertEqual(self._call(self.config,available=True),("output",1,1))

    def test_no_fallback_after_launch_error(self):
        with self.assertRaisesRegex(RuntimeError,"partial launch"):
            self._call(self.config,available=True,execute=RuntimeError("partial launch"))

    def test_bindings_abi(self):
        dll = Mock()
        with patch.object(ctypes,"CDLL",return_value=dll):
            b = self.native._Bindings("example.so")
        self.assertEqual(len(b.prepare_f32_f16.argtypes),8)
        self.assertEqual(len(b.epilogue_f32_to_bf16.argtypes),12)
        self.assertEqual(len(b.gemm_f16_f32.argtypes),7)
        self.assertEqual(b.rot256_from_f16_f32.argtypes[2],ctypes.c_size_t)

    def test_missing_library_failure_cached(self):
        with patch.object(self.native,"_native_library",side_effect=FileNotFoundError("missing")) as build:
            self.assertIsNone(self.native._resolve(self.config)[0])
            self.assertIsNone(self.native._resolve(self.config)[0])
            build.assert_called_once()

    def test_graph_failure_read_is_nonbuilding_and_configuration_scoped(self):
        with patch.object(self.native, "_native_library",side_effect=FileNotFoundError("missing")) as build:
            self.assertFalse(self.native.native_failure_cached(self.config))
            build.assert_not_called()
            self.native._resolve(self.config)
            self.assertTrue(self.native.native_failure_cached(self.config))
            self.assertFalse(self.native.native_failure_cached(rt.RuntimeConfig(native_library="other")))
            build.assert_called_once()

    def test_dense_chunk_rows_and_reject_prepared_subclass(self):
        self.x=Tensor((2,33,2048),"bf16",self.device,contiguous=False)
        self.assertEqual(self.native._operands(self.x,self.weight,None,256,self.config)[2:],(66,2048,2048))
        class Prepared(Tensor): pass
        self.x=Prepared((64,2048),"bf16",self.device)
        self.assertIsNone(self.native._operands(self.x,self.weight,None,256,self.config))

    def test_workspace_disabled_oversize_capture_other_stream(self):
        self.assertIsNone(self.pool.try_acquire(64,2048,2048,self.device,self.stream,config=rt.RuntimeConfig(workspace=False)))
        self.assertIsNone(self.pool.try_acquire(8192,16384,4096,self.device,self.stream,config=self.config))
        self.assertIsNone(self.pool.try_acquire(64,2048,2048,self.device,NS(device=self.device,cuda_stream=7),config=self.config))
        self.torch.cuda.is_current_stream_capturing.return_value = True
        self.assertIsNone(self.pool.try_acquire(64,2048,2048,self.device,self.stream,config=self.config))
        self.assertEqual(self.pool._POOLS,{})

    def test_workspace_reentry_release_and_cap(self):
        lease = self.pool.try_acquire(64,2048,2048,self.device,self.stream,config=self.config)
        self.assertIsNotNone(lease)
        self.assertIsNone(self.pool.try_acquire(64,2048,2048,self.device,self.stream,config=self.config))
        lease.release()
        lease.release()
        again = self.pool.try_acquire(64,2048,2048,self.device,self.stream,config=self.config)
        self.assertIsNotNone(again)
        self.assertLessEqual(again._pool.bytes_held(),96 << 20)
        again.release()


if __name__ == "__main__":
    unittest.main()
