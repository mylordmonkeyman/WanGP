"""CPU-only, no torch required, tests for Hunyuan 1.5 LoRA key conversion."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from hunyuan15_lora_convert import plan, target_modules, transform, output_metadata, native_reference, convert
from hunyuan15_lora_fp16_range_audit import inspect as range_inspect


def m(shape):
    return {"dtype": "BF16", "shape": list(shape)}


class HunyuanLoraConversionTests(unittest.TestCase):
    def reference(self):
        d = {}
        for k in "qkv":
            d[f"double_blocks.0.img_attn_{k}.weight"] = m((2, 4))
            d[f"double_blocks.0.img_attn_{k}.bias"] = m((2,))
        d["double_blocks.0.img_attn_proj.weight"] = m((2, 2))
        d["double_blocks.0.img_attn_proj.bias"] = m((2,))
        d["double_blocks.0.img_mlp.fc1.weight"] = m((4, 2))
        d["double_blocks.0.img_mlp.fc1.bias"] = m((4,))
        d["double_blocks.0.img_mod.linear.weight"] = m((6, 2))
        d["double_blocks.0.img_mod.linear.bias"] = m((6,))
        d["txt_in.individual_token_refiner.blocks.0.self_attn_qkv.weight"] = m((6, 2))
        d["txt_in.individual_token_refiner.blocks.0.self_attn_qkv.bias"] = m((6,))
        return d

    def source(self):
        return {
            "double_blocks.0.img_attn.qkv.lora_down.weight": m((1, 4)),
            "double_blocks.0.img_attn.qkv.lora_up.weight": m((6, 1)),
            "double_blocks.0.img_attn.qkv.diff_b": m((6,)),
            "double_blocks.0.img_attn.proj.lora_down.weight": m((1, 2)),
            "double_blocks.0.img_attn.proj.lora_up.weight": m((2, 1)),
            "double_blocks.0.img_attn.proj.diff_b": m((2,)),
            "double_blocks.0.img_mlp.0.diff_b": m((4,)),
            "double_blocks.0.img_mlp.0.lora_down.weight": m((1, 2)),
            "double_blocks.0.img_mlp.0.lora_up.weight": m((4, 1)),
            "double_blocks.0.img_mod.lin.diff_b": m((6,)),
            "double_blocks.0.img_mod.lin.lora_down.weight": m((1, 2)),
            "double_blocks.0.img_mod.lin.lora_up.weight": m((6, 1)),
            "txt_in.individual_token_refiner.blocks.0.self_attn.qkv.lora_down.weight": m((1, 2)),
            "txt_in.individual_token_refiner.blocks.0.self_attn.qkv.lora_up.weight": m((6, 1)),
        }

    def test_qkv_up_bias_split_down_replicated(self):
        mapping, shapes, info = plan(self.source(), self.reference())
        self.assertEqual(mapping["double_blocks.0.img_attn.qkv.lora_down.weight"][0], tuple(
            f"double_blocks.0.img_attn_{x}.lora_down.weight" for x in "qkv"
        ))
        self.assertEqual(shapes["double_blocks.0.img_attn_q.lora_up.weight"], (2, 1))
        self.assertEqual(shapes["double_blocks.0.img_attn_v.diff_b"], (2,))
        self.assertEqual(shapes["double_blocks.0.img_attn_k.lora_down.weight"], (1, 4))
        self.assertEqual(info["input_tensors"], 14)
        self.assertEqual(info["output_tensors"], 20)

    def test_non_qkv_names_and_refiner_remains_fused(self):
        self.assertEqual(target_modules("double_blocks.1.txt_attn.proj"), ("double_blocks.1.txt_attn_proj",))
        self.assertEqual(target_modules("double_blocks.1.txt_attn.qkv"), (
            "double_blocks.1.txt_attn_q","double_blocks.1.txt_attn_k","double_blocks.1.txt_attn_v",
        ))
        self.assertEqual(target_modules("double_blocks.1.txt_mlp.2"), ("double_blocks.1.txt_mlp.fc2",))
        self.assertEqual(target_modules("double_blocks.1.txt_mod.lin"), ("double_blocks.1.txt_mod.linear",))
        self.assertEqual(target_modules("txt_in.individual_token_refiner.blocks.0.mlp.0"), (
            "txt_in.individual_token_refiner.blocks.0.mlp.fc1",))
        self.assertEqual(target_modules("txt_in.individual_token_refiner.blocks.0.self_attn.qkv"), (
            "txt_in.individual_token_refiner.blocks.0.self_attn_qkv",))
        self.assertEqual(target_modules("byt5_in.layernorm"), ("byt5_in.layernorm",))
        self.assertEqual(target_modules("time_in.in_layer"), ("time_in.mlp.0",))
        self.assertEqual(target_modules("time_in.out_layer"), ("time_in.mlp.2",))
        self.assertEqual(target_modules("time_r_in.in_layer"), ("time_r_in.mlp.0",))
        self.assertEqual(target_modules("vector_in.in_layer"), ("vector_in.in_layer",))
        self.assertEqual(target_modules("txt_in.t_embedder.in_layer"), ("txt_in.t_embedder.mlp.0",))
        self.assertEqual(target_modules("txt_in.t_embedder.out_layer"), ("txt_in.t_embedder.mlp.2",))
        self.assertEqual(target_modules("txt_in.c_embedder.in_layer"), ("txt_in.c_embedder.linear_1",))
        self.assertEqual(target_modules("txt_in.c_embedder.out_layer"), ("txt_in.c_embedder.linear_2",))

    def test_reject_missing_model_target(self):
        source = self.source()
        model = self.reference()
        del model["double_blocks.0.img_attn_k.weight"]
        with self.assertRaisesRegex(ValueError, "Missing target"):
            plan(source, model)

    def test_reject_wrong_qkv_shape(self):
        source = self.source()
        source["double_blocks.0.img_attn.qkv.lora_up.weight"] = m((7, 1))
        with self.assertRaisesRegex(ValueError, "cannot split"):
            plan(source, self.reference())

    def test_reject_incomplete_lora_pair(self):
        source = self.source()
        del source["double_blocks.0.img_attn.proj.lora_up.weight"]
        with self.assertRaisesRegex(ValueError, "Incomplete LoRA pair"):
            plan(source, self.reference())

    def test_reject_unknown_extra(self):
        source = self.source()
        source["unrelated.dummy.data"] = m((4,))
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            plan(source, self.reference())

    def test_reject_rank_mismatch(self):
        source = self.source()
        source["double_blocks.0.img_attn.qkv.lora_up.weight"] = m((6, 2))
        with self.assertRaisesRegex(ValueError, "rank mismatch"):
            plan(source, self.reference())

    def test_duplicate_pair_alias_and_extra_alpha_rejected(self):
        source = self.source()
        source["double_blocks.0.img_attn.qkv.lora_A.weight"] = m((1, 4))
        with self.assertRaisesRegex(ValueError,"Ambiguous LoRA pair"):
            plan(source, self.reference())
        source = self.source()
        source["double_blocks.0.img_attn.qkv.alpha"] = m(())
        mapping, shapes, _ = plan(source, self.reference())
        self.assertEqual(len(mapping["double_blocks.0.img_attn.qkv.alpha"][0]),3)
        self.assertEqual(shapes["double_blocks.0.img_attn_q.alpha"],())
        source["double_blocks.0.img_attn.qkv.alpha"] = m((2,))
        with self.assertRaisesRegex(ValueError,"Invalid LoRA alpha"):
            plan(source, self.reference())

    def test_header_alpha_preserved_and_invalid_rejected(self):
        self.assertEqual(output_metadata({"alpha":"32"}, "sha", False)["alpha"],"32")
        self.assertNotIn("alpha",output_metadata({}, "sha", False))
        for bad in ("nan","inf","oops"):
            with self.assertRaises(ValueError):
                output_metadata({"alpha":bad},"sha",False)
        with self.assertRaises(ValueError):
            output_metadata({"quantization_map":"{}"},"sha",False)

    def test_underscore_fused_and_wrapper_collision(self):
        self.assertEqual(target_modules("double_blocks.0.txt_attn_qkv"),
                         tuple(f"double_blocks.0.txt_attn_{p}" for p in "qkv"))
        source = self.source()
        key = "double_blocks.0.img_attn.qkv.lora_down.weight"
        source["transformer."+key] = source[key]
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            plan(source,self.reference())

    def test_full_delta_and_ranked_update_conflict(self):
        source = self.source()
        source["double_blocks.0.img_attn.qkv.diff"] = m((6,4))
        with self.assertRaisesRegex(ValueError,"Ambiguous full and ranked"):
            plan(source,self.reference())

    def test_base_must_be_native_t2v_i2v(self):
        base = {"img_in.proj.weight":m((2048,65,1,1,1)),
                "double_blocks.0.img_attn_qkv.weight":m((6,4))}
        with patch("hunyuan15_lora_convert.read_header",return_value=base) as read:
            ref,count = native_reference("base.safetensors")
            self.assertEqual(count,1)
            self.assertIn("double_blocks.0.img_attn_k.weight",ref)
            read.assert_called_once_with("base.safetensors",native_fp16=True)
        with patch("hunyuan15_lora_convert.read_header",return_value=dict(base, **{"img_in.proj.weight":m((2048,98,1,1,1))})):
            with self.assertRaisesRegex(ValueError,"upsampler"):
                native_reference("base.safetensors")

    def test_unchanged_input_and_existing_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,base,out = (Path(tmp)/name for name in ("src.safetensors","base.safetensors","out.safetensors"))
            source.write_bytes(b"unknown")
            base.write_bytes(b"base")
            with self.assertRaisesRegex(ValueError,"distinct"):
                convert(source,base,source)
            out.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                convert(source,base,out)
            self.assertEqual(out.read_bytes(),b"existing")
            out.unlink()
            with self.assertRaisesRegex(ValueError,"SHA256"):
                convert(source,base,out)
            self.assertFalse(out.exists())


class FakeTensor:
    """NumPy stand-in for the tensor operations in the CPU conversion path."""
    def __init__(self, data):
        self.a = np.asarray(data)
    @property
    def shape(self): return self.a.shape
    @property
    def dtype(self): return self.a.dtype
    def all(self): return FakeTensor(self.a.all())
    def any(self): return FakeTensor(self.a.any())
    def sum(self): return FakeTensor(self.a.sum())
    def item(self): return self.a.item()
    def to(self,dtype):
        with np.errstate(over="ignore",under="ignore"):
            return FakeTensor(self.a.astype(dtype))
    def chunk(self,n,dim): return tuple(FakeTensor(x) for x in np.split(self.a,n,axis=dim))
    def clone(self): return FakeTensor(self.a.copy())
    def contiguous(self): return self
    def __ne__(self,other): return FakeTensor(self.a != (other.a if isinstance(other,FakeTensor) else other))
    def __eq__(self,other): return FakeTensor(self.a == (other.a if isinstance(other,FakeTensor) else other))
    def __and__(self,other): return FakeTensor(self.a & other.a)
    def __gt__(self,other): return FakeTensor(self.a > other)
    def __lt__(self,other): return FakeTensor(self.a < other)
    def __getitem__(self, mask): return FakeTensor(self.a[mask.a])
    def abs(self): return FakeTensor(np.abs(self.a))
    def float(self): return self.to(np.float32)
    def double(self): return self.to(np.float64)
    def numel(self): return self.a.size
    def max(self): return FakeTensor(self.a.max())
    def min(self): return FakeTensor(self.a.min())


NP_TORCH=NS(isfinite=lambda t:FakeTensor(np.isfinite(t.a)),float16=np.float16)


class NumericalConversionTests(unittest.TestCase):
    def test_split_preserves_full_scaled_delta_and_bias(self):
        module = "double_blocks.0.img_attn.qkv"
        a = np.arange(8,dtype=np.float32).reshape(2,4)
        b = np.arange(12,dtype=np.float32).reshape(6,2)
        bias = np.arange(6,dtype=np.float32)
        alpha = np.array(3.0,dtype=np.float32)
        source = {module+suffix:FakeTensor(t) for suffix,t in (
            (".lora_down.weight",a),(".lora_up.weight",b),(".diff_b",bias),(".alpha",alpha))}
        header = {k:{"dtype":"F32","shape":list(t.shape)} for k,t in source.items()}
        reference = HunyuanLoraConversionTests().reference()
        mapping,shapes,_ = plan(header,reference)
        output,rounded = transform(source,mapping,shapes,torch_api=NP_TORCH)
        self.assertEqual(rounded,0)
        pieces = []
        biases = []
        for part in "qkv":
            prefix = "double_blocks.0.img_attn_"+part
            a2,b2 = output[prefix+".lora_down.weight"].a,output[prefix+".lora_up.weight"].a
            pieces.append(b2@a2 * output[prefix+".alpha"].a / a2.shape[0])
            biases.append(output[prefix+".diff_b"].a)
            self.assertFalse(np.shares_memory(a,a2))
        np.testing.assert_array_equal(np.concatenate(pieces),b@a*alpha/a.shape[0])
        np.testing.assert_array_equal(np.concatenate(biases),bias)

    def test_range_scan_reports_real_rounding_and_overflow(self):
        fake_torch = NS(float16=np.float16, bfloat16="bf16", float32=np.float32, float64=np.float64,
            isfinite=lambda t:FakeTensor(np.isfinite(t.a)), isnan=lambda t:FakeTensor(np.isnan(t.a)),
            isinf=lambda t:FakeTensor(np.isinf(t.a)), isposinf=lambda t:FakeTensor(np.isposinf(t.a)),
            isneginf=lambda t:FakeTensor(np.isneginf(t.a)))
        tensor = FakeTensor(np.array([0.,1.001,1e7,1e-12,np.nan,np.inf,-np.inf],dtype=np.float32))
        from contextlib import nullcontext
        fake_safe = NS(safe_open=lambda *a,**k:nullcontext(NS(keys=lambda:["test"],get_tensor=lambda k:tensor)))
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules,{"torch":fake_torch,"safetensors":fake_safe}):
            path = Path(d)/"input.safetensors"
            path.touch()
            result=range_inspect(path)["counts"]
        for key in ("nan","pos_inf","neg_inf","above_fp16_max","nonzero_below_fp16_min_subnormal",
                    "actual_cast_to_inf","actual_cast_to_zero","finite_nonzero_rounded"):
            self.assertEqual(result[key],1,key)

    def test_optional_fp16_cast_and_alpha_kept(self):
        key = "proj.lora_down.weight"
        alpha = "proj.alpha"
        source={key:FakeTensor(np.array([[1.001]],dtype=np.float32)),alpha:FakeTensor(np.array(1.5,dtype=np.float32))}
        mapping={key:((key,),".lora_down.weight"),alpha:((alpha,),".alpha")}
        shapes={key:(1,1),alpha:()}
        output,rounded = transform(source,mapping,shapes,fp16=True,torch_api=NP_TORCH)
        self.assertEqual(output[key].dtype,np.float16)
        self.assertEqual(output[alpha].dtype,np.float32)
        self.assertEqual(rounded,1)
        for bad in (1e7,1e-12,float("nan")):
            source[key] = FakeTensor(np.array([[bad]],dtype=np.float32))
            with self.assertRaises(ValueError):
                transform(source,mapping,shapes,fp16=True,torch_api=NP_TORCH)


if __name__ == "__main__":
    unittest.main()
