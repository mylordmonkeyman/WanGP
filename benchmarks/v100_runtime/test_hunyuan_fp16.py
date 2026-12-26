import ast
import json
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("hunyuan_checkpoint_formats", ROOT / "models/hyvideo/checkpoint_formats.py")
fmt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fmt)


class Tensor:
    def __init__(self, shape, dtype="fp16", offset=0, owner=None):
        self.shape, self.dtype, self.offset = tuple(shape), dtype, offset
        self.owner = self if owner is None else owner

    def chunk(self, n, dim):
        assert dim == 0 and n == 3
        shape = (self.shape[0]//3, *self.shape[1:])
        return tuple(Tensor(shape, self.dtype, self.offset+i*shape[0], self.owner) for i in range(n))


def header_for(tensors):
    entries, offset = {}, 0
    from math import prod
    for name, shape in tensors.items():
        end = offset + 2 * prod(shape)
        entries[name] = dict(dtype="F16", shape=list(shape), data_offsets=[offset, end])
        offset = end
    return entries


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.fused = "double_blocks.0.img_attn_qkv.weight"
        self.refiner = "txt_in.individual_token_refiner.blocks.0.self_attn_qkv.weight"
        self.header = header_for({self.fused: (6, 4), self.refiner: (6, 4)})
        self.tensors = {k: Tensor(v["shape"]) for k, v in self.header.items()}
        self.expected = {k: Tensor(v["shape"]) for k,v in fmt.expand_metadata(self.header).items()}

    def write(self, directory, header, *, truncate=0):
        path = Path(directory)/"candidate.safetensors"
        raw = json.dumps(header).encode()
        size = max((v["data_offsets"][1] for k,v in header.items() if k != "__metadata__"), default=0)
        path.write_bytes(struct.pack("<Q", len(raw))+raw+b"\0"*(size-truncate))
        return path

    def test_header_valid(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(fmt.read_header(self.write(d, self.header), native_fp16=True), self.header)

    def test_bad_storage(self):
        with tempfile.TemporaryDirectory() as d:
            header = {k: dict(v, dtype="BF16") for k,v in self.header.items()}
            with self.assertRaisesRegex(ValueError, "FP16"):
                fmt.read_header(self.write(d, header), native_fp16=True)

    def test_truncated_payload(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "payload"):
                fmt.read_header(self.write(d, self.header, truncate=1), native_fp16=True)

    def test_map_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.write(d, dict(self.header, __metadata__={"quantization_map": "{}"}))
            with self.assertRaisesRegex(ValueError, "maps"):
                fmt.read_header(path, native_fp16=True)
            path = self.write(d, self.header)
            path.with_name(path.stem+"_map.json").touch()
            with self.assertRaisesRegex(ValueError, "maps"):
                fmt.read_header(path, native_fp16=True)

    def test_view_split_and_refiner(self):
        result = fmt.unfuse_hunyuan15_qkv(self.tensors)
        for i, part in enumerate("qkv"):
            value = result[f"double_blocks.0.img_attn_{part}.weight"]
            self.assertIs(value.owner, self.tensors[self.fused])
            self.assertEqual(value.offset, i*2)
        self.assertIs(result[self.refiner], self.tensors[self.refiner])
        self.assertIn(self.fused, self.tensors)

    def test_wrapper_collision_and_malformed(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            fmt.unfuse_hunyuan15_qkv({self.fused: Tensor((6,4)), "transformer."+self.fused: Tensor((6,4))})
        with self.assertRaisesRegex(ValueError, "shape"):
            fmt.unfuse_hunyuan15_qkv({self.fused: Tensor((5,4))})
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            fmt.unfuse_hunyuan15_qkv({self.fused: Tensor((6,4)), self.fused.replace("qkv","q"): Tensor((2,4))})
        result = fmt.unfuse_hunyuan15_qkv({"transformer."+self.fused: Tensor((6,4))})
        self.assertIn(self.fused.replace("qkv","q"), result)

    def test_lora_untouched(self):
        key = self.fused.replace(".weight", ".lora_A.weight")
        self.assertEqual(fmt.unfuse_hunyuan15_qkv({key: self.tensors[self.fused]}), {key:self.tensors[self.fused]})

    def test_validate_meanflow_only_exact_complete_set(self):
        expected = {k.replace("time_r_in.", "time_in."): (2,2) for k in fmt.TIME_R}
        state = {k: Tensor(v) for k,v in expected.items()}
        state.update({k: Tensor((2,2)) for k in fmt.TIME_R})
        self.assertEqual(set(fmt.validate_layout(state, expected, lambda t:t.shape)), set(expected))
        state.pop(next(iter(fmt.TIME_R)))
        with self.assertRaisesRegex(ValueError, "unexpected"):
            fmt.validate_layout(state, expected, lambda t:t.shape)

    def test_callback_strict(self):
        fn = fmt.transformer_preprocessor(NS(state_dict=lambda:self.expected), self.header, "fp16")
        self.assertEqual(set(fn(self.tensors,None,None)), set(self.expected))
        with self.assertRaisesRegex(ValueError, "untied"):
            fn(self.tensors,{},None)
        with self.assertRaisesRegex(ValueError, "changed"):
            fn({self.fused: Tensor((6,4))},None,None)

    def test_model_shape_mismatch(self):
        wrong = dict(self.expected, **{self.refiner: Tensor((2,2))})
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            fmt.transformer_preprocessor(NS(state_dict=lambda:wrong), self.header, "fp16")

    def test_native_enabled_only_explicit_sm70(self):
        from shared.kernels.v100_runtime import Device
        args = (["file.safetensors"], "test", "hunyuan_1_5_i2v",
                {"hunyuan15_native_fp16": True, "dtype":"fp16", "auto_quantize":False},
                "fp16", False, False, "cuda")
        torch = NS(float16="fp16")
        with patch("shared.kernels.v100_runtime.inspect_device",return_value=Device("cuda",1,(7,0))), patch.object(fmt,"read_header",return_value=self.header):
            self.assertIs(fmt.native_fp16_header(*args,torch_api=torch), self.header)
            for key,value in [("auto_quantize",True),("dtype","bf16"),("hunyuan15_native_fp16","true"),("source","file")]:
                bad = list(args)
                bad[3] = dict(args[3], **{key:value})
                with self.assertRaises(ValueError):
                    fmt.native_fp16_header(*bad,torch_api=torch)
        with patch("shared.kernels.v100_runtime.inspect_device",return_value=Device("cuda",0,(8,0))):
            with self.assertRaisesRegex(ValueError,"SM70"):
                fmt.native_fp16_header(*args,torch_api=torch)
        off = list(args)
        off[3] = {}
        self.assertIsNone(fmt.native_fp16_header(*off,torch_api=torch))

    def test_definition_contract(self):
        files = list(Path("finetunes").glob("hunyuan15_v100_*fp16_experiment.json"))
        self.assertEqual(len(files),5)
        for path in files:
            model = json.loads(path.read_text())["model"]
            self.assertIs(model["hunyuan15_native_fp16"], True)
            self.assertEqual(model["dtype"], "fp16")
            self.assertIs(model["auto_quantize"], False)
            self.assertEqual(len(model["URLs"]),1)

    def test_selected_model_dtype_resolution(self):
        tree = ast.parse((ROOT/"wgp.py").read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_transformer_dtype")
        defs = {"hunyuan_1_5_i2v": {"dtype":"bf16"}, "trial":{"hunyuan15_native_fp16":True},
                "ltx":{"hunyuan15_native_fp16":True, "dtype":"bf16"}}
        ns = dict(torch=NS(float16="fp16", bfloat16="bf16"), get_model_def=defs.get,
                  get_base_model_type=lambda model: "hunyuan_1_5_i2v" if model=="trial" else model)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),"wgp.py","exec"),ns)
        resolve = ns["get_transformer_dtype"]
        self.assertEqual(resolve("trial","bf16"),"fp16")
        self.assertEqual(resolve("hunyuan_1_5_i2v","fp16"),"bf16")
        self.assertEqual(resolve("ltx","fp16"),"bf16")

    def test_precision_sites(self):
        p = Path("models/hyvideo/modules/models.py")
        tree = ast.parse(p.read_text())
        sites = [n for n in ast.walk(tree) if isinstance(n,ast.IfExp)
                 and "native_fp16" in ast.unparse(n.test)]
        self.assertEqual(len(sites),7)
        pipe = Path("models/hyvideo/diffusion/pipelines/pipeline_hunyuan_video.py").read_text()
        for text in ["latent_dtype = self.target_dtype", "prompt_embeds.to(self.target_dtype)", "prompt_embeds_2.to(self.target_dtype)", "vae_dtype = self.vae._model_dtype"]:
            self.assertIn(text,pipe)


if __name__ == "__main__":
    unittest.main()
