"""Test actual WanGP profile resolver and main-slot cache/load use without GPU imports."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

from shared.hunyuan15_fp16_profile import resolve_profile

ROOT = Path(__file__).resolve().parents[2]
BASE = "hunyuan_1_5_t2v"
NATIVE = {"hunyuan15_native_fp16":True, "dtype":"fp16", "auto_quantize":False, "default_mmgp_profile":1}


class HunyuanProfileTests(unittest.TestCase):
    def test_all_five_definitions(self):
        files = list((ROOT/"finetunes").glob("hunyuan15_v100_*fp16_experiment.json"))
        self.assertEqual(len(files),5)
        for path in files:
            model = json.loads(path.read_text())["model"]
            for global_default in (0,2,3,4,5):
                self.assertEqual(resolve_profile(-1,-1,"video",model["architecture"],model,global_default),1)

    def test_explicit_override_beats_cli_and_model(self):
        for override in (0,1,2,3,3.5,4,4.5,5):
            self.assertEqual(resolve_profile(override,2,"video",BASE,NATIVE,2),override)

    def test_cli_beats_native_default(self):
        for profile in (0, 3, 4.5):
            self.assertEqual(resolve_profile(-1,profile,"video",BASE,NATIVE,2),profile)

    def test_non_native_unchanged(self):
        for arch,model,output in [
            (BASE,{},"video"), (BASE,dict(NATIVE,hunyuan15_native_fp16=False),"video"),
            (BASE,dict(NATIVE,hunyuan15_native_fp16="true"),"video"),
            (BASE,dict(NATIVE,dtype="bf16"),"video"),
            (BASE,dict(NATIVE,auto_quantize=True),"video"),
            ("hunyuan_1_5_upsampler",NATIVE,"video"),
            ("ltx2_25_22B",NATIVE,"video"), (BASE,NATIVE,"image"),
        ]:
            self.assertEqual(resolve_profile(-1,0,output,arch,model,4),4)

    def test_invalid_model_profile(self):
        for bad in (True, "1", 1.5, -1, 6):
            with self.assertRaises(ValueError):
                resolve_profile(-1,-1,"video",BASE,dict(NATIVE,default_mmgp_profile=bad),4)

    def test_real_compute_profile_and_upstream_hold(self):
        tree = ast.parse((ROOT/"wgp.py").read_text())
        fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="compute_profile")
        ns = dict(main_profile_hold=None, force_profile_no=-1, args=NS(profile="-1"),
                  get_default_profile=lambda output:4, get_base_model_type=lambda m:BASE if m=="trial" else m,
                  get_model_def=lambda m:NATIVE if m=="trial" else {})
        exec(compile(ast.Module(body=[fn], type_ignores=[]),"wgp.py","exec"),ns)
        compute=ns["compute_profile"]
        self.assertEqual(compute(-1,model_type="trial"),1)
        self.assertEqual(compute(-1,model_type="ltx2_25_22B"),4)
        self.assertEqual(compute(-1),4)
        ns["args"].profile="0"  # upstream force_profile_no was reset after initialization
        self.assertEqual(compute(-1,model_type="trial"),0)
        self.assertEqual(compute(5,model_type="trial"),5)
        self.assertEqual(compute(-1,model_type="ltx2_25_22B"),4)
        ns["main_profile_hold"]=3.5
        self.assertEqual(compute(5,main=True,model_type="trial"),3.5)
        self.assertEqual(compute(5,main=False,model_type="trial"),5)

    def test_main_load_and_hot_cache_same_policy(self):
        tree=ast.parse((ROOT/"wgp.py").read_text())
        funcs={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
        for name in ("load_models","generate_media"):
            calls=[n for n in ast.walk(funcs[name]) if isinstance(n,ast.Call)
                and isinstance(n.func,ast.Name) and n.func.id=="compute_profile"]
            primary=[n for n in calls if len(n.args)>=2 and ast.unparse(n.args[1])=="output_type"]
            self.assertEqual(len(primary),1)
            self.assertTrue(any(k.arg=="model_type" and ast.unparse(k.value)=="model_type" for k in primary[0].keywords))
            for call in calls:
                if call not in primary:
                    self.assertFalse(any(k.arg=="model_type" for k in call.keywords))


if __name__=="__main__":
    unittest.main()
