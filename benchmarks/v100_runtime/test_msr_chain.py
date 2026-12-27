"""CPU-only tests for the CLI chain boundary and strict input validation."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import ltx25_msr_chain as chain


class ChainTests(unittest.TestCase):
    def settings(self):
        return dict(model_type=chain.MODEL, prompt="A woman walking in a market",
                    seed=42, video_length=121, resolution="832x480",
                    num_inference_steps=8, output_filename="msr-source")

    def test_validation(self):
        chain.validate_source_settings(self.settings())
        for overrides in (dict(activated_loras=["other"]), dict(image_start="image.png"),
                          dict(video_length=49), dict(seed=-1), dict(overrides="x"),
                          dict(output_filename="other")):
            with self.assertRaises(ValueError):
                chain.validate_source_settings(dict(self.settings(), **overrides))

    def test_chain_order_and_cleanup(self):
        class Model:
            pass
        model = Model()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = root / "settings.json"
            settings.write_text(json.dumps(self.settings()))
            job = root / "output"
            job.mkdir()
            args = SimpleNamespace(offline=True, output_dir=str(job), process=str(settings))
            cfg = dict(keep_models_loaded=True, keep_loras_loaded="on")
            state = {"gen": {}}
            calls = []
            info = {"frames":121}
            def process(queue, state, retain_for_followup=False):
                calls.append(retain_for_followup)
                if retain_for_followup:
                    self.assertTrue(state["gen"]["_ltx25_msr_retain"])
                    (job / "msr-source.mp4").touch()
                else:
                    self.assertNotIn("_ltx25_msr_retain", state["gen"])
                    self.assertEqual(os.environ["WAN2GP_LTX25_MSR_QUEUE_MANIFEST"], str(job / "anchor-manifest.json"))
                return True
            with patch.dict(os.environ, {}, clear=True), \
                 patch.object(chain, "prepare_followup", return_value=(info, [(0,121)], [job/"window-01"], [73])), \
                 patch.object(chain, "recover_raw", return_value=None), \
                 patch.object(chain, "fuse_windows", return_value=None), \
                 patch.object(chain.full, "encode"), patch.object(chain.full, "probe", return_value=info):
                self.assertTrue(chain.run_chain([1], state, args, cfg, lambda *x: ([2], None), process, lambda: model))
                self.assertNotIn("WAN2GP_LTX25_MSR_QUEUE_MANIFEST", os.environ)
            self.assertEqual(calls,[True,False])
            self.assertTrue(json.loads((job/"benchmark.json").read_text())["checkpoint_instance_reused"])

    def test_source_failure_does_not_refine(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root/"settings.json"
            p.write_text(json.dumps(self.settings()))
            out = root/"output"
            out.mkdir()
            state = {"gen":{}}
            with patch.dict(os.environ, {}, clear=True), patch.object(chain,"prepare_followup") as prep:
                self.assertFalse(chain.run_chain([1], state, SimpleNamespace(offline=True, output_dir=str(out), process=str(p)),
                    dict(keep_models_loaded=True, keep_loras_loaded="on"), None, lambda *a,**k: False, lambda: None))
                prep.assert_not_called()
                self.assertNotIn("_ltx25_msr_retain", state["gen"])


if __name__ == "__main__":
    unittest.main()
