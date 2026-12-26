"""Dependency-free regression checks for sequential CFG optional inputs."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "models/hyvideo/diffusion/pipelines/pipeline_hunyuan_video.py"


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        return FakeTensor(self.values[index])

    def unsqueeze(self, index):
        assert index == 0
        return FakeTensor([self.values])


class SequentialCFGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        module = ast.parse(PIPELINE.read_text())
        calls = [
            node for node in ast.walk(module)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "transformer"
            and any(kw.arg == "x_id" and isinstance(kw.value, ast.Name)
                    and kw.value.id == "j" for kw in node.keywords)
        ]
        assert len(calls) == 1
        cls.args = {kw.arg: compile(ast.Expression(kw.value), str(PIPELINE), "eval")
                    for kw in calls[0].keywords}

    def test_optional_inputs_absent(self):
        for keyword, variable in (
            ("ref_latents", "ref_latents"),
            ("byt5_text_states", "byt5_embeddings"),
            ("byt5_text_mask", "byt5_masks"),
            ("guidance", "guidance_expand"),
        ):
            for j in (0, 1):
                with self.subTest(keyword=keyword, branch=j):
                    self.assertIsNone(eval(self.args[keyword], {}, {variable: None, "j": j}))

    def test_optional_inputs_present_slice_each_branch(self):
        for keyword, variable in (
            ("ref_latents", "ref_latents"),
            ("byt5_text_states", "byt5_embeddings"),
            ("byt5_text_mask", "byt5_masks"),
            ("guidance", "guidance_expand"),
        ):
            for j in (0, 1):
                with self.subTest(keyword=keyword, branch=j):
                    actual = eval(self.args[keyword], {}, {variable: FakeTensor([10, 20]), "j": j})
                    self.assertEqual(actual.values, [[10, 20][j]])


if __name__ == "__main__":
    unittest.main()
