import json
from pathlib import Path
import tempfile
import unittest
from shared.utils.ltx25_msr_steps import plan_steps, selected_sigmas, POLICY, ONE_STEP, TWO_STEP


class MixedStepsTests(unittest.TestCase):
    def test_motion_policy(self):
        means, steps = plan_steps([[16.62], [17.055], [15.124]])
        self.assertEqual(steps, [2, 2, 1])
        self.assertEqual(plan_steps([[0], [0], [0]])[1], [2, 2, 2])
        self.assertEqual(plan_steps([[1], [2], [3]])[1], [1, 1, 2])
        for invalid in ([[float("nan")], [1], [2]], [[-1],[1],[2]], [[], [1], [2]], [[1]]):
            with self.assertRaises(ValueError):
                plan_steps(invalid)

    def test_opt_in_and_manifest(self):
        self.assertEqual(selected_sigmas("nonexistent", False, None), TWO_STEP)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = root / "anchor-manifest.json"
            queue.touch()
            window = root / "window-01"
            window.mkdir()
            source = window / "source-rgb.npy"
            source.touch()
            manifest = window / "manifest.json"
            for steps, sigmas in ((1, ONE_STEP), (2, TWO_STEP)):
                manifest.write_text(json.dumps(dict(mode="msr_full_raw", msr_steps=steps, msr_steps_policy=POLICY)))
                self.assertEqual(selected_sigmas(source, True, queue), sigmas)
            manifest.write_text(json.dumps(dict(mode="msr_full_raw", msr_steps=True, msr_steps_policy=POLICY)))
            with self.assertRaises(ValueError):
                selected_sigmas(source, True, queue)
            with self.assertRaises(ValueError):
                selected_sigmas(source, True, None)


if __name__ == "__main__":
    unittest.main()
