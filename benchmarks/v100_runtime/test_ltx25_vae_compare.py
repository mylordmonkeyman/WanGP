"""CPU-only tests for LTX VAE audit bounds and metrics."""
import importlib.util
import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / "models/ltx2/ltx_pipelines/utils/vae_compare.py"
spec = importlib.util.spec_from_file_location("ltx_vae_compare_test", path)
audit = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = audit
spec.loader.exec_module(audit)


class AuditTests(unittest.TestCase):
    def test_bounded_mid_clip(self):
        plan = audit.audit_plan((1, 128, 16, 14, 26))
        self.assertEqual((plan.start, plan.count, plan.width, plan.height, plan.frames),
                         (7, 2, 832, 448, 9))
        self.assertEqual(plan.min_free_gib, 12)

    def test_large_resolution_and_bounds(self):
        with self.assertRaises(ValueError):
            audit.audit_plan((1,128,16,22,40), 2)
        plan = audit.audit_plan((1,128,16,22,40), 1)
        self.assertEqual((plan.frames, plan.width, plan.height), (1,1280,704))
        with self.assertRaises(ValueError):
            audit.audit_plan((1,128,16,30,40), 1)
        with self.assertRaises(ValueError):
            audit.audit_plan((1,128,16,14,26), 3)

    def test_disabled(self):
        self.assertIsNone(audit.capture(None, {}))

    def test_pixel_metrics(self):
        a = np.zeros((2, 3, 4, 3), dtype=np.uint8)
        self.assertTrue(audit.difference(a, a)["identical_bytes"])
        b = np.full_like(a, 2)
        result = audit.difference(a,b)
        self.assertEqual(result["mean_absolute_pixel_difference"], 2)
        self.assertEqual(result["max_absolute_pixel_difference"], 2)
        self.assertAlmostEqual(result["psnr_db"], 42.1102, places=3)
        self.assertFalse(result["identical_bytes"])


if __name__ == "__main__":
    unittest.main()
