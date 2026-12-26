import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from scripts.ltx25_motion_desmear import (
    decode, motion_scores, plan_holds, prepare, probe, recover,
    recovery_indices, run_command,
)


class MotionPlanTests(unittest.TestCase):
    def test_recovery_is_exact_before_regeneration(self):
        original = np.arange(33)
        scores = np.arange(len(original))
        for mode in ("adaptive", "uniform"):
            holds = plan_holds(scores, mode=mode, cap=73)
            self.assertEqual((sum(holds)-1) % 8, 0)
            self.assertLessEqual(sum(holds), 73)
            self.assertEqual(len(holds), len(original))
            expanded = np.repeat(original, holds)
            np.testing.assert_array_equal(expanded[recovery_indices(holds)], original)

    def test_adaptive_prioritizes_high_motion(self):
        scores = np.concatenate([np.zeros(8), np.full(8, 10), np.zeros(17)])
        holds = plan_holds(scores, cap=49)
        self.assertTrue(all(n == 2 for n in holds[8:16]))
        self.assertTrue(all(n == 1 for n in holds[:8]))

    def test_cap_and_static_clip(self):
        self.assertEqual(plan_holds(np.zeros(33)), [1]*33)
        self.assertLessEqual(sum(plan_holds(np.ones(121), "uniform")), 241)
        with self.assertRaises(ValueError):
            plan_holds(np.ones(121), cap=97)
        with self.assertRaises(ValueError):
            recovery_indices([1, 0])

    def test_motion_score_is_zero_for_static_frames(self):
        frames = np.zeros((9, 64*64*3//2), dtype=np.uint8)
        np.testing.assert_array_equal(motion_scores(frames, 64, 64), np.zeros(9))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
class IntegrationTest(unittest.TestCase):
    def test_prepare_and_recover_identity_with_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source.mp4"
            run_command(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                         "testsrc2=size=64x64:rate=24", "-f", "lavfi", "-i",
                         "anullsrc=r=48000:cl=mono", "-t", "0.7083333333",
                         "-c:v", "libx264", "-crf", "0", "-c:a", "aac", src])
            job = root / "job"
            manifest = prepare(src, job, "uniform", 0.75, 49, 123)
            result = root / "result.mp4"
            recover(job, job / "expanded.mp4", result)
            self.assertEqual(probe(src), probe(result))
            self.assertEqual(probe(result)["audio_streams"], 1)
            np.testing.assert_array_equal(decode(src, probe(src)), decode(result, probe(result)))
            self.assertEqual(json.loads((job / "dilated.json").read_text())["spatial_upsampling"],
                             "ltx25_refine*1")
            self.assertEqual(sum(manifest["holds"]), manifest["expanded_frames"])
            with self.assertRaises(ValueError):
                recover(job, src, root / "wrong.mp4")


if __name__ == "__main__":
    unittest.main()
