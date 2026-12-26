import tempfile
from pathlib import Path
import shutil
import unittest

import numpy as np

from scripts import ltx25_motion_desmear as full
from scripts.ltx25_targeted_desmear import (
    blend_core, compose, make_plan, prepare, roi_scores,
)


class TargetPlanTest(unittest.TestCase):
    def test_select_hot_interval_and_legal_grid(self):
        scores = np.zeros(121)
        scores[40:64] = 12
        p = make_plan(scores)
        self.assertEqual((p["start"], p["stop"], p["lo"], p["hi"]), (40, 64, 32, 72))
        self.assertEqual(p["expanded_frames"], 65)
        np.testing.assert_array_equal(
            np.repeat(np.arange(40), p["holds"])[full.recovery_indices(p["holds"])],
            np.arange(40))

    def test_clipping_edges_and_abstain(self):
        p = make_plan(np.ones(24), core=24)
        self.assertEqual((p["lo"], p["hi"]), (0, 24))
        with self.assertRaises(ValueError):
            make_plan(np.zeros(121))
        with self.assertRaises(ValueError):
            make_plan(np.ones(121), start=100)
        self.assertEqual(make_plan(np.zeros(121), start=40)["start"], 40)

    def test_blend_changes_only_core(self):
        source = np.zeros((121, 3), np.uint8)
        p = make_plan(np.ones(121), start=40)
        result = blend_core(source, np.full((40, 3), 200, np.uint8), p)
        self.assertTrue(np.all(result[:40] == 0))
        self.assertTrue(np.all(result[64:] == 0))
        self.assertTrue(np.all(result[44:60] == 200))
        self.assertTrue(0 < result[40, 0] < result[43, 0] < 200)
        self.assertEqual(result[40, 0], result[63, 0])
        self.assertTrue(np.all(source == 0))

    def test_roi_excludes_unrelated_motion(self):
        f = np.zeros((9,64*64*3//2), np.uint8)
        f[4, :64*64].reshape(64,64)[:, :32] = 255
        self.assertEqual(float(roi_scores(f,64,64,[.5,0,1,1]).max()), 0)
        self.assertGreater(float(roi_scores(f,64,64,[0,0,.5,1]).max()), 100)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
class TargetIntegrationTest(unittest.TestCase):
    def test_lossless_round_trip_with_audio(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            src = root / "source.mp4"
            full.run_command(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                              "testsrc2=size=64x64:rate=24", "-f", "lavfi", "-i",
                              "anullsrc=r=48000:cl=mono", "-t", "2.375",
                              "-c:v", "libx264", "-crf", "0", "-c:a", "aac", src])
            job = root / "job"
            prepare(src, job, start=16)
            segment = job / "segment"
            recovered = segment / "identity.mp4"
            full.recover(segment, segment / "expanded.mp4", recovered)
            result = job / "result.mp4"
            compose(job, recovered, result)
            info = full.probe(src)
            self.assertEqual(full.probe(result), info)
            np.testing.assert_array_equal(full.decode(src, info), full.decode(result, info))

if __name__ == "__main__":
    unittest.main()
