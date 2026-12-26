"""CPU checks for model scope and pre-encode RGB degrid."""
import unittest

import numpy as np
from shared.hunyuan15_degrid import STRENGTH_ENV, apply_rgb_video, resolve_strength


class HunyuanDegridTests(unittest.TestCase):
    def test_scope_and_override(self):
        self.assertEqual(resolve_strength(True, True, {}), 1)
        self.assertEqual(resolve_strength(True, False, {}), 0)
        self.assertEqual(resolve_strength(False, True, {STRENGTH_ENV: "1"}), 0)
        self.assertEqual(resolve_strength(True, True, {STRENGTH_ENV: "0"}), 0)
        self.assertEqual(resolve_strength(True, False, {STRENGTH_ENV: "0.6"}), 0.6)
        for bad in ("NaN", "inf", "-0.1", "1.1", "x"):
            with self.assertRaises(ValueError):
                resolve_strength(True, True, {STRENGTH_ENV: bad})

    def test_zero_strength_and_still(self):
        rng = np.random.default_rng(42)
        video = rng.integers(0, 256, (3, 3, 64, 72), dtype=np.uint8)
        orig = video.copy()
        self.assertIs(apply_rgb_video(video, 0), video)
        np.testing.assert_array_equal(video, orig)
        still = video[:, :1]
        self.assertIs(apply_rgb_video(still, 1), still)
        np.testing.assert_array_equal(video, orig)

    def test_phase_suppression_and_chroma(self):
        h, w = 128, 192
        y, x = np.mgrid[:h, :w]
        base = 100 + 20*np.sin(2*np.pi*x/51) + 10*np.cos(2*np.pi*y/83)
        artifact = 7*np.cos(2*np.pi*x/4) + 5*np.sin(2*np.pi*(x+y)/8)
        clean = np.stack([base+25, base, base-20]).round().astype(np.uint8)
        dirty = np.stack([base+25+artifact, base+artifact, base-20+artifact]).round().astype(np.uint8)
        frames = np.repeat(dirty[:, None], 3, axis=1)
        before = frames.copy()
        self.assertIs(apply_rgb_video(frames, 1), frames)
        core = np.s_[:, :, 24:-24, 24:-24]
        target = clean[:, None].astype(float)
        self.assertLess(np.mean((frames.astype(float)-target)[core]**2),
                        0.16*np.mean((before.astype(float)-target)[core]**2))
        np.testing.assert_array_equal(frames[0].astype(int)-frames[1],
                                      before[0].astype(int)-before[1])
        np.testing.assert_array_equal(frames[1].astype(int)-frames[2],
                                      before[1].astype(int)-before[2])
        np.testing.assert_array_equal(frames[:,0], frames[:,1])

    def test_strided_odd_size_and_gamut(self):
        rng = np.random.default_rng(0)
        tchw = rng.integers(0, 256, (2,3,65,73), dtype=np.uint8)
        video = tchw.transpose(1,0,2,3)
        before = video.copy().astype(int)
        apply_rgb_video(video, 1)
        np.testing.assert_array_equal(video[0].astype(int)-video[1],
                                      before[0]-before[1])
        np.testing.assert_array_equal(video[1].astype(int)-video[2],
                                      before[1]-before[2])


if __name__ == "__main__":
    unittest.main()
