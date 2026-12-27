"""CPU checks for direct MSR window recovery and strict routing."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scripts.ltx25_msr_chain import DirectWindowSink
from scripts import ltx25_motion_desmear as full


class DirectWindowTests(unittest.TestCase):
    def test_recovery_and_color_conversion(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "window-01"
            p.mkdir()
            info = dict(width=32, height=32, fps="24", frames=3)
            holds = [2, 2, 5]
            (p / "manifest.json").write_text(json.dumps(dict(
                expanded_frames=9, holds=holds, source_info=info)))
            rgb = np.random.default_rng(42).integers(0, 256, (9, 32, 32, 3), dtype=np.uint8)
            sink = DirectWindowSink([p], info)
            name = "msr-window-01"
            with self.assertRaises(RuntimeError):
                sink.finish([p])
            for wrong in (rgb[:-1], rgb.astype(np.float32)):
                with self.assertRaises(ValueError):
                    sink(name, wrong, 24)
            with self.assertRaises(ValueError):
                sink(name, rgb, 25)
            with self.assertRaises(ValueError):
                sink("unknown", rgb, 24)
            sink(name, rgb, 24)
            clip = sink.finish([p])[0]
            self.assertEqual(clip.shape, (3, 32*32*3//2))
            # Reference: convert every frame, then apply recovery. Direct path
            # converts the retained subset only, which must be exactly equal.
            reference = full.run_command(["ffmpeg", "-v", "error", "-f", "rawvideo",
                "-pixel_format", "rgb24", "-video_size", "32x32", "-framerate", "24",
                "-i", "pipe:0", "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"],
                input=rgb.tobytes(), capture_output=True).stdout
            reference = np.frombuffer(reference, np.uint8).reshape(9, -1)
            np.testing.assert_array_equal(clip, reference[[0,2,4]])
            with self.assertRaises(ValueError):
                sink(name, rgb, 24)


if __name__ == "__main__":
    unittest.main()
