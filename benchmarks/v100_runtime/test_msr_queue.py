"""CPU regressions for the optional MSR batch source router."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from shared.utils.ltx25_msr_queue import file_anchor_digest, normalized_anchor_digest, resolve_source, load_raw_msr_frames


class MSRQueueRoutingTests(unittest.TestCase):
    def test_rgb_roundtrip(self):
        rgb = np.arange(256, dtype=np.uint8).reshape(16, 16)
        rgb = np.stack([rgb, rgb[::-1], rgb.T], axis=-1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "anchor.png"
            Image.fromarray(rgb).save(path)
            for dtype in (np.float32, np.float16):
                chw = (rgb.astype(np.float32)/127.5-1).transpose(2, 0, 1).astype(dtype)
                self.assertEqual(normalized_anchor_digest(chw), file_anchor_digest(path))

    def test_reordered_and_unknown_anchors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = {}
            inputs = []
            for i in range(3):
                window = root / f"window-{i:02d}"
                window.mkdir()
                path = window / "expanded.mp4"
                path.touch()
                rgb = np.random.default_rng(i).integers(0, 256, (8, 8, 3), dtype=np.uint8)
                anchor = window / "anchor.png"
                Image.fromarray(rgb).save(anchor)
                entries[file_anchor_digest(anchor)] = str(path.relative_to(root))
                inputs.append((rgb.transpose(2, 0, 1), path))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(version=1, anchors=entries)))
            for chw, path in inputs[::-1]:
                self.assertEqual(resolve_source(manifest, chw)[0], str(path))
            with self.assertRaisesRegex(ValueError, "did not exactly match"):
                resolve_source(manifest, np.zeros((3, 8, 8), dtype=np.uint8))
            entries[normalized_anchor_digest(inputs[0][0])] = "../expanded.mp4"
            manifest.write_text(json.dumps(dict(version=1, anchors=entries)))
            with self.assertRaises((ValueError, FileNotFoundError)):
                resolve_source(manifest, inputs[0][0])


    def test_exact_raw_expansion_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source-rgb.npy"
            rgb = np.random.default_rng(5).integers(0, 256, (5, 32, 64, 3), dtype=np.uint8)
            np.save(path, rgb, allow_pickle=False)
            holds = [2, 2, 2, 2, 1]
            manifest = path.parent / "manifest.json"
            info = dict(width=64, height=32, frames=5, fps="24")
            data = dict(source_info=info, holds=holds, expanded_frames=9, mode="msr_full_raw")
            manifest.write_text(json.dumps(data))
            np.testing.assert_array_equal(load_raw_msr_frames(path, 64, 32, 9, 24.0),
                                          np.repeat(rgb, holds, axis=0))
            route = path.parent / "anchor-manifest.json"
            route.write_text(json.dumps(dict(version=1, anchors={
                normalized_anchor_digest(rgb[0].transpose(2,0,1)): path.name})))
            self.assertEqual(resolve_source(route, rgb[0].transpose(2,0,1))[0], str(path))
            with self.assertRaises(ValueError):
                load_raw_msr_frames(path, 64, 32, 9, 25.0)
            data["holds"] = [1, 2, 2, 2, 1]
            manifest.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_raw_msr_frames(path, 64, 32, 9, 24.0)


if __name__ == "__main__":
    unittest.main()
