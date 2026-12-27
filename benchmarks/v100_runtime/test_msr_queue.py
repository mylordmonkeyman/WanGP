"""CPU regressions for the optional MSR batch source router."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from shared.utils.ltx25_msr_queue import file_anchor_digest, normalized_anchor_digest, resolve_source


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


if __name__ == "__main__":
    unittest.main()
