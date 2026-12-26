"""CPU-only tests of the manual staging gates; no nvidia-smi or GPU calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import v100_qualify as q

GPU = "GPU-11111111-2222-3333-4444-555555555555"
OTHER = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


class QualificationTests(unittest.TestCase):
    def test_idle_v100(self):
        self.assertEqual(q.check_gpu(GPU, [[GPU, "Tesla V100-PCIE-32GB", "32768", "0", "38"]],
                                     [[OTHER, "123"]])[0], GPU)

    def test_reject_busy_or_wrong_card(self):
        for name, used, temp, apps in [
            ("Tesla V100", "0", "38", [[GPU, "123"]]),
            ("Tesla V100", "1024", "38", []),
            ("Tesla V100", "0", "80", []),
            ("Quadro M2000", "0", "38", []),
            ("Tesla V100", "0", "38", [["[N/A]", "123"]]),
        ]:
            with self.subTest(name=name, used=used, temp=temp, apps=apps):
                with self.assertRaises(ValueError):
                    q.check_gpu(GPU, [[GPU, name, "32768", used, temp]], apps)

    def test_links_are_independent_directory_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "nested").mkdir()
            original = source / "nested/model"
            original.write_text("existing")
            view = root / "view"
            with patch.object(q, "read_only", return_value=True):
                q.build_view(source, view)
            link = view / "nested/model"
            self.assertTrue(link.is_symlink())
            self.assertEqual(link.read_text(), "existing")
            link.unlink()
            self.assertEqual(original.read_text(), "existing")

    def test_reject_writable_and_symlink_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(q, "read_only", return_value=False):
                with self.assertRaises(ValueError):
                    q.build_view(root, root / "view")
            (root / "alias").symlink_to("/tmp", target_is_directory=True)
            with patch.object(q, "read_only", return_value=True):
                with self.assertRaises(ValueError):
                    q.build_view(root, root / "view")

    def test_commands_do_not_force_profile_dtype_or_download(self):
        cmd = q.command("video", Path("/stage"), Path("/stage/settings.json"))
        for flag in ("--offline", "--gpu", "--no-deepy-scheduler"):
            self.assertIn(flag, cmd)
        for flag in ("--profile", "--fp16", "--bf16"):
            self.assertNotIn(flag, cmd)
        self.assertIn("--dry-run", q.command("dry-run", Path("/stage"), Path("/stage/settings.json")))

    def test_gpu_action_without_consent_fails_early(self):
        from types import SimpleNamespace
        with self.assertRaisesRegex(ValueError, "explicit --execute"):
            q.run(SimpleNamespace(execute=False))


if __name__ == "__main__":
    unittest.main()
