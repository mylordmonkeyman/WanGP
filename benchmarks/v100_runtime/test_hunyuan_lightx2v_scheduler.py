"""CPU-only checks for the opt-in Hunyuan LightX2V FP16 scheduler."""
import importlib.util
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
try:
    import torch
    import diffusers
except ImportError:
    torch = None

if torch is not None:
    path = ROOT / "models/hyvideo/diffusion/schedulers/scheduling_flow_match_discrete.py"
    spec = importlib.util.spec_from_file_location("_test_hy15_scheduler", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    Scheduler = mod.FlowMatchDiscreteScheduler


@unittest.skipIf(torch is None, "Requires CPU PyTorch and diffusers")
class LightX2VSchedulerTests(unittest.TestCase):
    def test_schedule_matches_reference(self):
        reference = Scheduler(shift=9, lightx2v_fp16_distill=True)
        baseline = Scheduler(shift=9)
        for scheduler in (reference, baseline):
            scheduler.set_timesteps(4, device="cpu")
        expected = torch.tensor([1, 27/28, 0.9, 0.75, 0])
        torch.testing.assert_close(reference.sigmas, expected)
        torch.testing.assert_close(reference.timesteps, baseline.timesteps)
        self.assertEqual(len(reference.timesteps), 4)

    def test_reference_update_and_rounding(self):
        for dtype in (torch.float16, torch.float32):
            scheduler = Scheduler(shift=9, lightx2v_fp16_distill=True)
            scheduler.set_timesteps(4, device="cpu")
            x = torch.tensor([0.12345, -0.67891, 2.345], dtype=dtype)
            for i, t in enumerate(scheduler.timesteps):
                flow = torch.tensor([0.23, -0.17, 0.64], dtype=torch.float16)
                expected = x.float() - scheduler.sigmas[i].item() * flow.float()
                if i < 3:
                    expected = expected + scheduler.sigmas[i + 1].item() * flow.float()
                expected = expected.half().to(dtype)
                x = scheduler.step(flow, t, x, return_dict=False)[0]
                self.assertEqual(x.dtype, dtype)
                torch.testing.assert_close(x, expected, rtol=0, atol=0)
            scheduler.set_timesteps(4, device="cpu")
            self.assertIsNone(scheduler.step_index)

    def test_default_keeps_fp32_euler(self):
        scheduler = Scheduler(shift=5)
        scheduler.set_timesteps(8, device="cpu")
        x = torch.tensor([0.12345], dtype=torch.float16)
        flow = torch.tensor([0.2345], dtype=torch.float16)
        expected = x.float() + flow.float() * (scheduler.sigmas[1] - scheduler.sigmas[0])
        result = scheduler.step(flow, scheduler.timesteps[0], x).prev_sample
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_invalid_experiment_settings_rejected(self):
        for shift, steps, reverse in ((9, 6, True), (5, 4, True), (9, 4, False)):
            with self.subTest(shift=shift, steps=steps, reverse=reverse):
                scheduler = Scheduler(shift=shift, reverse=reverse, lightx2v_fp16_distill=True)
                with self.assertRaises(ValueError):
                    scheduler.set_timesteps(steps, device="cpu")


if __name__ == "__main__":
    unittest.main()
