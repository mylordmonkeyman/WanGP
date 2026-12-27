"""Conservative, opt-in mixed MSR step policy for the bounded three-window chain."""
import json
import math
from pathlib import Path

POLICY = "relative_mean_motion_v1"
# Protect windows within 95% of the strongest window's mean motion.
PROTECT_RATIO = 0.95
TWO_STEP = (0.725, 0.421875, 0.0)
ONE_STEP = (0.421875, 0.0)


def plan_steps(window_scores):
    if len(window_scores) != 3:
        raise ValueError("Mixed MSR step policy requires three windows")
    means = []
    for scores in window_scores:
        values = [float(x) for x in scores]
        if not values or any(not math.isfinite(x) or x < 0 for x in values):
            raise ValueError("Invalid MSR motion scores")
        means.append(sum(values) / len(values))
    peak = max(means)
    steps = [2 if peak <= 0 or m >= PROTECT_RATIO * peak else 1 for m in means]
    return means, steps


def selected_sigmas(source, enabled, queue_manifest):
    """Default two-step schedule is untouched; trust only qualified raw windows."""
    if not enabled:
        return TWO_STEP
    p = Path(source).resolve(strict=True)
    if queue_manifest is None or p.name != "source-rgb.npy":
        raise ValueError("Mixed MSR steps require the chained raw queue")
    root = Path(queue_manifest).resolve(strict=True).parent
    if not p.is_relative_to(root):
        raise ValueError("Mixed MSR source must be inside the queue directory")
    manifest = json.loads((p.parent / "manifest.json").read_text())
    steps = manifest.get("msr_steps")
    if (manifest.get("mode") != "msr_full_raw" or manifest.get("msr_steps_policy") != POLICY
            or type(steps) is not int or steps not in (1, 2)):
        raise ValueError("Invalid mixed MSR step manifest")
    return ONE_STEP if steps == 1 else TWO_STEP
