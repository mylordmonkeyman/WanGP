"""Qualification-only MSR LoRA schedules for native LTX denoising stages."""
import os

from shared.utils.loras_mutipliers import expand_slist

MODE_ENV = "WAN2GP_LTX25_MSR_STAGE2_TEST"
LORA = "LTX-2.5-Licon-MSR-V1_bf16.safetensors"
DFR_LORA = "ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors"
DFR_CASES = ("dfr", "dfr-nad", "dfr-2step", "dfr-sparse", "dfr-fast")
DFR_POSITIONS = (24, 48, 72, 96, 120)
CASES = {"control": "", "all": "0;1", "late": "0;0,1,1", "latent": "0;1",
         **{mode: "0;0.5" for mode in DFR_CASES}}


def dfr_stage2_positions(mode):
    if mode not in DFR_CASES:
        raise ValueError("Not a DFR case")
    return (24, 72, 120) if mode in ("dfr-sparse", "dfr-fast") else DFR_POSITIONS


def stage2_steps(mode):
    return 2 if mode in ("dfr-2step", "dfr-fast") else 3


def dfr_stage2_sigmas(mode, sigmas):
    """Keep the first and final nonzero noise levels; optionally omit the middle evaluation."""
    values = list(sigmas)
    if (mode not in DFR_CASES or len(values) != 4 or values[-1] != 0
            or not all(a > b for a, b in zip(values, values[1:]))):
        raise ValueError("Expected the original descending three-step DFR schedule ending in zero")
    return [values[0], values[2], values[3]] if stage2_steps(mode) == 2 else values


def adapter_for(mode):
    return DFR_LORA if mode in DFR_CASES else LORA
LATENT_SIGMAS = (0.725, 0.421875, 0.0)


def phase_switch(mode, phase, steps):
    expected_steps = {1: 8, 2: stage2_steps(mode), 3: len(LATENT_SIGMAS)-1}
    if (mode not in CASES or phase not in expected_steps
            or steps != expected_steps[phase] or (phase == 3 and mode != "latent")):
        raise ValueError("Unsupported MSR qualification stage or step count")
    # Reuse MMGP phase 1 for both ordinary stages; phase 2 only for Stage 3.
    return steps if phase == 1 or (mode == "latent" and phase == 2) else 0


def validate_loaded(mode, loras_selected, adapter_count):
    if mode not in CASES:
        raise ValueError("Unsupported integrated MSR test case")
    files = [os.path.basename(str(p)) for p in (loras_selected or [])]
    expected = [] if mode == "control" else [adapter_for(mode)]
    if files != expected or adapter_count != len(expected):
        raise ValueError(f"Integrated MSR {mode}: expected {expected} and {len(expected)} loaded adapters; got {files}, {adapter_count}")


def verify_stage(mode, slists, phase, steps):
    """Expand exactly as DistilledPipeline passes them to MMGP."""
    switch = phase_switch(mode, phase, steps)
    count = len(slists["phase1"]) if slists is not None else 0
    if mode == "control":
        if count:
            raise ValueError("Integrated MSR control cannot have LoRAs")
        return [0.0]*steps
    if count != 1:
        raise ValueError("Integrated MSR variant requires exactly one scheduled adapter")
    actual = expand_slist(slists,0,steps,switch,steps)
    if isinstance(actual,(int,float)):
        actual = [float(actual)]*steps
    expected = ([0.0]*steps if phase == 1 or (mode == "latent" and phase == 2) else
                [1.0]*steps if mode in ("all", "latent") else
                [0.5]*steps if mode in DFR_CASES else [0.0,1.0,1.0])
    if actual != expected:
        raise ValueError(f"Integrated MSR {mode}, stage {phase}: {actual} != {expected}")
    return actual


def audit_stage(mode, slists, phase, steps, update):
    """Check schedule then apply the ordinary upstream activation and log it."""
    actual=verify_stage(mode,slists,phase,steps)
    update()
    print(f"[LTX25_MSR_STAGE2_TEST] case={mode} stage={phase} schedule={actual}",flush=True)
