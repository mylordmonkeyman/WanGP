"""Qualification-only validation for existing two-phase LTX LoRA scheduling."""
import os

from shared.utils.loras_mutipliers import expand_slist

MODE_ENV = "WAN2GP_LTX25_MSR_STAGE2_TEST"
LORA = "LTX-2.5-Licon-MSR-V1_bf16.safetensors"
CASES = {"control": "", "all": "0;1", "late": "0;0,1,1"}


def validate_loaded(mode, loras_selected, adapter_count):
    if mode not in CASES:
        raise ValueError("Unsupported integrated MSR test case")
    files = [os.path.basename(str(p)) for p in (loras_selected or [])]
    expected = [] if mode == "control" else [LORA]
    if files != expected or adapter_count != len(expected):
        raise ValueError(f"Integrated MSR {mode}: expected {expected} and {len(expected)} loaded adapters; got {files}, {adapter_count}")


def verify_stage(mode, slists, phase, steps):
    """Expand exactly as DistilledPipeline passes them to MMGP."""
    if mode not in CASES or phase not in (1,2) or steps != (8 if phase==1 else 3):
        raise ValueError("Integrated MSR qualification requires native 8+3 steps")
    count = len(slists["phase1"]) if slists is not None else 0
    if mode == "control":
        if count:
            raise ValueError("Integrated MSR control cannot have LoRAs")
        return [0.0]*steps
    if count != 1:
        raise ValueError("Integrated MSR variant requires exactly one scheduled adapter")
    switch = steps if phase==1 else 0
    actual = expand_slist(slists,0,steps,switch,steps)
    if isinstance(actual,(int,float)):
        actual = [float(actual)]*steps
    expected = ([0.0]*8 if phase==1 else
                [1.0]*3 if mode=="all" else [0.0,1.0,1.0])
    if actual != expected:
        raise ValueError(f"Integrated MSR {mode}, stage {phase}: {actual} != {expected}")
    return actual


def audit_stage(mode, slists, phase, steps, update):
    """Check schedule then apply the ordinary upstream activation and log it."""
    actual=verify_stage(mode,slists,phase,steps)
    update()
    print(f"[LTX25_MSR_STAGE2_TEST] case={mode} stage={phase} schedule={actual}",flush=True)
