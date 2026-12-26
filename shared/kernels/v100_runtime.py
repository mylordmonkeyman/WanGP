"""Request-local policy for the WanGP SM70 extensions.

This is an eligibility layer, not a kernel implementation or a hook into the
upstream dispatcher. It never loads a native library, converts a tensor,
changes global Torch/MMGP settings, or modifies the environment. Callers must
still validate actual operands, current stream and buffer lifetimes before
launching. No Torch import is needed for CPU-only policy tests.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache, wraps
import os
from threading import Lock
from typing import Mapping

SM70 = (7, 0)
LTX_MODELS = frozenset({"ltx2_25_22B", "ltx2_25_22B_distilled"})
LTX_ARCH = "ltx2_25_22B"
HY_ARCHES = frozenset({"hunyuan_1_5_t2v", "hunyuan_1_5_i2v"})
STAGES = frozenset({"stage1", "stage2"})
GROUPS = frozenset(f"{stage}:{shape}" for stage in STAGES
                   for shape in ("wide", "tall", "balanced"))
CANDIDATE_SHAPES = frozenset({
    (2048, 2048), (4096, 4096), (2048, 4096), (4096, 16384),
    (16384, 4096), (2048, 8192), (8192, 2048), (4096, 2048),
})
RISKY_SHAPE = (4096, 2048)


def _choice(env, name, default, choices):
    value = env.get(name, default).strip().lower()
    if value not in choices:
        raise ValueError(f"{name} must be one of {sorted(choices)}, got {value!r}")
    return value


def _bool(env, name, default):
    value = env.get(name, "1" if default else "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1"


def _positive(env, name, default, *, ceiling=None):
    try:
        value = int(env.get(name, str(default)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value < 1 or (ceiling is not None and value > ceiling):
        raise ValueError(f"{name} is out of range: {value}")
    return value


def _tokens(env, name, default, allowed):
    values = frozenset(x.strip() for x in env.get(name, default).split(",") if x.strip())
    if not values or values - allowed:
        raise ValueError(f"{name} must contain nonempty values from {sorted(allowed)}")
    return values


def _allow_shapes(env):
    parsed = set()
    for item in env.get("LTX25_FP16_GEMM_ALLOW_SHAPES", "").split(","):
        if not item.strip():
            continue
        parts = item.strip().split(":")
        if len(parts) != 4 or parts[0] not in STAGES:
            raise ValueError(f"Invalid LTX25_FP16_GEMM_ALLOW_SHAPES entry: {item!r}")
        try:
            dims = tuple(int(x) for x in parts[1:])
        except ValueError as exc:
            raise ValueError(f"Invalid LTX25_FP16_GEMM_ALLOW_SHAPES entry: {item!r}") from exc
        if any(x < 1 for x in dims):
            raise ValueError(f"Invalid LTX25_FP16_GEMM_ALLOW_SHAPES entry: {item!r}")
        parsed.add((parts[0], *dims))
    return frozenset(parsed)


@dataclass(frozen=True)
class RuntimeConfig:
    candidate_mode: str = "fp32rot"
    candidate_explicit: bool = False
    hadamard: str = "radix4"
    cast: str = "vector8"
    rotation_input: str = "direct"
    output: str = "fused"
    gemm_tune: str = "off"
    workspace: bool = True
    workspace_max_mib: int = 96
    candidate_min_m: int = 64
    candidate_max_m: int = 8192
    disable_risky_stage1: bool = True
    disable_risky_stage2: bool = True
    native_library: str = ""
    auto_build: bool = True
    fp16_enabled: bool = True
    fp16_groups: frozenset[str] = frozenset({"stage2:wide", "stage2:tall", "stage2:balanced"})
    fp16_ops: frozenset[str] = frozenset({"qbytes_mm"})
    fp16_backend: str = "direct"
    fp16_guard: str = "first"
    fp16_min_m: int = 1
    fp16_min_dim: int = 64
    fp16_allow_shapes: frozenset[tuple[str, int, int, int]] = frozenset()

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> RuntimeConfig:
        env = os.environ if env is None else env
        for name in ("WAN2GP_LTX25_E_TEST_4096X2048",
                     "WAN2GP_LTX25_E_TEST_4096X2048_PHASES",
                     "WAN2GP_LTX25_DEFAULT_ON"):
            if name in env:
                raise ValueError(f"{name} is obsolete; use WAN2GP_LTX25_CUBLAS_E_MODE "
                                 "and WAN2GP_LTX25_E_DISABLE_4096X2048_STAGE1/2")
        mode = _choice(env, "WAN2GP_LTX25_CUBLAS_E_MODE", "auto", {"auto", "fp32rot", "off"})
        low = _positive(env, "WAN2GP_LTX25_E_MIN_M", 64, ceiling=65536)
        high = _positive(env, "WAN2GP_LTX25_E_MAX_M", 8192, ceiling=65536)
        if low > high:
            raise ValueError("Candidate E minimum M exceeds maximum M")
        return cls(
            candidate_mode="fp32rot" if mode == "auto" else mode,
            candidate_explicit=mode == "fp32rot",
            hadamard=_choice(env, "WAN2GP_LTX25_HADAMARD", "radix4", {"radix4", "torch", "flat_mm"}),
            cast=_choice(env, "WAN2GP_LTX25_E_CAST", "vector8", {"vector4", "vector8", "torch"}),
            rotation_input=_choice(env, "WAN2GP_LTX25_ROT_INPUT", "direct", {"direct", "staged"}),
            output=_choice(env, "WAN2GP_LTX25_E_OUTPUT", "fused", {"fused", "torch"}),
            gemm_tune=_choice(env, "WAN2GP_LTX25_GEMM_TUNE", "off", {"off", "algo2_m64"}),
            workspace=_bool(env, "WAN2GP_LTX25_E_WORKSPACE", True),
            workspace_max_mib=_positive(env, "LTX25_E_WORKSPACE_MAX_MIB", 96, ceiling=256),
            candidate_min_m=low, candidate_max_m=high,
            disable_risky_stage1=_bool(env, "WAN2GP_LTX25_E_DISABLE_4096X2048_STAGE1", True),
            disable_risky_stage2=_bool(env, "WAN2GP_LTX25_E_DISABLE_4096X2048_STAGE2", True),
            native_library=env.get("LTX25_CUBLAS_E_LIB", ""),
            auto_build=_bool(env, "WAN2GP_LTX25_E_AUTO_BUILD", True),
            fp16_enabled=_bool(env, "WAN2GP_LTX25_FP16_GEMM", True),
            fp16_groups=_tokens(env, "LTX25_FP16_GEMM_GROUPS",
                                "stage2:wide,stage2:tall,stage2:balanced", GROUPS),
            fp16_ops=_tokens(env, "LTX25_FP16_GEMM_OPS", "qbytes_mm", {"mm", "addmm", "qbytes_mm"}),
            fp16_backend=_choice(env, "LTX25_FP16_GEMM_BACKEND", "direct", {"direct", "dispatch"}),
            fp16_guard=_choice(env, "LTX25_FP16_GEMM_GUARD", "first", {"first", "always", "off"}),
            fp16_min_m=_positive(env, "LTX25_FP16_GEMM_MIN_M", 1),
            fp16_min_dim=_positive(env, "LTX25_FP16_GEMM_MIN_DIM", 64),
            fp16_allow_shapes=_allow_shapes(env),
        )


@lru_cache(maxsize=1)
def process_config() -> RuntimeConfig:
    """Snapshot on first eligible request, not import; restart to change flags."""
    return RuntimeConfig.from_env()


@dataclass(frozen=True)
class Device:
    backend: str
    index: int | None = None
    capability: tuple[int, int] | None = None

    @property
    def sm70(self):
        return (self.backend == "cuda" and self.index is not None
                and self.index >= 0 and self.capability == SM70)


def inspect_device(device, *, torch_api=None) -> Device:
    """Probe the requested device, never arbitrarily GPU 0. HIP is not CUDA SM70.

    A bare 'cuda' is resolved to the current logical CUDA device once at request
    entry. Tensor operation checks must supply their explicit device index.
    Device query failures are ineligible; no global CUDA capability is cached.
    """
    if torch_api is None:
        try:
            import torch as torch_api
        except ImportError:
            return Device("unavailable")
    try:
        selected = torch_api.device(device)
        if selected.type != "cuda":
            return Device(selected.type)
        if torch_api.version.hip is not None:
            return Device("hip")
        if not torch_api.cuda.is_available():
            return Device("unavailable")
        index = selected.index
        if index is None:
            index = torch_api.cuda.current_device()
        capability = tuple(torch_api.cuda.get_device_capability(index))
        return Device("cuda", index, capability)
    except (TypeError, ValueError, RuntimeError, AssertionError, IndexError, AttributeError):
        return Device("unavailable")


@dataclass(frozen=True)
class Model:
    model_type: str
    architecture: str
    pipeline: str = ""
    checkpoint_format: str = ""  # actual resolved storage format, not a filename guess
    native_hunyuan_fp16: bool = False
    transformer_dtype: str = ""

    @property
    def ltx(self):
        expected = {"ltx2_25_22B": "two_stage", "ltx2_25_22B_distilled": "distilled"}
        return (self.model_type in LTX_MODELS and self.architecture == LTX_ARCH
                and self.pipeline == expected[self.model_type]
                and self.checkpoint_format == "int8_convrot")

    @property
    def hunyuan(self):
        return (self.architecture in HY_ARCHES and self.native_hunyuan_fp16 is True
                and self.transformer_dtype == "fp16" and self.checkpoint_format == "fp16")


@dataclass(frozen=True)
class Decision:
    eligible: bool
    reason: str

    @property
    def ready(self) -> bool:
        """A preflight-only decision is eligible but never ready to launch."""
        return self.eligible and self.reason == "eligible"


_ALLOW = Decision(True, "eligible")


def _deny(reason):
    return Decision(False, reason)


@dataclass
class Diagnostics:
    """Optional per-request counters; no shape/tensor references or output logging."""
    _counts: Counter = field(default_factory=Counter, init=False, repr=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def record(self, operation: str, decision: Decision):
        with self._lock:
            self._counts[(operation, decision.reason)] += 1

    def snapshot(self):
        with self._lock:
            return {f"{op}:{reason}": count for (op, reason), count in self._counts.items()}


@dataclass
class SelectiveGuard:
    """Per-generation shape state only; never retain tensors or weights."""
    checked: set[tuple] = field(default_factory=set)
    blocked: set[tuple] = field(default_factory=set)
    lock: Lock = field(default_factory=Lock, repr=False)


@dataclass(frozen=True)
class Request:
    model: Model
    device: Device
    config: RuntimeConfig | None
    diagnostics: Diagnostics | None = None
    owner: object | None = None  # identity token, never a model/module reference
    selective_guard: SelectiveGuard = field(default_factory=SelectiveGuard, compare=False, repr=False)


_request: ContextVar[Request | None] = ContextVar("wangp_v100_request", default=None)
_stage: ContextVar[str | None] = ContextVar("wangp_v100_stage", default=None)


@contextmanager
def request_scope(model: Model, device, *, config=None, diagnostics=None, torch_api=None, owner=None):
    """Bind model/device/config; nested requests always start outside denoising.

    Unrelated, Hunyuan-only or unsupported requests do not parse LTX settings.
    No tensor/transformer references are stored. The caller owns the actual
    request lifetime and must enter before any graph lookup or denoising.
    """
    info = inspect_device(device, torch_api=torch_api) if model.ltx or model.hunyuan else Device("unrelated")
    if info.sm70 and model.ltx and config is None:
        config = process_config()
    request = Request(model, info, config, diagnostics, owner)
    rt = _request.set(request)
    st = _stage.set(None)
    try:
        yield request
    finally:
        _stage.reset(st)
        _request.reset(rt)


@contextmanager
def denoising_stage(stage: str):
    if stage not in STAGES:
        raise ValueError(f"Unknown LTX denoising stage: {stage!r}")
    if _request.get() is None:
        raise RuntimeError("V100 denoising stage requires a request scope")
    token = _stage.set(stage)
    try:
        yield
    finally:
        _stage.reset(token)


def scoped_denoising_stage(stage: str):
    """Wrap a stock denoising loop, before its first transformer/graph call.

    Preserve its signature (the upstream helper inspects it), and leave direct
    standalone pipeline calls without a verified request unchanged.
    """
    if stage not in STAGES:
        raise ValueError(f"Unknown LTX denoising stage: {stage!r}")

    def decorate(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            request = current_request()
            if request is None or request.owner is None or not request.model.ltx or not request.device.sm70:
                return fn(*args, **kwargs)
            with denoising_stage(stage):
                return fn(*args, **kwargs)
        return run
    return decorate


def current_request():
    return _request.get()


def current_stage():
    return _stage.get()


def native_hunyuan_eligible(model: Model, device: Device) -> bool:
    """Loader-time eligibility, not proof that the checkpoint keys are valid."""
    return device.sm70 and model.hunyuan


@dataclass(frozen=True)
class Execution:
    """Call-site facts; callers must check the actual tensors and graph state.

    Require explicit device index and all safety facts. Graph replay may bypass
    Python entirely: use requires_eager BEFORE graph capture/lookup, not just
    these operation checks. A positive decision is permission to try the
    prelaunch checks, never evidence that a kernel has already run.
    """
    device_type: str
    device_index: int | None
    capturing: bool
    replaying: bool
    compiling: bool
    grad_enabled: bool
    approximate_allowed: bool
    operands_supported: bool


def _execution_gate(state: Execution):
    request = _request.get()
    if request is None:
        return _deny("no_request")
    if not request.model.ltx:
        return _deny("model")
    if not request.device.sm70 or request.config is None:
        return _deny("device")
    if state.device_type != "cuda" or state.device_index != request.device.index:
        return _deny("operation_device")
    if _stage.get() not in STAGES:
        return _deny("outside_denoising")
    if state.capturing or state.replaying or state.compiling:
        return _deny("graph_or_compile")
    if state.grad_enabled:
        return _deny("autograd")
    if not state.approximate_allowed:
        return _deny("precision_policy")
    if not state.operands_supported:
        return _deny("operands")
    return _ALLOW


def _record(op, decision):
    request = _request.get()
    if request is not None and request.diagnostics is not None:
        request.diagnostics.record(op, decision)
    return decision


def _positive_dims(*dims):
    return all(type(x) is int and x > 0 for x in dims)


def candidate_e_decision(state: Execution, *, m: int, n: int, k: int,
                         native_available: bool | None = None) -> Decision:
    """Prelaunch route selection for original dense ConvRot operands.

    native_available=None is a pre-build eligibility query; check again with
    confirmed True/False before launch and require decision.ready. Only a confirmed prelaunch failure on a
    genuinely eligible explicitly requested fp32rot route is an error. Never
    catch launch errors and rerun a potentially partially written operation.
    """
    decision = _execution_gate(state)
    if not decision.eligible:
        return _record("candidate_e", decision)
    config = _request.get().config
    stage = _stage.get()
    if config.candidate_mode == "off":
        decision = _deny("disabled")
    elif not _positive_dims(m, n, k) or (n, k) not in CANDIDATE_SHAPES:
        decision = _deny("shape")
    elif not config.candidate_min_m <= m <= config.candidate_max_m:
        decision = _deny("rows")
    elif (n, k) == RISKY_SHAPE and (
            config.disable_risky_stage1 if stage == "stage1" else config.disable_risky_stage2):
        decision = _deny("risky_shape_opt_out")
    elif native_available is False:
        decision = _deny("native_unavailable")
        _record("candidate_e", decision)
        if config.candidate_explicit:
            raise RuntimeError("Explicit SM70 Candidate E fp32rot requested but native library unavailable")
        return decision
    elif native_available is None:
        decision = Decision(True, "preflight_only")
    return _record("candidate_e", decision)


def selective_fp16_decision(state: Execution, *, op: str, m: int, n: int, k: int) -> Decision:
    """Policy for original Quanto/dense BF16 GEMM operands; caller validates math."""
    decision = _execution_gate(state)
    if not decision.eligible:
        return _record("selective_fp16", decision)
    config = _request.get().config
    stage = _stage.get()
    if not config.fp16_enabled:
        decision = _deny("disabled")
    elif op not in config.fp16_ops:
        decision = _deny("operation")
    elif (not _positive_dims(m, n, k) or m < config.fp16_min_m
          or min(n, k) < config.fp16_min_dim):
        decision = _deny("shape")
    else:
        group = "wide" if n >= 2 * k else "tall" if k >= 2 * n else "balanced"
        if f"{stage}:{group}" not in config.fp16_groups:
            decision = _deny("stage_group")
        elif config.fp16_allow_shapes and (stage, m, n, k) not in config.fp16_allow_shapes:
            decision = _deny("shape_allowlist")
    return _record("selective_fp16", decision)


def requires_eager(*, approximate_allowed: bool, candidate=True, selective=True) -> bool:
    """Per-model graph policy predicate, checked before capture/lookup.

    Conservative for eligible LTX stages because shapes aren't known yet.
    Callers select only the implemented routes when registering an eager check.
    """
    request = _request.get()
    stage = _stage.get()
    if (not approximate_allowed or request is None or not request.model.ltx
            or not request.device.sm70 or request.config is None or stage not in STAGES):
        return False
    config = request.config
    selective_stage = (selective and config.fp16_enabled
                       and any(x.startswith(stage + ":") for x in config.fp16_groups)
                       and (not config.fp16_allow_shapes
                            or any(shape[0] == stage for shape in config.fp16_allow_shapes)))
    return (candidate and config.candidate_mode != "off") or selective_stage
