# Copyright (c) 2026. Experimental V100 BF16 GEMM mixed-precision selector.
"""Request-local LTX-2.5 temporary FP16 Tensor Core GEMMs.

Default direct mode modifies only the actual native Python Quanto call sites;
no torch.ops namespace mutation, global forward replacement or weight cache.
Explicit dispatch mode observes live native qbytes_mm and requested dense
aten.mm/addmm in the current transformer thread. A direct configuration with
explicit dense ops also uses the mode for those dense ops only. Upstream owns
rotation, reshaping, bias, LoRA, row offsets and the fallback operator.

BF16 dequantization precedes FP16 conversion. Arithmetic is approximate.
First-per-request/stage/op/shape finite checks do not detect later spikes or
FP16 underflow. Guard failures safely rerun the original *out-of-place*
operator; runtime exceptions propagate. Never conflate this with retrying an
in-place or partially failed CUDA launch.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
import math
from threading import get_ident

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from shared.kernels import v100_runtime as runtime


@dataclass(frozen=True)
class _Forward:
    request: runtime.Request
    stage: str
    thread: int
    dispatch_ops: frozenset[str]


_active: ContextVar[_Forward | None] = ContextVar("ltx25_fp16_forward", default=None)


def _record(forward, reason):
    diag = forward.request.diagnostics
    if diag is not None:
        diag.record("selective_fp16:" + forward.stage, runtime.Decision(reason == "enqueued", reason))


def _policy_allowed(config):
    from shared.kernels import int8_backend
    return int8_backend.v100_selective_allowed(config)


def _graph_recording():
    from mmgp import cuda_graphs
    return cuda_graphs.recording() or cuda_graphs.capturing()


def _forward():
    state = _active.get()
    if (state is None or state.thread != get_ident()
            or runtime.current_request() is not state.request
            or runtime.current_stage() != state.stage):
        return None
    return state


@contextmanager
def transformer_scope(owner):
    """Scope actual X0 velocity forward, including its MMGP block lookups.

    The stage eager predicate is registered at request entry (before graph
    lookup). Here reject compile, graph recording, autograd and autocast again.
    Nested unrelated scopes mask the outer state; finally always restores it.
    """
    request, stage = runtime.current_request(), runtime.current_stage()
    state = None
    mode = nullcontext()
    if (owner is not None and request is not None and request.owner is owner
            and request.model.ltx and request.device.sm70 and request.config is not None
            and stage in runtime.STAGES and _policy_allowed(request.config)
            and any(group.startswith(stage + ":") for group in request.config.fp16_groups)
            and not torch.compiler.is_compiling() and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda") and not _graph_recording()):
        config = request.config
        ops = config.fp16_ops if config.fp16_backend == "dispatch" else config.fp16_ops - {"qbytes_mm"}
        state = _Forward(request, stage, get_ident(), ops)
        if ops:
            mode = _SelectiveMode(state)
    if state is None and _active.get() is None:
        yield
        return
    token = _active.set(state)
    try:
        with mode:
            yield
    finally:
        _active.reset(token)


def _plain(t, dtype, ndim):
    return (type(t) is torch.Tensor and t.layout == torch.strided
            and t.ndim == ndim and t.dtype == dtype and t.device.type == "cuda"
            and not t.requires_grad)


def _finite_scalar(value):
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _operands(op, a, b, scale=None, bias=None, alpha=1, beta=1):
    """Plain BF16 CUDA activations and matching dense or INT8 matrix operands.

    The qbytes path preserves the actual scale dtype; FP32 scales and quantized
    activations remain native. Views/strides are supported by PyTorch (no raw
    pointers). Require a nonempty conventional output and same-device operands.
    """
    if not _plain(a, torch.bfloat16, 2):
        return None
    if op == "qbytes_mm":
        if not _plain(b, torch.int8, 2) or not _plain(scale, torch.bfloat16, 2):
            return None
        n, inner = b.shape
        if tuple(scale.shape) != (n, 1) or scale.device != a.device:
            return None
    else:
        if not _plain(b, torch.bfloat16, 2):
            return None
        inner, n = b.shape
    m, k = a.shape
    if k != inner or min(m, n, k) <= 0 or b.device != a.device:
        return None
    if op == "addmm":
        # Skip unsupported or unusual broadcasts and alpha=0 (which can
        # suppress NaNs in native addmm). No out=, in-place or autograd route.
        if (type(alpha) not in (int, float) or type(beta) not in (int, float)
                or not _finite_scalar(alpha) or not _finite_scalar(beta) or alpha == 0
                or type(bias) is not torch.Tensor or bias.ndim not in (1, 2)
                or not _plain(bias, torch.bfloat16, bias.ndim) or bias.device != a.device
                or tuple(bias.shape) not in ((n,), (1, n), (m, n))):
            return None
    return m, n, k


def _finite(t):
    return bool(torch.isfinite(t).all().item())


def _convert(op, a, b, scale, bias, alpha, beta, *, check):
    """Return output or a guard-failure reason; all intermediates are private."""
    a16 = a.to(dtype=torch.float16)
    # Preserve native BF16 dequantization before narrowing, not FP16 scale math.
    b16 = (scale * b).to(dtype=torch.float16) if op == "qbytes_mm" else b.to(dtype=torch.float16)
    if check and not (_finite(a16) and _finite(b16)):
        return None, "guard_input_reference"
    out16 = torch.ops.aten.mm.default(a16, b16.t() if op == "qbytes_mm" else b16)
    if check and not _finite(out16):
        return None, "guard_output_reference"
    if op == "addmm":
        out = out16.float()
        if alpha != 1:
            out = out * alpha
        if beta != 0:
            out = out + bias.float() * beta
        out = out.to(torch.bfloat16)
        if check and not _finite(out):
            return None, "guard_output_reference"
    else:
        out = out16.to(torch.bfloat16)
    return out, "enqueued"


def _maybe_convert(forward, op, a, b, scale=None, bias=None, alpha=1, beta=1):
    """Before calling native fallback, try a private approximate result."""
    if (_forward() is not forward or not _policy_allowed(forward.request.config)
            or torch.compiler.is_compiling() or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda") or _graph_recording()
            or op not in forward.request.config.fp16_ops):
        return None
    dims = _operands(op, a, b, scale, bias, alpha, beta)
    if dims is None:
        return None
    m, n, k = dims
    if a.device.index != forward.request.device.index or torch.cuda.current_device() != a.device.index:
        return None
    if not runtime.inspect_device(a.device, torch_api=torch).sm70:
        return None
    state = runtime.Execution("cuda", a.device.index, torch.cuda.is_current_stream_capturing(),
                              False, False, False, True, True)
    if not runtime.selective_fp16_decision(state, op=op, m=m, n=n, k=k).ready:
        return None
    config = forward.request.config
    guard = forward.request.selective_guard
    key = (forward.stage, op, m, n, k)
    # First-per-shape checking is serialized only within this request. An
    # unchecked shape is marked checked only after its output passes.
    with guard.lock:
        if key in guard.blocked:
            _record(forward, "blocked_reference")
            return None
        check = config.fp16_guard == "always" or (
            config.fp16_guard == "first" and key not in guard.checked)
        if check:
            _record(forward, "guard_check")
            result, reason = _convert(op, a, b, scale, bias, alpha, beta, check=True)
            if result is None:
                guard.blocked.add(key)
            else:
                guard.checked.add(key)
            _record(forward, reason)
            return result
    result, reason = _convert(op, a, b, scale, bias, alpha, beta, check=False)
    _record(forward, reason)
    return result


def qbytes_mm(a, b, scale):
    """Exact upstream call-site replacement; direct mode has no dispatch mode
    on the default path. If disabled, call the untouched original op packet.
    """
    forward = _forward()
    if forward is not None and forward.request.config.fp16_backend == "direct":
        result = _maybe_convert(forward, "qbytes_mm", a, b, scale=scale)
        if result is not None:
            return result
    return torch.ops.quanto.qbytes_mm(a, b, scale)


class _SelectiveMode(TorchDispatchMode):
    """Explicit research dispatch without mutating the Quanto operator.

    TorchDispatchMode is thread-local; PyTorch pops the mode during its handler
    so native fallback and private conversions do not recursively re-enter it.
    Only exact default overloads are intercepted. Alternate kwargs/out overloads
    are forwarded unchanged.
    """
    def __init__(self, forward):
        super().__init__()
        self.forward_state = forward

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        state = self.forward_state
        if _forward() is not state:
            return func(*args, **kwargs)
        if (str(func) == "quanto.qbytes_mm.default" and "qbytes_mm" in state.dispatch_ops
                and len(args) == 3 and not kwargs):
            result = _maybe_convert(state, "qbytes_mm", args[0], args[1], scale=args[2])
        elif (func is torch.ops.aten.mm.default and "mm" in state.dispatch_ops
              and len(args) == 2 and not kwargs):
            result = _maybe_convert(state, "mm", *args)
        elif (func is torch.ops.aten.addmm.default and "addmm" in state.dispatch_ops
              and len(args) == 3 and not (set(kwargs) - {"alpha", "beta"})):
            result = _maybe_convert(state, "addmm", args[1], args[2], bias=args[0],
                                    alpha=kwargs.get("alpha", 1), beta=kwargs.get("beta", 1))
        else:
            return func(*args, **kwargs)
        return func(*args, **kwargs) if result is None else result
