"""Opt-in-by-scope LTX-2.5 SM70 Candidate E native execution.

The original INT8 weight is unchanged. FP32 radix4 rotation, guarded FP16
activation/weight GEMM with FP32 accumulation, and GPU exceptional-row
correction preserve the historical Candidate E math, not exact upstream R0
math. No global dispatch hook, environment mutation, or import-time build.
A caller must supply the upstream precision and graph-replay facts.
"""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Lock

import torch

from shared.kernels import v100_runtime as runtime

_LOG = logging.getLogger(__name__)
_WEIGHT_CAP = 128 * (1 << 20)
_NATIVE_LOCK = Lock()
_NATIVE = {}
_PTR = ctypes.c_void_p
_INT = ctypes.c_int
_SIZE = ctypes.c_size_t

def _native_library(config):
    """Use an explicit built library, or build/cache the bundled SM70 source.

    No network, model download, checkpoint mutation or persistent weight set.
    Compiles once per source/CUDA version under a filesystem lock. Compilation
    happens before enqueuing any CUDA work for the first eligible linear.
    """
    if config.native_library:
        if not Path(config.native_library).is_file():
            raise FileNotFoundError(f"LTX25_CUBLAS_E_LIB does not exist: {config.native_library}")
        return str(Path(config.native_library).resolve())
    if not config.auto_build:
        raise RuntimeError("Automatic SM70 extension compilation disabled")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc not on PATH; install CUDA toolkit or set LTX25_CUBLAS_E_LIB")
    source = Path(__file__).resolve().parents[2] / "benchmarks" / "ltx25_convrot" / "ltx25_cublas_e.cu"
    if not source.is_file():
        raise FileNotFoundError(f"Bundled SM70 source missing: {source}")
    flags = ["-O3", "-std=c++17", "-arch=sm_70", "-shared", "-Xcompiler", "-fPIC"]
    version = subprocess.run([nvcc, "--version"], capture_output=True, check=True, timeout=15).stdout
    key = hashlib.sha256(
        source.read_bytes() + version + os.fsencode(str(Path(nvcc).resolve()))
        + str(torch.version.cuda).encode() + repr(flags).encode()
    ).hexdigest()[:24]
    # Linux-specific lock is imported lazily, so importing WanGP on Windows
    # never fails. Unsupported compilation hosts simply use the original R0.
    import fcntl
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "wan2gp" / "sm70-convrot"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"libltx25_sm70_{key}.so"
    lock_path = cache / f"libltx25_sm70_{key}.lock"
    if target.is_file() and target.stat().st_size > 0:
        return str(target)
    with lock_path.open("a+b") as lockfile:
        fcntl.flock(lockfile.fileno(), fcntl.LOCK_EX)
        try:
            if target.is_file() and target.stat().st_size > 0:
                return str(target)
            with tempfile.NamedTemporaryFile(prefix="ltx25-sm70-", suffix=".so",
                                             dir=cache, delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                cmd = [nvcc, *flags, str(source), "-lcublas", "-o", str(tmp_path)]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                                        check=False)
                if result.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                    raise RuntimeError("sm70 extension nvcc failed: " + result.stderr[-800:])
                os.replace(tmp_path, target)
            finally:
                tmp_path.unlink(missing_ok=True)
        finally:
            fcntl.flock(lockfile.fileno(), fcntl.LOCK_UN)
    return str(target)



class _Bindings:
    """Resolve every entry point before any operation, retaining the DLL."""
    def __init__(self, path):
        self.dll = ctypes.CDLL(path)
        signatures = {
            "gemm_f16_f32": [_PTR]*3 + [_INT]*3 + [_PTR],
            "gemm_f16_f32_algo2": [_PTR]*3 + [_INT]*3 + [_PTR],
            "prepare_f32_f16": [_PTR]*5 + [_INT]*2 + [_PTR],
            "epilogue_f32": [_PTR]*7 + [_INT]*3 + [_PTR],
            "epilogue_f32_to_bf16": [_PTR]*8 + [_INT]*3 + [_PTR],
            "epilogue_f32_to_f16": [_PTR]*8 + [_INT]*3 + [_PTR],
            "rot256_f32": [_PTR]*2 + [_SIZE, _PTR],
            "rot256_from_bf16_f32": [_PTR]*2 + [_SIZE, _PTR],
            "rot256_from_f16_f32": [_PTR]*2 + [_SIZE, _PTR],
            "cast_int8_to_f16_4": [_PTR]*2 + [_SIZE, _PTR],
            "cast_int8_to_f16_8": [_PTR]*2 + [_SIZE, _PTR],
        }
        for name, args in signatures.items():
            fn = getattr(self.dll, "ltx25_cublas_" + name)
            fn.argtypes, fn.restype = args, _INT
            setattr(self, name, fn)


def _resolve(config):
    key = (config.native_library, config.auto_build)
    with _NATIVE_LOCK:
        if key not in _NATIVE:
            try:
                _NATIVE[key] = (_Bindings(_native_library(config)), None)
            except (OSError, RuntimeError, AttributeError, ImportError,
                    subprocess.SubprocessError) as exc:
                _NATIVE[key] = (None, exc)
                _LOG.warning("SM70 Candidate E native library unavailable: %s", exc)
        return _NATIVE[key]


def native_failure_cached(config):
    """Read-only preflight state; never import a DLL/build at graph entry.

    The negative result is immutable until process restart. An explicit
    request must still reach its normal eligible-operation error.
    """
    key = (config.native_library, config.auto_build)
    with _NATIVE_LOCK:
        entry = _NATIVE.get(key)
        return entry is not None and entry[0] is None


def _plain(tensor):
    return type(tensor) is torch.Tensor and tensor.layout == torch.strided


def _operands(x, weight, bias, group, config):
    """Metadata-only validation, then call-site pointer alignment preflight."""
    q, scale = getattr(weight, "_data", None), getattr(weight, "_scale", None)
    if not all(_plain(t) for t in (x, q, scale)) or (bias is not None and not _plain(bias)):
        return None
    if (group != 256 or q.ndim != 2 or x.ndim < 1 or not x.is_cuda
            or x.device.index is None or x.dtype not in (torch.bfloat16, torch.float16)
            or q.dtype != torch.int8 or scale.dtype != torch.float32
            or not q.is_contiguous() or q.numel()*2 > _WEIGHT_CAP
            or getattr(weight, "requires_grad", False)
            or getattr(getattr(weight, "qtype", None), "name", None) != "qint8_convrot"
            or getattr(weight, "axis", None) != 0
            or getattr(weight, "activation_qtype", None) is not None):
        return None
    n, k = q.shape
    if k <= 0 or n <= 0 or x.shape[-1] != k or k % group:
        return None
    m = x.numel() // k
    if m <= 0 or tuple(scale.shape) not in ((n,), (n, 1)):
        return None
    if bias is not None and (tuple(bias.shape) != (n,)
            or bias.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        return None
    if any(t.device != x.device or t.requires_grad
           for t in (q, scale, x) + (() if bias is None else (bias,))):
        return None
    alignment = {"vector8": 8, "vector4": 4, "torch": 1}[config.cast]
    if q.data_ptr() % alignment:
        return None
    return q, scale, m, n, k


def maybe_linear(x, weight, bias, group, *, approximate_allowed, replaying):
    """Return a completed-result tensor or None (only before any native launch).

    Caller must establish producer-stream ordering, including MMGP prefetch;
    record_stream below protects storage lifetime, not producer dependencies.
    The calling pipeline must exclude graph replay before reaching this hook.
    """
    req = runtime.current_request()
    if (req is None or not req.model.ltx or not req.device.sm70 or req.config is None
            or runtime.current_stage() not in runtime.STAGES or not approximate_allowed
            or replaying or torch.compiler.is_compiling() or torch.is_grad_enabled()):
        return None
    config = req.config
    if config.candidate_mode == "off":
        return None
    operands = _operands(x, weight, bias, group, config)
    if operands is None or x.device.index != req.device.index:
        return None
    q, scale, m, n, k = operands
    # Re-check actual hardware; do not trust stale request metadata.
    if not runtime.inspect_device(x.device, torch_api=torch).sm70:
        return None
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device)
        state = runtime.Execution("cuda", x.device.index,
                                  torch.cuda.is_current_stream_capturing(), replaying,
                                  False, False, approximate_allowed, True)
        if not runtime.candidate_e_decision(state, m=m, n=n, k=k).eligible:
            return None
        # Upstream dense H256 cache has not been qualified on multiple streams.
        if (config.hadamard != "radix4"
                and stream.cuda_stream != torch.cuda.default_stream(x.device).cuda_stream):
            return None
        bindings, error = _resolve(config)
        try:
            decision = runtime.candidate_e_decision(state, m=m, n=n, k=k,
                                                   native_available=bindings is not None)
        except RuntimeError as exc:
            raise exc from error
        if not decision.ready:
            return None
        result = _execute(bindings, config, x, q, scale, bias, group, m, n, k, stream)
        if req.diagnostics is not None:
            req.diagnostics.record("candidate_e:" + runtime.current_stage(), runtime.Decision(True, "enqueued"))
        return result


def _check(status, operation, m, n, k):
    if status:
        raise RuntimeError(f"Candidate E {operation} failed: status={status}, M={m}, N={n}, K={k}")


def _execute(b, config, x, q, scale, bias, group, m, n, k, stream):
    from shared.kernels import ltx25_workspace_sm70

    # External allocations may originate on another stream; mark before raw
    # pointer use so even an exception after a partial launch is lifetime-safe.
    for tensor in (x, q, scale) + (() if bias is None else (bias,)):
        tensor.record_stream(stream)

    def ptr(tensor):
        return _PTR(0 if tensor is None else tensor.data_ptr())

    stream_ptr = _PTR(stream.cuda_stream)
    scale32 = scale.reshape(n).contiguous()
    bias32 = None if bias is None else bias.float().reshape(n).contiguous()
    lease = ltx25_workspace_sm70.try_acquire(m, n, k, x.device, stream, config=config)
    try:
        if lease is None:
            x16 = torch.empty((m, k), dtype=torch.float16, device=x.device)
            c32 = torch.empty((m, n), dtype=torch.float32, device=x.device)
            exponents = torch.empty((m,), dtype=torch.int32, device=x.device)
            slow_rows = torch.empty_like(exponents)
        else:
            x16, c32, exponents, slow_rows = lease.x16, lease.c32, lease.exponents, lease.slow_rows
        if config.hadamard == "radix4":
            x32 = torch.empty((m, k), dtype=torch.float32, device=x.device)
            if config.rotation_input == "direct":
                source = x.reshape(m, k).contiguous()
                rotate = b.rot256_from_bf16_f32 if x.dtype == torch.bfloat16 else b.rot256_from_f16_f32
            else:
                source = x.float().reshape(m, k).contiguous()
                rotate = b.rot256_f32
            _check(rotate(ptr(source), ptr(x32), source.numel(), stream_ptr), "rotation", m,n,k)
        elif config.hadamard == "flat_mm":
            from shared.qtypes.int8_convrot import _regular_hadamard
            h256 = _regular_hadamard(256, x.device, torch.float32)
            x32 = torch.mm(x.float().reshape(-1, 256), h256).reshape(m,k)
        else:
            from shared.qtypes.int8_convrot import _rotate_activation
            x32 = _rotate_activation(x.float(), group).reshape(m,k).contiguous()

        if config.cast == "torch":
            w16 = q.to(torch.float16)
        else:
            w16 = torch.empty(q.shape, dtype=torch.float16, device=q.device)
            cast = b.cast_int8_to_f16_8 if config.cast == "vector8" else b.cast_int8_to_f16_4
            _check(cast(ptr(q), ptr(w16), q.numel(), stream_ptr), "weight cast", m,n,k)

        # The optional native slow-row counter is null in production; the row
        # correction itself always executes. No .item(), host read or sync.
        _check(b.prepare_f32_f16(ptr(x32), ptr(x16), ptr(exponents), ptr(slow_rows),
                                _PTR(), m, k, stream_ptr), "row prepare", m,n,k)
        gemm = (b.gemm_f16_f32_algo2 if config.gemm_tune == "algo2_m64"
                and (n,k,m) == (16384,4096,64) else b.gemm_f16_f32)
        _check(gemm(ptr(w16), ptr(x16), ptr(c32), n,m,k,stream_ptr), "cuBLAS GEMM", m,n,k)
        args = (ptr(x32), ptr(q), ptr(scale32), ptr(bias32),
                ptr(exponents), ptr(slow_rows), m,n,k,stream_ptr)
        if config.output == "fused":
            out = torch.empty((*x.shape[:-1], n), dtype=x.dtype, device=x.device)
            finish = b.epilogue_f32_to_bf16 if x.dtype == torch.bfloat16 else b.epilogue_f32_to_f16
            _check(finish(ptr(c32), ptr(out), *args), "fused epilogue", m,n,k)
        else:
            _check(b.epilogue_f32(ptr(c32), *args), "epilogue", m,n,k)
            out = c32.to(x.dtype).reshape(*x.shape[:-1], n)
        return out
    finally:
        if lease is not None:
            lease.release()
