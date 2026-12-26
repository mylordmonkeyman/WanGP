"""Loader identity and MMGP graph safety for the stock LTX-2.5 pipelines.

No filename guesses, model downloads, global precision changes or monkeypatches.
Only already-loaded transformer modules receive owner tokens; all operation
checks remain in the native backend. No model/weight references in requests.
"""
from contextlib import contextmanager
import json
from dataclasses import dataclass

from shared.kernels import v100_runtime as runtime


@dataclass(frozen=True)
class Binding:
    model: runtime.Model
    owner: object
    layers: int


def bind_loaded_transformer(model_type, architecture, pipeline, transformer):
    """Identify actual loaded packed weights, after checkpoint load and before
    MMGP profiling. A mixed-precision checkpoint may have untagged linears;
    only recognized packed ConvRot modules get a token.
    """
    model = runtime.Model(model_type, architecture, pipeline, "int8_convrot")
    if not model.ltx:
        return None
    import torch
    from shared.qtypes.int8_convrot import QLinearInt8ConvRot, Int8ConvRotWeightTensor

    owner = object()
    layers = 0
    for module in transformer.modules():
        if not isinstance(module, QLinearInt8ConvRot):
            continue
        weight = module.weight  # never ask qweight to quantize a float weight
        if (not isinstance(weight, Int8ConvRotWeightTensor)
                or getattr(getattr(weight, "qtype", None), "name", None) != "qint8_convrot"
                or getattr(weight, "axis", None) != 0
                or getattr(weight, "activation_qtype", None) is not None
                or module._convrot_group_size != 256
                or (module.out_features, module.in_features) not in runtime.CANDIDATE_SHAPES
                or weight._data.dtype != torch.int8
                or tuple(weight._data.shape) != (module.out_features, module.in_features)
                or weight._scale.dtype != torch.float32
                or tuple(weight._scale.shape) not in ((module.out_features,), (module.out_features, 1))):
            continue
        module._wangp_v100_owner = owner
        layers += 1
    if not layers:
        return None
    # The X0 wrapper supplies this actual transformer owner to the FP16 scope.
    transformer._wangp_v100_transformer_owner = owner
    return Binding(model, owner, layers)


def _candidate_eager():
    """MMGP calls this before BOTH graph cache lookup and capture."""
    request = runtime.current_request()
    if (request is None or request.owner is None or not request.device.sm70
            or runtime.current_stage() not in runtime.STAGES):
        return False
    from shared.kernels import int8_backend
    candidate = int8_backend.v100_candidate_allowed(request.config)
    selective = int8_backend.v100_selective_allowed(request.config)
    # A confirmed implicit prelaunch failure is permanent for this process.
    # Never build/probe the library in a graph gate; keep unknown and explicit
    # requests eager. Selective remains an independent reason to be eager.
    if candidate and not request.config.candidate_explicit:
        from shared.kernels import ltx25_cublas_sm70
        candidate = not ltx25_cublas_sm70.native_failure_cached(request.config)
    return runtime.requires_eager(
        approximate_allowed=candidate or selective, candidate=candidate, selective=selective,
    )


def _candidate_graph_gate():
    """Scope-level gate before graph-pool preparation, free buffers and replay.

    The per-block eager check remains necessary for the actual operator policy.
    """
    return "V100 LTX-2.5 eager GEMM route" if _candidate_eager() else None


@contextmanager
def generation_scope(binding, device):
    """Scope normal model generation; a nested unrelated model masks the outer
    request. The denoising loop alone sets its stage, not encoder/decoder work.
    """
    model = binding.model if binding is not None else runtime.Model("", "")
    owner = binding.owner if binding is not None else None
    diagnostics = runtime.Diagnostics() if binding is not None else None
    with runtime.request_scope(model, device, owner=owner, diagnostics=diagnostics) as request:
        if request.device.sm70 and request.model.ltx:
            from mmgp import cuda_graphs
            # The scope gate also covers is_enabled/free_buffer/pooled, before
            # any graph scratch storage is resumed or borrowed. Per-block
            # eager protects cache lookup even when a gate was read earlier.
            cuda_graphs.register_gate(_candidate_graph_gate)
            cuda_graphs.register_eager(_candidate_eager)
        try:
            yield request
        finally:
            if request.device.sm70 and request.model.ltx:
                from shared.kernels import int8_backend
                if (int8_backend.v100_candidate_allowed(request.config)
                        or int8_backend.v100_selective_allowed(request.config)):
                    # These count successful enqueue paths, NOT synchronized
                    # GPU completion or quality. No device reads/sync.
                    print("[LTX25_SM70] " + json.dumps({
                        "tagged_layers": binding.layers,
                        "decisions": diagnostics.snapshot(),
                    }, sort_keys=True), flush=True)
