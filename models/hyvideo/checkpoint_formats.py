"""Strict, opt-in Hunyuan 1.5 safetensors layout adapter (no Torch import)."""
import json
import math
import re
import struct
from pathlib import Path

WRAPPERS = ("model.diffusion_model.", "diffusion_model.", "transformer.")
FUSED_QKV = re.compile(r"^(double_blocks\.\d+\.(?:img|txt)_attn_)qkv\.(weight|bias)$")
TIME_R = {f"time_r_in.mlp.{n}.{kind}" for n in (0, 2) for kind in ("weight", "bias")}
MAX_HEADER_BYTES = 100 * 1024 * 1024


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate safetensors JSON key: {key}")
        result[key] = value
    return result


def read_header(path, *, native_fp16=False, return_metadata=False):
    """Read only metadata; native mode verifies dense FP16 storage and offsets."""
    path = Path(path)
    if path.suffix != ".safetensors" or "-of-" in path.name:
        raise ValueError("Hunyuan native FP16 requires a single unsharded safetensors file")
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("Missing safetensors length prefix")
        size = struct.unpack("<Q", prefix)[0]
        if not 2 <= size <= MAX_HEADER_BYTES:
            raise ValueError(f"Invalid safetensors header size: {size}")
        raw = handle.read(size)
        if len(raw) != size:
            raise ValueError("Truncated safetensors header")
        header = json.loads(raw, object_pairs_hook=_unique_pairs)
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict):
        raise ValueError("Invalid safetensors metadata")
    if native_fp16 and ({"quantization_map", "tied_weights_map"} & metadata.keys()
                        or path.with_name(path.stem + "_map.json").exists()):
        raise ValueError("Native FP16 does not accept quantized or tied-weight maps")
    ranges = []
    for key, entry in header.items():
        if not isinstance(entry, dict) or not {"dtype", "shape", "data_offsets"} <= entry.keys():
            raise ValueError(f"Malformed tensor metadata: {key}")
        shape, offsets = entry["shape"], entry["data_offsets"]
        if (not isinstance(shape, list) or any(type(n) is not int or n <= 0 for n in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int or n < 0 for n in offsets)
                or offsets[0] > offsets[1]):
            raise ValueError(f"Invalid tensor shape or offsets: {key}")
        if native_fp16 and (entry["dtype"] != "F16" or offsets[1] - offsets[0] != 2 * math.prod(shape)):
            raise ValueError(f"Expected dense FP16 storage: {key}")
        ranges.append(tuple(offsets))
    end = 0
    for start, stop in sorted(ranges):
        if start != end:
            raise ValueError("Noncontiguous or overlapping safetensors data")
        end = stop
    if not header or path.stat().st_size != 8 + size + end:
        raise ValueError("Empty or truncated/oversized safetensors payload")
    return (header, metadata) if return_metadata else header


def normalize(state):
    result = {}
    for key, value in state.items():
        name = next((key[len(p):] for p in WRAPPERS if key.startswith(p)), key)
        if name in result:
            raise ValueError(f"Duplicate Hunyuan key after prefix normalization: {name}")
        result[name] = value
    return result


def _split_names(key, shape):
    match = FUSED_QKV.fullmatch(key)
    if match is None:
        return None
    rank = 2 if match[2] == "weight" else 1
    if len(shape) != rank or shape[0] <= 0 or shape[0] % 3:
        raise ValueError(f"Invalid fused QKV shape: {key} {shape}")
    return [f"{match[1]}{part}.{match[2]}" for part in "qkv"]


def _expand(state, shape_of, split):
    state = normalize(state)
    result = {}
    for key, value in state.items():
        shape = tuple(shape_of(value))
        names = _split_names(key, shape)
        if names is None:
            result[key] = value
            continue
        if any(name in state or name in result for name in names):
            raise ValueError(f"Ambiguous fused/split QKV: {key}")
        parts = split(value, shape)
        expected = (shape[0] // 3, *shape[1:])
        if len(parts) != 3 or any(tuple(shape_of(part)) != expected for part in parts):
            raise ValueError(f"QKV split failed: {key}")
        result.update(zip(names, parts))
    return result


def expand_metadata(header):
    return _expand(header, lambda entry: entry["shape"],
                   lambda entry, shape: [dict(entry, shape=[shape[0] // 3, *shape[1:]]) for _ in range(3)])


def unfuse_hunyuan15_qkv(state_dict):
    """Split only double-block image/text Q/K/V along output dimension; views."""
    return _expand(state_dict, lambda tensor: tensor.shape,
                   lambda tensor, shape: tensor.chunk(3, dim=0))


def validate_layout(expanded, expected, shape_of):
    """Require full state match, except known unused MeanFlow timestep weights."""
    extras = set(expanded) - set(expected)
    if extras == TIME_R and all(
        expected.get(key.replace("time_r_in.", "time_in.")) == tuple(shape_of(expanded[key]))
        for key in extras
    ):
        # Native 1.5 T2V/I2V has use_meanflow=False. Never discard partial or
        # mismatched extra sets, and never discard keys expected by the model.
        extras = set()
    missing = set(expected) - set(expanded)
    wrong = [key for key in expected.keys() & expanded.keys()
             if tuple(shape_of(expanded[key])) != expected[key]]
    if extras or missing or wrong:
        raise ValueError(f"Hunyuan checkpoint layout mismatch: missing={sorted(missing)[:12]}, "
                         f"unexpected={sorted(extras)[:12]}, shape={sorted(wrong)[:12]}")
    return {key: expanded[key] for key in expanded if key in expected}


def transformer_preprocessor(model, header, fp16_dtype):
    """MMGP pre-load callback: check header against meta model, recheck live tensors."""
    expected = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    validate_layout(expand_metadata(header), expected, lambda entry: entry["shape"])

    def preprocess(state_dict, quantization_map, tied_weights_map):
        if quantization_map is not None or tied_weights_map is not None:
            raise ValueError("Native FP16 requires ordinary, untied checkpoint tensors")
        if any(tensor.dtype != fp16_dtype for tensor in state_dict.values()):
            raise ValueError("Native FP16 checkpoint tensor dtype changed before load")
        normalized = normalize(state_dict)
        raw_expected = {key: tuple(value["shape"]) for key, value in normalize(header).items()}
        if {key: tuple(tensor.shape) for key, tensor in normalized.items()} != raw_expected:
            raise ValueError("Checkpoint tensor set changed after header audit")
        return validate_layout(unfuse_hunyuan15_qkv(state_dict), expected, lambda tensor: tensor.shape)

    return preprocess


def native_fp16_header(model_filepath, model_type, base_model_type, model_def,
                       requested_dtype, quantize, save_quantized, device, *, torch_api):
    """Return verified header only for explicitly selected, exact SM70 native mode."""
    if not model_def.get("hunyuan15_native_fp16", False):
        return None
    from shared.kernels.v100_runtime import Model, inspect_device, native_hunyuan_eligible
    if (model_def.get("hunyuan15_native_fp16") is not True
            or model_def.get("dtype") != "fp16" or requested_dtype != torch_api.float16
            or model_def.get("auto_quantize") is not False or quantize or save_quantized
            or model_def.get("source") is not None
            or base_model_type not in ("hunyuan_1_5_t2v", "hunyuan_1_5_i2v")
            or not isinstance(model_filepath, (list, tuple)) or len(model_filepath) != 1):
        raise ValueError("Native Hunyuan FP16 requires explicit FP16 T2V/I2V and one unquantized checkpoint")
    actual_device = inspect_device(device, torch_api=torch_api)
    if not actual_device.sm70:
        raise ValueError("Native Hunyuan FP16 requires the selected CUDA device to be SM70")
    header = read_header(model_filepath[0], native_fp16=True)
    if not native_hunyuan_eligible(Model(model_type, base_model_type,
            checkpoint_format="fp16", native_hunyuan_fp16=True, transformer_dtype="fp16"), actual_device):
        raise ValueError("Native Hunyuan FP16 policy rejected the checkpoint")
    return header
