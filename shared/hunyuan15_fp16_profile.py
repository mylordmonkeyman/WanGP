"""Selected native-FP16 Hunyuan 1.5 profile policy; no GPU/import side effects."""


def resolve_profile(override_profile, force_profile_no, output_type,
                    base_model_type, model_def, global_default):
    if override_profile != -1:
        return override_profile
    if (output_type == "video"
            and base_model_type in ("hunyuan_1_5_t2v", "hunyuan_1_5_i2v")
            and model_def.get("hunyuan15_native_fp16") is True
            and model_def.get("dtype") == "fp16"
            and model_def.get("auto_quantize") is False):
        if force_profile_no >= 0:
            return force_profile_no
        value = model_def.get("default_mmgp_profile")
        if value is not None:
            if type(value) is not int or value not in range(6):
                raise ValueError("Unsupported native Hunyuan 1.5 default MMGP profile")
            return value
    return global_default
