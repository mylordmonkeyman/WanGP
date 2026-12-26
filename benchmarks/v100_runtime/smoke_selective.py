"""Manual synthetic SM70 test; no weight/model downloads.

Run from a staging checkout on an idle V100:
    python -m benchmarks.v100_runtime.smoke_selective --device cuda:0
This exercises native Quanto, direct and dispatch FP16, and finite fallback.
It is not the real checkpoint/video numerical or performance gate.
"""
import argparse
from dataclasses import replace

import torch

from shared.kernels import int8_backend, kernel_policy, ltx25_selective_fp16_gemm as fp16
from shared.kernels import v100_runtime as rt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",required=True)
    options = parser.parse_args()
    device = torch.device(options.device)
    if device.index is None or not rt.inspect_device(device).sm70:
        parser.error("select an explicit logical CUDA SM70 device")
    model = rt.Model("ltx2_25_22B_distilled",rt.LTX_ARCH,"distilled","int8_convrot")
    # Standalone process: select normal native fallback without probing other
    # optional CUDA kernel families or changing any saved application settings.
    kernel_policy.configure("fast")
    int8_backend.configure("auto",resolved=("pytorch",None))
    owner = object()
    config = rt.RuntimeConfig(candidate_mode="off",fp16_guard="first")
    with torch.cuda.device(device),torch.inference_mode():
        torch.manual_seed(42)
        a = torch.randn((64,2048),device=device,dtype=torch.float32).to(torch.bfloat16)
        b = torch.randint(-127,128,(4096,2048),device=device,dtype=torch.int8)
        scale = torch.full((4096,1),0.001,device=device,dtype=torch.bfloat16)
        native = torch.ops.quanto.qbytes_mm
        reference = native(a,b,scale)
        for backend in ("direct","dispatch"):
            diagnostics = rt.Diagnostics()
            chosen = replace(config,fp16_backend=backend)
            with rt.request_scope(model,device,config=chosen,owner=owner,diagnostics=diagnostics):
                with rt.denoising_stage("stage1"),fp16.transformer_scope(owner):
                    assert torch.equal(fp16.qbytes_mm(a,b,scale),reference)
                with rt.denoising_stage("stage2"),fp16.transformer_scope(owner):
                    out = fp16.qbytes_mm(a,b,scale)
                    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
                    expected = reference.float()
                    relative = (out.float()-expected).norm()/expected.norm()
                    assert relative.item() < 0.01, (backend,relative.item())
                    # New row shape; input FP16 overflow forces a native result.
                    bad = torch.full((65,2048),1e5,device=device,dtype=torch.bfloat16)
                    fallback = fp16.qbytes_mm(bad,b,scale)
                    again = fp16.qbytes_mm(bad,b,scale)
                expected_bad = native(bad,b,scale)
                assert torch.equal(fallback,expected_bad) and torch.equal(again,expected_bad)
            counts = diagnostics.snapshot()
            assert counts.get("selective_fp16:stage2:enqueued",0) == 1, counts
            assert counts.get("selective_fp16:stage2:guard_input_reference",0) == 1, counts
            assert counts.get("selective_fp16:stage2:blocked_reference",0) == 1, counts
            assert torch.ops.quanto.qbytes_mm is native
            print(f"{backend}: relative L2={relative.item():.6g}, {counts}")
        torch.cuda.synchronize(device)
    print("Synthetic selective SM70 smoke passed; actual checkpoint/video tests remain pending.")


if __name__=="__main__":
    main()
