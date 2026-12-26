"""Manual, synthetic SM70 smoke test; no models/downloads, not a quality gate.

Run on an idle V100 from repository root:
    python -m benchmarks.v100_runtime.smoke_native --device cuda:0
"""
import argparse
from dataclasses import replace
from types import SimpleNamespace

import torch

from shared.kernels import ltx25_cublas_sm70 as native, v100_runtime as rt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="Explicit logical CUDA device, e.g. cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.index is None or not rt.inspect_device(device).sm70:
        parser.error("select an explicit CUDA SM70 logical device")
    model = rt.Model("ltx2_25_22B_distilled", rt.LTX_ARCH, "distilled", "int8_convrot")
    config = replace(rt.RuntimeConfig.from_env(), candidate_mode="fp32rot",
                     candidate_explicit=True, candidate_min_m=64, candidate_max_m=8192,
                     hadamard="radix4", rotation_input="direct", cast="vector8",
                     output="fused", gemm_tune="off", workspace=True)
    with torch.cuda.device(device), torch.inference_mode():
        torch.manual_seed(42)
        # Check zero, ordinary, too-large, too-wide and nonfinite rotated rows.
        x32 = torch.zeros((5,256), dtype=torch.float32, device=device)
        x32[1] = 0.25
        x32[2,0] = 1e5
        x32[3,0], x32[3,1] = 1.0, 2.0**-40
        x32[4,0] = float("nan")
        # The wide row must span more than the supported exponent range.
        x32[3,0] = 1e4
        x16 = torch.empty_like(x32, dtype=torch.float16)
        exps = torch.empty((5,),dtype=torch.int32,device=device)
        slow = torch.empty_like(exps)
        count = torch.zeros((1,),dtype=torch.int32,device=device)
        b, error = native._resolve(config)
        if b is None:
            raise RuntimeError("Cannot load SM70 native library") from error
        ptr = native._PTR
        stream = ptr(torch.cuda.current_stream(device).cuda_stream)
        rc = b.prepare_f32_f16(*(ptr(t.data_ptr()) for t in (x32,x16,exps,slow,count)),5,256,stream)
        if rc:
            raise RuntimeError(f"row prepare failed: {rc}")
        assert slow.tolist() == [0,0,1,1,1]
        assert count.item() == 3

        # Run the complete path with the source H4 Kronecker reference.
        q = torch.randint(-127,128,(2048,2048),dtype=torch.int8,device=device)
        scale = torch.full((2048,1),0.00001,dtype=torch.float32,device=device)
        weight = SimpleNamespace(_data=q,_scale=scale,axis=0,activation_qtype=None,
                                 qtype=SimpleNamespace(name="qint8_convrot"),requires_grad=False)
        h4 = torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],
                          dtype=torch.float32,device=device)
        h = h4
        for _ in range(3):
            h = torch.kron(h,h4)
        h = h/16
        for dtype in (torch.float16,torch.bfloat16):
            x = torch.randn((64,2048),device=device,dtype=torch.float32).to(dtype)
            # Whole high-magnitude rotated row exercises the slow epilogue.
            x[0] = 30000
            bias = torch.randn((2048,),device=device,dtype=torch.float32) * 0.001
            reference = ((x.float().reshape(-1,256) @ h).reshape(64,2048)
                         @ q.float().T * scale.reshape(2048) + bias).to(dtype)
            with rt.request_scope(model, device, config=config), rt.denoising_stage("stage2"):
                out = native.maybe_linear(x,weight,bias,256,approximate_allowed=True,replaying=False)
                assert out is not None and out.shape == reference.shape and out.dtype == dtype
                assert torch.isfinite(out).all() and torch.isfinite(reference).all()
                slow_error = (out[0].float()-reference[0].float()).norm()/reference[0].float().norm()
                assert slow_error.item() < 0.01, (dtype,slow_error.item())
                # Normal rows are finite; approximate threshold is a synthetic
                # smoke criterion, not the historical checkpoint audit.
                expected = reference[1:].float()
                error = (out[1:].float()-expected).norm()/expected.norm()
                assert error.item() < 0.01, (dtype,error.item())
                # Repeat after leasing the same scratch, then verify old output
                # is still independently owned.
                saved = out.clone()
                again = native.maybe_linear(x,weight,bias,256,approximate_allowed=True,replaying=False)
                assert torch.equal(out,saved)
                assert torch.equal(out,again)
                print(f"{dtype}: normal-row relative L2={error.item():.6g}")
        torch.cuda.synchronize(device)
    print("Synthetic SM70 smoke passed; checkpoint/video/performance tests remain pending.")


if __name__ == "__main__":
    main()
