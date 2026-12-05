"""1024x1024x1024 FP32 GEMM workload (BM=256, BN=256, BK=128) for MXU format comparison."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import Arg, IN, KernelSpec, OUT

M, N, K = 1024, 1024, 1024
BM, BN, BK = 256, 256, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gemm_1024_fp32_kernel(
        a_ptr, b_ptr, c_ptr,
        M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
        offs_n = tl.program_id(1) * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            a = tl.load(a_ptr + offs_m[:, None] * K + (k + offs_k)[None, :])
            b = tl.load(b_ptr + (k + offs_k)[:, None] * N + offs_n[None, :])
            acc = tl.dot(a, b, acc=acc, input_precision="ieee")
        tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)

    return gemm_1024_fp32_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "a": torch.randn((M, K), generator=g, dtype=torch.float32),
        "b": torch.randn((K, N), generator=g, dtype=torch.float32),
    }


def reference(inputs):
    import torch
    return {"c": torch.matmul(inputs["a"], inputs["b"])}


SPEC = KernelSpec(
    name="gemm_1024_fp32_kernel",
    kernel=kernel,
    signature={
        "a_ptr": "*fp32", "b_ptr": "*fp32", "c_ptr": "*fp32",
        "M": "constexpr", "N": "constexpr", "K": "constexpr",
        "BM": "constexpr", "BN": "constexpr", "BK": "constexpr",
    },
    constexprs={"M": M, "N": N, "K": K, "BM": BM, "BN": BN, "BK": BK},
    args=[
        Arg("a", IN, "float32", (M, K)),
        Arg("b", IN, "float32", (K, N)),
        Arg("c", OUT, "float32", (M, N)),
    ],
    grid=(M // BM, N // BN),
    reference=reference,
    make_inputs=make_inputs,
    rtol=1e-3, atol=1e-3,
    expect="pass",
)
