"""MXFP4 (E2M1 + E8M0) scaled dot on the matrix unit: packed uint8 A/B and E8M0 block scales lowered
to vmatprep_mx / vmatpush_mx / vmatmul_mx and f32 vpop. Exercises N=256 upper-half prep/pop, M=256
weight reuse (latch=False), and K-loop accumulation."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import Arg, IN, KernelSpec, OUT

M, N, K = 256, 256, 128
BM, BN, BK = 256, 256, 64

E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_mxfp4_dot_kernel(
        a_ptr, a_scale_ptr, b_ptr, b_scale_ptr, c_ptr,
        M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
        offs_n = tl.program_id(1) * BN + tl.arange(0, BN)
        offs_kp = tl.arange(0, BK // 2)
        offs_ks = tl.arange(0, BK // 32)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            a = tl.load(a_ptr + offs_m[:, None] * (K // 2) + (k // 2 + offs_kp)[None, :])
            a_scale = tl.load(a_scale_ptr + offs_m[:, None] * (K // 32) + (k // 32 + offs_ks)[None, :])
            b = tl.load(b_ptr + (k // 2 + offs_kp)[:, None] * N + offs_n[None, :])
            b_scale = tl.load(b_scale_ptr + offs_n[:, None] * (K // 32) + (k // 32 + offs_ks)[None, :])
            acc = tl.dot_scaled(a, a_scale, "e2m1", b, b_scale, "e2m1", acc=acc)
        tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)

    return ops_mxfp4_dot_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "a": torch.randint(0, 256, (M, K // 2), generator=g, dtype=torch.uint8),
        "a_scale": torch.randint(125, 130, (M, K // 32), generator=g, dtype=torch.uint8),
        "b": torch.randint(0, 256, (K // 2, N), generator=g, dtype=torch.uint8),
        "b_scale": torch.randint(125, 130, (N, K // 32), generator=g, dtype=torch.uint8),
    }


def reference(inputs):
    import torch
    lut = torch.tensor(E2M1_LUT, dtype=torch.float32)
    a_u8 = inputs["a"].to(torch.int64)
    b_u8 = inputs["b"].to(torch.int64)
    a_f = torch.stack([lut[a_u8 & 0xF], lut[(a_u8 >> 4) & 0xF]], dim=-1).reshape(M, K)
    b_f = torch.stack([lut[b_u8 & 0xF], lut[(b_u8 >> 4) & 0xF]], dim=1).reshape(K, N)
    a_s = torch.pow(2.0, inputs["a_scale"].to(torch.float32) - 127.0)
    b_s = torch.pow(2.0, inputs["b_scale"].to(torch.float32) - 127.0)
    out = torch.zeros((M, N), dtype=torch.float32)
    for kb in range(K // 32):
        ak = a_f[:, kb * 32:(kb + 1) * 32]
        bk = b_f[kb * 32:(kb + 1) * 32, :]
        out = out + torch.matmul(ak, bk) * a_s[:, kb:kb + 1] * b_s[:, kb:kb + 1].T
    return {"c": out}


SPEC = KernelSpec(
    name="ops_mxfp4_dot_kernel",
    kernel=kernel,
    signature={
        "a_ptr": "*u8", "a_scale_ptr": "*u8",
        "b_ptr": "*u8", "b_scale_ptr": "*u8",
        "c_ptr": "*fp32",
        "M": "constexpr", "N": "constexpr", "K": "constexpr",
        "BM": "constexpr", "BN": "constexpr", "BK": "constexpr",
    },
    constexprs={"M": M, "N": N, "K": K, "BM": BM, "BN": BN, "BK": BK},
    args=[
        Arg("a", IN, "uint8", (M, K // 2)),
        Arg("a_scale", IN, "uint8", (M, K // 32)),
        Arg("b", IN, "uint8", (K // 2, N)),
        Arg("b_scale", IN, "uint8", (N, K // 32)),
        Arg("c", OUT, "float32", (M, N)),
    ],
    grid=(M // BM, N // BN),
    reference=reference,
    make_inputs=make_inputs,
    rtol=1e-4, atol=1e-4,
    expect="pass",
)
