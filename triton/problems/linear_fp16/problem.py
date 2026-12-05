import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(X, W, b, Y, M, N, K):
    # FP32 sums without TF32: far more exact than the FP16 output can show. This is also the FP32 cuBLAS GEMM
    # that the benchmark times a solution against.
    saved = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        out = torch.addmm(b.float().unsqueeze(0).expand(M, N), X.float(), W.float().T)
        Y.copy_(torch.relu_(out).to(torch.float16))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved


def _case(m, n, k, seed, name):
    return {
        "_name": name,
        "X": cuda_rand(m, k, seed=seed, low=-1.0, high=1.0, dtype=torch.float16),
        "W": cuda_rand(n, k, seed=seed + 5, low=-1.0, high=1.0, dtype=torch.float16),
        "b": cuda_rand(n, seed=seed + 9, low=-2.0, high=2.0),
        "Y": cuda_empty(m, n, dtype=torch.float16),
        "M": m,
        "N": n,
        "K": k,
    }


def functional_cases():
    # Every dimension is a multiple of 16, the size of one WMMA tile.
    shapes = [(16, 16, 16), (32, 48, 64), (64, 128, 32), (48, 16, 1024), (256, 256, 256), (1024, 2048, 4096)]
    return [_case(m, n, k, index + 1, f"{m}x{k} -> {n}") for index, (m, n, k) in enumerate(shapes)]


def performance_case(seed: int = 123):
    return _case(4096, 4096, 4096, seed, "perf")


def traffic(case):
    m, n, k = case["M"], case["N"], case["K"]
    return (m * k + n * k + m * n) * 2 + n * 4


def flops(case):
    return 2 * case["M"] * case["N"] * case["K"]


_COMPILED = {}


def baseline(X, W, b, Y, M, N, K):
    """What this kernel is measured against: the same computation in PyTorch, compiled by torch.compile."""
    if "fn" not in _COMPILED:
        _COMPILED["fn"] = torch.compile(lambda X, W, b: torch.relu(X @ W.T + b.to(X.dtype)))
    Y.copy_(_COMPILED["fn"](X, W, b))


def build() -> Problem:
    return Problem(
        slug="linear_fp16",
        title="FP16 linear layer with a fused epilogue",
        difficulty="hard",
        summary="Y = relu(X W^T + b) on Tensor Cores, with the bias, activation and FP16 conversion fused into the GEMM.",
        # One FP16 rounding step of the output (up to 2^-10 relative) plus a different FP32 summation order;
        # rejects accumulating in FP16, which is off by percents at K = 4096.
        atol=2e-3,
        rtol=2e-3,
        params=[
            Param("X", "tensor", dtype="float16"),
            Param("W", "tensor", dtype="float16"),
            Param("b", "tensor"),
            Param("Y", "tensor", output=True, dtype="float16"),
            Param("M", "int"),
            Param("N", "int"),
            Param("K", "int"),
        ],
        reference=reference,
        baseline=baseline,
        baseline_name="torch.compile",
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
        flops=flops,
    )
