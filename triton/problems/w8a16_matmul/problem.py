import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_randint
from gpu_gym.spec import Param, Problem


def reference(X, Wq, scale, Y, M, N, K):
    # Dequantize exactly in float64, multiply, then round once to FP16.
    w = Wq.double() * scale.double()[:, None]
    Y.copy_((X.double() @ w.T).to(torch.float16))


def _case(m, n, k, seed, name):
    return {
        "_name": name,
        "X": cuda_rand(m, k, seed=seed, low=-1.0, high=1.0, dtype=torch.float16),
        "Wq": cuda_randint(n, k, seed=seed + 5, low=-127, high=128, dtype=torch.int8),
        "scale": cuda_rand(n, seed=seed + 9, low=0.5 / 127, high=2.0 / 127),
        "Y": cuda_empty(m, n, dtype=torch.float16),
        "M": m,
        "N": n,
        "K": k,
    }


def functional_cases():
    # Every dimension is a multiple of 16. M = 16 is a decoding step with a small batch.
    shapes = [(16, 16, 16), (16, 48, 64), (32, 128, 256), (64, 32, 1024), (256, 256, 512), (16, 4096, 4096)]
    return [_case(m, n, k, i + 1, f"{m}x{k} -> {n}") for i, (m, n, k) in enumerate(shapes)]


def performance_case(seed: int = 123):
    return _case(64, 11008, 4096, seed, "perf")


def traffic(case):
    m, n, k = case["M"], case["N"], case["K"]
    return n * k + 4 * n + 2 * m * k + 2 * m * n


def flops(case):
    return 2 * case["M"] * case["N"] * case["K"]


_COMPILED = {}


def _eager(X, Wq, scale):
    # The usual weight-only quantized linear layer: dequantize the weights, then a FP16 GEMM.
    return X @ (Wq.to(X.dtype) * scale.to(X.dtype)[:, None]).T


def baseline(X, Wq, scale, Y, M, N, K):
    """What this kernel is measured against: the same computation in PyTorch, compiled by torch.compile."""
    if "fn" not in _COMPILED:
        _COMPILED["fn"] = torch.compile(_eager)
    Y.copy_(_COMPILED["fn"](X, Wq, scale))


def build() -> Problem:
    return Problem(
        slug="w8a16_matmul",
        title="Int8-weight matmul (W8A16)",
        difficulty="hard",
        summary="A linear layer with int8 weights and per-channel scales, dequantized inside the matmul loop.",
        atol=1e-2,
        rtol=1e-2,
        params=[
            Param("X", "tensor", dtype="float16"),
            Param("Wq", "tensor", dtype="int8"),
            Param("scale", "tensor"),
            Param("Y", "tensor", dtype="float16", output=True),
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
