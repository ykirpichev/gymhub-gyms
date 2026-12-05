import math

import torch

from gpu_gym.inputs import cuda_empty, cuda_rand
from gpu_gym.spec import Param, Problem


def reference(Q, K, V, O, G, T, d):
    # FP32 throughout, without TF32: far more exact than the FP16 output can show. This full-matrix FP32
    # computation is also what the benchmark times a solution against.
    saved = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        scores = torch.matmul(Q.float(), K.float().transpose(-1, -2)) * (1.0 / math.sqrt(d))
        mask = torch.ones(T, T, dtype=torch.bool, device=Q.device).triu(1)
        scores.masked_fill_(mask, float("-inf"))
        O.copy_(torch.matmul(torch.softmax(scores, dim=-1), V.float()).to(torch.float16))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved


def _case(g, t, d, seed, name):
    half = torch.float16
    return {
        "_name": name,
        "Q": cuda_rand(g, t, d, seed=seed, low=-2.0, high=2.0, dtype=half),
        "K": cuda_rand(g, t, d, seed=seed + 5, low=-2.0, high=2.0, dtype=half),
        "V": cuda_rand(g, t, d, seed=seed + 11, low=-1.0, high=1.0, dtype=half),
        "O": cuda_empty(g, t, d, dtype=half),
        "G": g,
        "T": t,
        "d": d,
    }


def functional_cases():
    # T and d are multiples of 16, the size of one WMMA tile. G = batch * heads.
    shapes = [(1, 16, 16), (2, 32, 16), (3, 48, 64), (4, 128, 32), (2, 304, 128), (12, 512, 64), (8, 1024, 64)]
    return [_case(g, t, d, index + 1, f"G={g},T={t},d={d}") for index, (g, t, d) in enumerate(shapes)]


def performance_case(seed: int = 123):
    return _case(16, 2048, 64, seed, "perf")


def traffic(case):
    return 4 * case["G"] * case["T"] * case["d"] * 2


def flops(case):
    # Q K^T and P V over the lower triangle only: 2 * (2 * T * T * d) / 2 per group.
    return 2 * case["G"] * case["T"] * case["T"] * case["d"]


_COMPILED = {}


def baseline(Q, K, V, O, G, T, d):
    """What this kernel is measured against: the same computation in PyTorch, compiled by torch.compile."""
    if "fn" not in _COMPILED:
        _COMPILED["fn"] = torch.compile(lambda Q, K, V: torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True))
    O.copy_(_COMPILED["fn"](Q, K, V))


def build() -> Problem:
    return Problem(
        slug="attention_fp16",
        title="FP16 causal attention on Tensor Cores",
        difficulty="hard",
        summary="Causal flash attention with FP16 inputs and output: both matmuls on Tensor Cores, the softmax state in FP32.",
        # One FP16 rounding of the output plus FP16 probabilities inside the kernel; rejects FP16 scores
        # or an FP16 running sum, which drift by percents over thousands of keys.
        atol=2e-3,
        rtol=2e-3,
        params=[
            Param("Q", "tensor", dtype="float16"),
            Param("K", "tensor", dtype="float16"),
            Param("V", "tensor", dtype="float16"),
            Param("O", "tensor", output=True, dtype="float16"),
            Param("G", "int"),
            Param("T", "int"),
            Param("d", "int"),
        ],
        reference=reference,
        baseline=baseline,
        baseline_name="torch.compile",
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
        flops=flops,
    )
