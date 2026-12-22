import math

import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_randint, cuda_tensor
from gpu_gym.spec import Param, Problem


def _mask(length, L):
    return torch.arange(L, device=length.device).unsqueeze(0) < length.unsqueeze(1)


def reference(q, K, V, length, O, B, L, d):
    scores = torch.einsum("bd,bld->bl", q.double(), K.double()) / math.sqrt(d)
    weights = torch.softmax(scores.masked_fill(~_mask(length, L), float("-inf")), dim=-1)
    O.copy_(torch.einsum("bl,bld->bd", weights, torch.nan_to_num(V).double()).float())


def baseline(q, K, V, length, O, B, L, d):
    """What the benchmark times a solution against: PyTorch's attention with a mask, in FP32."""
    mask = _mask(length, L).unsqueeze(1)
    O.copy_(torch.nn.functional.scaled_dot_product_attention(q.unsqueeze(1), K, V, attn_mask=mask).squeeze(1))


def _case(b, L, d, seed, name, shortest=1):
    length = cuda_randint(b, seed=seed + 17, low=min(shortest, L), high=L + 1)
    K = cuda_rand(b, L, d, seed=seed + 5, low=-2.0, high=2.0)
    # Slots past a sequence's length hold large leftovers from earlier requests: using one shows.
    K[~_mask(length, L)] = 50.0
    return {
        "_name": name,
        "q": cuda_rand(b, d, seed=seed, low=-2.0, high=2.0),
        "K": K,
        "V": cuda_rand(b, L, d, seed=seed + 11, low=-1.0, high=1.0),
        "length": length,
        "O": cuda_empty(b, d),
        "B": b,
        "L": L,
        "d": d,
    }


def functional_cases():
    known = {
        "_name": "example",
        "q": cuda_tensor([1.0, 0.0, 0.0, 2.0], (2, 2)),
        "K": cuda_tensor([1.0, 0.0, 0.0, 1.0, 9.0, 9.0, 1.0, 0.0, 9.0, 9.0, 9.0, 9.0], (2, 3, 2)),
        "V": cuda_tensor([1.0, 2.0, 3.0, 4.0, 7.0, 7.0, 5.0, 6.0, 7.0, 7.0, 7.0, 7.0], (2, 3, 2)),
        "length": cuda_tensor([2, 1], dtype=torch.int32),
        "O": cuda_empty(2, 2),
        "B": 2,
        "L": 3,
        "d": 2,
    }
    shapes = [(1, 1, 1), (3, 5, 4), (17, 33, 7), (8, 300, 64), (5, 1000, 128), (100, 77, 32)]
    return [known] + [_case(b, L, d, index + 1, f"B={b},L={L},d={d}") for index, (b, L, d) in enumerate(shapes)]


def performance_case(seed: int = 123):
    return _case(256, 2048, 64, seed, "perf", shortest=512)


def traffic(case):
    # The keys and values that are in use, about; the exact lengths are random.
    return (case["B"] * (case["L"] + 512) // 2 * 2 + 2 * case["B"]) * case["d"] * 4


def build() -> Problem:
    return Problem(
        slug="decode_attention", title="Attention with a KV cache", difficulty="hard",
        summary="One new token per sequence attends to that sequence's cached keys and values, each of its own length.",
        atol=1e-4, rtol=1e-4,
        params=[Param("q", "tensor"), Param("K", "tensor"), Param("V", "tensor"), Param("length", "tensor", dtype="int32"),
                Param("O", "tensor", output=True), Param("B", "int"), Param("L", "int"), Param("d", "int")],
        reference=reference, baseline=baseline, baseline_name="scaled_dot_product_attention with a mask",
        functional_cases=functional_cases, performance_case=performance_case, traffic_bytes=traffic,
    )
