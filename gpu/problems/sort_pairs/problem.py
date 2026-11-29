import torch

from gpu_gym.inputs import cuda_empty, cuda_randint, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(keys, values, keys_out, values_out, N):
    order = torch.sort(keys, stable=True).indices
    keys_out.copy_(keys[order])
    values_out.copy_(values[order])


def _case(n, seed, name, low=0, high=2**31 - 1):
    return {
        "_name": name,
        "keys": cuda_randint(n, seed=seed, low=low, high=high),
        "values": cuda_randint(n, seed=seed + 3, low=-(2**31), high=2**31 - 1),
        "keys_out": cuda_empty(n, dtype=torch.int32),
        "values_out": cuda_empty(n, dtype=torch.int32),
        "N": n,
    }


def functional_cases():
    known = {
        "_name": "example",
        "keys": cuda_tensor([5, 2, 7, 2, 0, 5], dtype=torch.int32),
        "values": cuda_tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32),
        "keys_out": cuda_empty(6, dtype=torch.int32),
        "values_out": cuda_empty(6, dtype=torch.int32),
        "N": 6,
    }
    sizes = [1, 2, 31, 257, 1000, 4097, 100_003]
    random_cases = [_case(n, index + 1, f"n={n}") for index, n in enumerate(sizes)]
    few_keys = _case(65_536, 21, "n=65536, keys 0..9", high=10)
    one_key = _case(10_000, 22, "n=10000, all keys equal", low=77, high=78)
    low_bits = _case(50_000, 23, "n=50000, keys below 256", high=256)
    high_bits = _case(50_000, 24, "n=50000, keys above 2^30", low=2**30)
    large = _case((1 << 22) + 1, 99, "n=4194305")
    return [known] + random_cases + [few_keys, one_key, low_bits, high_bits, large]


def performance_case(seed: int = 123):
    return _case(1 << 24, seed, "perf")


def traffic(case):
    # Two int32 per pair, read once and written once: the floor no sort can beat.
    return 2 * case["N"] * 8


def build() -> Problem:
    return Problem(
        slug="sort_pairs",
        title="Sort key-value pairs",
        difficulty="hard",
        summary="A stable radix sort of integer keys that carries a payload along.",
        atol=0.0,
        rtol=0.0,
        params=[
            Param("keys", "tensor", dtype="int32"),
            Param("values", "tensor", dtype="int32"),
            Param("keys_out", "tensor", output=True, dtype="int32"),
            Param("values_out", "tensor", output=True, dtype="int32"),
            Param("N", "int"),
        ],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
    )
