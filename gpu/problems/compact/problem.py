import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(X, Y, count, N):
    kept = X[X > 0]
    Y.zero_()
    Y[: kept.numel()] = kept
    count[0] = kept.numel()


def _case(n, seed, name, low=-1.0, high=1.0):
    return {
        "_name": name,
        "X": cuda_rand(n, seed=seed, low=low, high=high),
        "Y": cuda_empty(n),
        "count": cuda_empty(1, dtype=torch.int32),
        "N": n,
    }


def functional_cases():
    known = {
        "_name": "example",
        "X": cuda_tensor([3.0, -1.0, 0.0, 2.5, -7.0, 4.0]),
        "Y": cuda_empty(6),
        "count": cuda_empty(1, dtype=torch.int32),
        "N": 6,
    }
    sizes = [1, 2, 31, 33, 1000, 4097, 100_003]
    random_cases = [_case(n, index + 1, f"n={n}") for index, n in enumerate(sizes)]
    none_kept = _case(5000, 11, "n=5000, nothing kept", low=-2.0, high=-1.0)
    all_kept = _case(5000, 12, "n=5000, everything kept", low=1.0, high=2.0)
    sparse = _case(1 << 20, 13, "n=1048576, about 1% kept", low=-99.0, high=1.0)
    dense = _case(1 << 20, 14, "n=1048576, about 99% kept", low=-1.0, high=99.0)
    large = _case((1 << 23) + 5, 99, "n=8388613")
    return [known] + random_cases + [none_kept, all_kept, sparse, dense, large]


def performance_case(seed: int = 123):
    return _case(1 << 25, seed, "perf")


def traffic(case):
    # Read everything once, write everything once (kept values, then zeros).
    return 2 * case["N"] * 4


def build() -> Problem:
    return Problem(
        slug="compact",
        title="Stream compaction",
        difficulty="hard",
        summary="Keep the positive elements of an array, in order, and report how many there are.",
        atol=0.0,
        rtol=0.0,
        params=[
            Param("X", "tensor"),
            Param("Y", "tensor", output=True),
            Param("count", "tensor", output=True, dtype="int32"),
            Param("N", "int"),
        ],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
    )
