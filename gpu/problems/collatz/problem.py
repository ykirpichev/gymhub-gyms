import torch

from gpu_gym.inputs import cuda_empty, cuda_randint, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(A, S, N):
    """All values advance together; the ones that reached 1 are dropped every 16 steps."""
    n = A.long()
    where = torch.arange(N, device=A.device)
    steps = torch.zeros(N, dtype=torch.int32, device=A.device)
    while n.numel():
        for _ in range(16):
            going = n != 1
            steps.index_add_(0, where, going.int())
            n = torch.where(going, torch.where(n % 2 == 1, 3 * n + 1, n // 2), n)
        left = n != 1
        n, where = n[left], where[left]
    S.copy_(steps)


def _case(n, seed, name, high=1 << 20):
    return {
        "_name": name,
        "A": cuda_randint(n, seed=seed, low=1, high=high),
        "S": cuda_empty(n, dtype=torch.int32),
        "N": n,
    }


def _known(values, name):
    return {
        "_name": name,
        "A": cuda_tensor(values, dtype=torch.int32),
        "S": cuda_empty(len(values), dtype=torch.int32),
        "N": len(values),
    }


def functional_cases():
    return [
        _known([1, 2, 3, 6, 7, 27], "example"),
        # 113383 climbs past 2^31 and 159487 past 2^32: only 64-bit arithmetic survives.
        _known([113383, 159487, 837799], "values that climb past 32 bits"),
        _known([1] * 100, "100 ones"),
        *[_case(n, index + 1, f"n={n}") for index, n in enumerate([1, 31, 1000, 100_003])],
    ]


def performance_case(seed: int = 123):
    return _case(1 << 20, seed, "perf")


def traffic(case):
    return 2 * case["N"] * 4


def build() -> Problem:
    return Problem(
        slug="collatz",
        title="Collatz step counts",
        difficulty="medium",
        summary="Loops of different lengths in one warp: measure what divergence costs, then make the loops shorter.",
        atol=0,
        rtol=0,
        params=[
            Param("A", "tensor", dtype="int32"),
            Param("S", "tensor", dtype="int32", output=True),
            Param("N", "int"),
        ],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
    )
