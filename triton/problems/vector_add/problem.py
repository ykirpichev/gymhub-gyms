import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(A, B, C, N):
    torch.add(A, B, out=C)


def _case(n, seed, name):
    return {
        "_name": name,
        "A": cuda_rand(n, seed=seed),
        "B": cuda_rand(n, seed=seed + 17),
        "C": cuda_empty(n),
        "N": n,
    }


def functional_cases():
    known = {
        "_name": "example",
        "A": cuda_tensor([1.0, 2.0, 3.0]),
        "B": cuda_tensor([4.0, 5.0, 6.0]),
        "C": cuda_empty(3),
        "N": 3,
    }
    sizes = [1, 17, 256, 257, 10_000]
    return [known] + [_case(n, index + 1, f"n={n}") for index, n in enumerate(sizes)]


def performance_case(seed: int = 123):
    n = 1 << 24
    return _case(n, seed, "perf")


def traffic(case):
    return 3 * case["N"] * 4


_COMPILED = {}


def baseline(A, B, C, N):
    """What this kernel is measured against: the same computation in PyTorch, compiled by torch.compile."""
    if "fn" not in _COMPILED:
        _COMPILED["fn"] = torch.compile(lambda A, B: A + B)
    C.copy_(_COMPILED["fn"](A, B))


def build() -> Problem:
    return Problem(
        slug="vector_add",
        title="Vector add",
        difficulty="easy",
        summary="C = A + B for two float32 vectors.",
        atol=1e-5,
        rtol=1e-5,
        params=[
            Param("A", "tensor"),
            Param("B", "tensor"),
            Param("C", "tensor", output=True),
            Param("N", "int"),
        ],
        reference=reference,
        baseline=baseline,
        baseline_name="torch.compile",
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
    )
