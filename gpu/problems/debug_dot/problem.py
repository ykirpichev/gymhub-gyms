import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(A, B, out, N):
    out.copy_(torch.dot(A.double(), B.double()).float().reshape(1))


def baseline(A, B, out, N):
    """What the benchmark times a solution against: FP32, not the float64 reference."""
    out.copy_(torch.dot(A, B).reshape(1))


def _case(n, seed, name):
    return {
        "_name": name,
        "A": cuda_rand(n, seed=seed, low=0.0, high=1.0),
        "B": cuda_rand(n, seed=seed + 5, low=0.5, high=1.5),
        "out": cuda_empty(1),
        "N": n,
    }


def functional_cases():
    known = {
        "_name": "example",
        "A": cuda_tensor([1.0, 2.0, 3.0]),
        "B": cuda_tensor([4.0, 5.0, 6.0]),
        "out": cuda_empty(1),
        "N": 3,
    }
    sizes = [1, 33, 256, 1000, 20_000, 100_003, 1 << 22]
    return [known] + [_case(n, index + 1, f"n={n}") for index, n in enumerate(sizes)]


def performance_case(seed: int = 123):
    return _case(1 << 24, seed, "perf")


def traffic(case):
    return (2 * case["N"] + 1) * 4


def build() -> Problem:
    return Problem(
        slug="debug_dot",
        title="Find the bugs: dot product",
        difficulty="medium",
        summary="A dot product kernel with four bugs. Find them by reading, then prove each fix with a test.",
        atol=1e-3,
        rtol=1e-5,
        params=[
            Param("A", "tensor"),
            Param("B", "tensor"),
            Param("out", "tensor", output=True),
            Param("N", "int"),
        ],
        reference=reference,
        baseline=baseline,
        baseline_name="torch.dot",
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
    )
