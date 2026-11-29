import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(A, B, C, NA, NB):
    torch.sort(torch.cat([A, B]), out=(C, torch.empty(NA + NB, dtype=torch.long, device=C.device)))


def _sorted(n, seed, low, high, rounded=False):
    values = cuda_rand(n, seed=seed, low=low, high=high)
    if rounded:
        values = values.round_()
    return torch.sort(values).values.contiguous()


def _case(na, nb, seed, name, a_range=(-1000.0, 1000.0), b_range=(-1000.0, 1000.0), rounded=False):
    return {
        "_name": name,
        "A": _sorted(na, seed, *a_range, rounded=rounded),
        "B": _sorted(nb, seed + 7, *b_range, rounded=rounded),
        "C": cuda_empty(na + nb),
        "NA": na,
        "NB": nb,
    }


def functional_cases():
    known = {
        "_name": "example",
        "A": cuda_tensor([1.0, 3.0, 5.0, 7.0]),
        "B": cuda_tensor([2.0, 2.5, 6.0]),
        "C": cuda_empty(7),
        "NA": 4,
        "NB": 3,
    }
    sizes = [(1, 1), (1, 9), (31, 33), (1000, 17), (4097, 5000), (100_003, 65_536)]
    random_cases = [_case(na, nb, index + 1, f"{na} + {nb}") for index, (na, nb) in enumerate(sizes)]
    ties = _case(50_000, 70_000, 21, "50000 + 70000, values -5..5", (-5.0, 5.0), (-5.0, 5.0), rounded=True)
    a_first = _case(30_000, 30_000, 23, "30000 + 30000, all of A below B", (-10.0, -1.0), (1.0, 10.0))
    b_first = _case(30_000, 30_000, 25, "30000 + 30000, all of B below A", (1.0, 10.0), (-10.0, -1.0))
    skewed = _case(1 << 21, 1000, 27, "2097152 + 1000")
    large = _case((1 << 22) + 3, (1 << 22) - 5, 99, "4194307 + 4194299")
    return [known] + random_cases + [ties, a_first, b_first, skewed, large]


def performance_case(seed: int = 123):
    return _case(1 << 24, 1 << 24, seed, "perf")


def traffic(case):
    # Read both inputs once, write the output once.
    return 2 * (case["NA"] + case["NB"]) * 4


def build() -> Problem:
    return Problem(
        slug="merge_sorted",
        title="Merge two sorted arrays",
        difficulty="hard",
        summary="Merge two sorted arrays into one with merge path, so that every thread gets an equal share.",
        atol=0.0,
        rtol=0.0,
        params=[
            Param("A", "tensor"),
            Param("B", "tensor"),
            Param("C", "tensor", output=True),
            Param("NA", "int"),
            Param("NB", "int"),
        ],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
    )
