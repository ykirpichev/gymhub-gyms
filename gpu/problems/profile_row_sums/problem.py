import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(X, out, rows, cols):
    torch.sum(X, dim=1, out=out)


def _case(rows, cols, seed, name):
    return {
        "_name": name,
        "X": cuda_rand(rows, cols, seed=seed, low=-1.0, high=1.0),
        "out": cuda_empty(rows),
        "rows": rows,
        "cols": cols,
    }


def functional_cases():
    known = {
        "_name": "example",
        "X": cuda_tensor([1.0, 2.0, 3.0, -1.0, 0.5, 4.0], (2, 3)),
        "out": cuda_empty(2),
        "rows": 2,
        "cols": 3,
    }
    shapes = [(1, 1), (1, 4097), (3, 1000), (64, 33), (257, 512), (5, 4096)]
    return [known] + [_case(r, c, index + 1, f"{r}x{c}") for index, (r, c) in enumerate(shapes)]


def performance_case(seed: int = 123):
    # Few, long rows: 1024 x 32768 floats (128 MiB). One thread per row is 32 warps for the whole GPU.
    return _case(1024, 32768, seed, "perf")


def traffic(case):
    return (case["rows"] * case["cols"] + case["rows"]) * 4


def build() -> Problem:
    return Problem(
        slug="profile_row_sums",
        title="Profile and fix: row sums",
        difficulty="medium",
        summary="A correct but slow row-sum kernel: profile it, read what Nsight Compute flags, and make it fast enough.",
        atol=1e-2,
        rtol=1e-4,
        params=[
            Param("X", "tensor"),
            Param("out", "tensor", output=True),
            Param("rows", "int"),
            Param("cols", "int"),
        ],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
        baseline_name="torch.sum",
        speed_gate=2.0,
    )
