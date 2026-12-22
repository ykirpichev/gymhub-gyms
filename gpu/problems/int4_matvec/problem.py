import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_randint, cuda_tensor
from gpu_gym.spec import Param, Problem

GROUP = 32


def _unpack(W, scale, M, N):
    low, high = (W & 15).float() - 8.0, (W >> 4).float() - 8.0
    return torch.stack([low, high], dim=2).reshape(M, N // GROUP, GROUP) * scale.unsqueeze(2)


def reference(W, scale, x, y, M, N):
    y.copy_(torch.mv(_unpack(W, scale, M, N).reshape(M, N), x))


def _case(m, n, seed, name):
    return {
        "_name": name,
        "W": cuda_randint(m, n // 2, seed=seed, low=0, high=256, dtype=torch.uint8),
        "scale": cuda_rand(m, n // GROUP, seed=seed + 3, low=0.001, high=0.01),
        "x": cuda_rand(n, seed=seed + 5, low=-1.0, high=1.0),
        "y": cuda_empty(m),
        "M": m,
        "N": n,
    }


def functional_cases():
    packed = [0x9A] + [0x88] * 15 + [0x88] * 15 + [0xF0]
    known = {
        "_name": "example",
        "W": cuda_tensor(packed, (1, 32), dtype=torch.uint8),
        "scale": cuda_tensor([0.5, 0.1], (1, 2)),
        "x": torch.ones(64, device="cuda"),
        "y": cuda_empty(1),
        "M": 1,
        "N": 64,
    }
    shapes = [(1, 32), (3, 64), (17, 96), (100, 1024), (257, 4096), (1024, 2080)]
    return [known] + [_case(m, n, index + 1, f"M={m},N={n}") for index, (m, n) in enumerate(shapes)]


def performance_case(seed: int = 123):
    return _case(8192, 8192, seed, "perf")


def traffic(case):
    m, n = case["M"], case["N"]
    return m * n // 2 + m * (n // GROUP) * 4 + 4 * n + 4 * m


def build() -> Problem:
    return Problem(
        slug="int4_matvec", title="Int4 weights: matrix-vector product", difficulty="hard",
        summary="One token through a layer whose weights are packed two per byte, with a scale per group of 32.",
        atol=1e-3, rtol=1e-4,
        params=[Param("W", "tensor", dtype="uint8"), Param("scale", "tensor"), Param("x", "tensor"),
                Param("y", "tensor", output=True), Param("M", "int"), Param("N", "int")],
        reference=reference, functional_cases=functional_cases, performance_case=performance_case, traffic_bytes=traffic,
        baseline_name="PyTorch (unpack, then matvec)",
    )
