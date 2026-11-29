import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(X, Y, N, C, H, W):
    Y.copy_(X.reshape(N, C, H, W).permute(0, 2, 3, 1).reshape(-1))


def _case(n, c, h, w, seed, name):
    return {
        "_name": name,
        "X": cuda_rand(n * c * h * w, seed=seed, low=-1.0, high=1.0),
        "Y": cuda_empty(n * c * h * w),
        "N": n,
        "C": c,
        "H": h,
        "W": w,
    }


def functional_cases():
    known = {
        "_name": "example",
        "X": cuda_tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
        "Y": cuda_empty(12),
        "N": 1,
        "C": 3,
        "H": 2,
        "W": 2,
    }
    shapes = [(1, 1, 1, 1), (2, 1, 5, 7), (1, 4, 1, 1), (3, 3, 17, 31), (2, 5, 33, 1), (4, 64, 14, 14),
              (1, 1024, 7, 7), (8, 3, 224, 224), (2, 96, 57, 63)]
    random_cases = [
        _case(n, c, h, w, index + 1, f"{n}x{c}x{h}x{w}") for index, (n, c, h, w) in enumerate(shapes)
    ]
    return [known] + random_cases


def performance_case(seed: int = 123):
    return _case(32, 256, 56, 56, seed, "perf")


def traffic(case):
    # One read and one write of every element.
    return 2 * case["N"] * case["C"] * case["H"] * case["W"] * 4


def build() -> Problem:
    return Problem(
        slug="nchw_to_nhwc",
        title="Channels last",
        difficulty="medium",
        summary="Reorder an image batch from NCHW to NHWC at close to the speed of a copy.",
        atol=0.0,
        rtol=0.0,
        params=[
            Param("X", "tensor"),
            Param("Y", "tensor", output=True),
            Param("N", "int"),
            Param("C", "int"),
            Param("H", "int"),
            Param("W", "int"),
        ],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
    )
