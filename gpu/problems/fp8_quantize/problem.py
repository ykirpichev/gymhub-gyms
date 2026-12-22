import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(X, scale, Y, N):
    clamped = (X * scale).clamp(-448.0, 448.0)
    Y.copy_(clamped.to(torch.float8_e4m3fn).view(torch.uint8))


def _case(n, seed, name, scale=1.0, low=-500.0, high=500.0):
    return {"_name": name, "X": cuda_rand(n, seed=seed, low=low, high=high), "scale": scale,
            "Y": cuda_empty(n, dtype=torch.uint8), "N": n}


def _every_value():
    """Every finite FP8 value, the point halfway to its neighbour, and both sides of that point."""
    codes = torch.arange(127, dtype=torch.uint8)
    values = codes.view(torch.float8_e4m3fn).float()
    middle = (values[:-1] + values[1:]) / 2
    points = torch.cat([values, middle, torch.nextafter(middle, torch.tensor(0.0)),
                        torch.nextafter(middle, torch.tensor(1e9)), torch.tensor([448.5, 464.0, 480.0, 1e30, 1e-30])])
    points = torch.cat([points, -points]).to("cuda").contiguous()
    return {"_name": "every FP8 value and halfway point", "X": points, "scale": 1.0,
            "Y": cuda_empty(points.numel(), dtype=torch.uint8), "N": points.numel()}


def functional_cases():
    known = {
        "_name": "example",
        "X": cuda_tensor([1.0, -1.5, 1.0625, 300.0, 1000.0, 0.005]),
        "scale": 1.0,
        "Y": cuda_empty(6, dtype=torch.uint8),
        "N": 6,
    }
    return [known, _case(1, 1, "n=1"), _case(1000, 2, "n=1000"), _case(1001, 3, "n=1001, scale=0.37", scale=0.37),
            _case(4096, 4, "n=4096, tiny values", low=-0.03, high=0.03), _every_value(),
            _case(100_003, 5, "n=100003, scale=300", scale=300.0, low=-2.0, high=2.0)]


def performance_case(seed: int = 123):
    return _case(1 << 25, seed, "perf", scale=112.0, low=-4.0, high=4.0)


def traffic(case):
    return case["N"] * 5


def build() -> Problem:
    return Problem(
        slug="fp8_quantize", title="Quantize to FP8", difficulty="medium",
        summary="Round scaled FP32 values to the nearest FP8 (E4M3) number and write its 8 bits.",
        atol=0.0, rtol=0.0,
        params=[Param("X", "tensor"), Param("scale", "float"), Param("Y", "tensor", output=True, dtype="uint8"), Param("N", "int")],
        reference=reference, functional_cases=functional_cases, performance_case=performance_case, traffic_bytes=traffic,
        baseline_name="PyTorch (scale, clamp, cast)",
    )
