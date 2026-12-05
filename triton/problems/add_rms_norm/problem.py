import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(X, R, weight, H, Y, rows, cols, eps):
    # float64 so the reference itself adds no rounding error.
    h = X.double() + R.double()
    H.copy_(h.float())
    Y.copy_((h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.double()).float())


def _case(rows, cols, seed, name, eps=1e-6):
    return {
        "_name": name,
        "X": cuda_rand(rows, cols, seed=seed, low=-2.0, high=2.0),
        "R": cuda_rand(rows, cols, seed=seed + 1, low=-2.0, high=2.0),
        "weight": cuda_rand(cols, seed=seed + 2, low=0.5, high=1.5),
        "H": cuda_empty(rows, cols),
        "Y": cuda_empty(rows, cols),
        "rows": rows,
        "cols": cols,
        "eps": eps,
    }


def functional_cases():
    known = {
        "_name": "example",
        "X": cuda_tensor([1.0, -2.0, 0.5, 3.0], (1, 4)),
        "R": cuda_tensor([1.0, 0.0, 1.5, -1.0], (1, 4)),
        "weight": cuda_tensor([1.0, 1.0, 0.5, 2.0]),
        "H": cuda_empty(1, 4),
        "Y": cuda_empty(1, 4),
        "rows": 1,
        "cols": 4,
        "eps": 1e-6,
    }
    shapes = [(1, 1), (3, 17), (5, 1000), (64, 1024), (7, 4099), (16, 8192)]
    return [known] + [_case(r, c, i + 1, f"{r}x{c}") for i, (r, c) in enumerate(shapes)]


def performance_case(seed: int = 123):
    return _case(8192, 4096, seed, "perf")


def traffic(case):
    rows, cols = case["rows"], case["cols"]
    return (4 * rows * cols + cols) * 4


_COMPILED = {}


def _eager(X, R, w, eps):
    h = X + R
    return h, h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * w


def baseline(X, R, weight, H, Y, rows, cols, eps):
    """What this kernel is measured against: the same computation in PyTorch, compiled by torch.compile."""
    if "fn" not in _COMPILED:
        _COMPILED["fn"] = torch.compile(_eager)
    h, y = _COMPILED["fn"](X, R, weight, eps)
    H.copy_(h)
    Y.copy_(y)


def build() -> Problem:
    return Problem(
        slug="add_rms_norm",
        title="Residual add + RMSNorm",
        difficulty="medium",
        summary="Add the residual and normalize in one pass, writing both the sum and the normalized rows.",
        atol=1e-4,
        rtol=1e-4,
        params=[
            Param("X", "tensor"),
            Param("R", "tensor"),
            Param("weight", "tensor"),
            Param("H", "tensor", output=True),
            Param("Y", "tensor", output=True),
            Param("rows", "int"),
            Param("cols", "int"),
            Param("eps", "float"),
        ],
        reference=reference,
        baseline=baseline,
        baseline_name="torch.compile",
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
    )
