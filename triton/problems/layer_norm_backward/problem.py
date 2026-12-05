import torch

from gpu_gym.inputs import cuda_empty, cuda_rand
from gpu_gym.spec import Param, Problem


def reference(X, dY, gamma, mean, rstd, dX, dgamma, dbeta, rows, cols):
    # float64 so the reference itself adds no rounding error.
    x, dy, g = X.double(), dY.double(), gamma.double()
    xhat = (x - mean.double()[:, None]) * rstd.double()[:, None]
    wdy = dy * g
    c1 = (xhat * wdy).mean(dim=1, keepdim=True)
    c2 = wdy.mean(dim=1, keepdim=True)
    dX.copy_(((wdy - xhat * c1 - c2) * rstd.double()[:, None]).float())
    dgamma.copy_((dy * xhat).sum(dim=0).float())
    dbeta.copy_(dy.sum(dim=0).float())


def _case(rows, cols, seed, name):
    X = cuda_rand(rows, cols, seed=seed, low=-2.0, high=2.0)
    x = X.double()
    mean = x.mean(dim=1)
    rstd = torch.rsqrt(x.var(dim=1, unbiased=False) + 1e-5)
    return {
        "_name": name,
        "X": X,
        "dY": cuda_rand(rows, cols, seed=seed + 1, low=-1.0, high=1.0),
        "gamma": cuda_rand(cols, seed=seed + 2, low=0.5, high=1.5),
        "mean": mean.float().contiguous(),
        "rstd": rstd.float().contiguous(),
        "dX": cuda_empty(rows, cols),
        "dgamma": cuda_empty(cols),
        "dbeta": cuda_empty(cols),
        "rows": rows,
        "cols": cols,
    }


def functional_cases():
    shapes = [(1, 4), (2, 1), (3, 17), (5, 1000), (64, 1024), (300, 129), (1000, 64)]
    return [_case(r, c, i + 1, f"{r}x{c}") for i, (r, c) in enumerate(shapes)]


def performance_case(seed: int = 123):
    return _case(8192, 4096, seed, "perf")


def traffic(case):
    rows, cols = case["rows"], case["cols"]
    return (3 * rows * cols + 2 * rows + 3 * cols) * 4


_COMPILED = {}


def _eager(X, dY, gamma, mean, rstd):
    xhat = (X - mean[:, None]) * rstd[:, None]
    wdy = dY * gamma
    c1 = (xhat * wdy).mean(dim=1, keepdim=True)
    c2 = wdy.mean(dim=1, keepdim=True)
    return (wdy - xhat * c1 - c2) * rstd[:, None], (dY * xhat).sum(dim=0), dY.sum(dim=0)


def baseline(X, dY, gamma, mean, rstd, dX, dgamma, dbeta, rows, cols):
    """What this kernel is measured against: the same computation in PyTorch, compiled by torch.compile."""
    if "fn" not in _COMPILED:
        _COMPILED["fn"] = torch.compile(_eager)
    dx, dg, db = _COMPILED["fn"](X, dY, gamma, mean, rstd)
    dX.copy_(dx)
    dgamma.copy_(dg)
    dbeta.copy_(db)


def build() -> Problem:
    return Problem(
        slug="layer_norm_backward",
        title="LayerNorm backward",
        difficulty="hard",
        summary="Gradients of layer norm: dX row by row, and dgamma, dbeta summed over every row.",
        atol=1e-3,
        rtol=1e-3,
        params=[
            Param("X", "tensor"),
            Param("dY", "tensor"),
            Param("gamma", "tensor"),
            Param("mean", "tensor"),
            Param("rstd", "tensor"),
            Param("dX", "tensor", output=True),
            Param("dgamma", "tensor", output=True),
            Param("dbeta", "tensor", output=True),
            Param("rows", "int"),
            Param("cols", "int"),
        ],
        reference=reference,
        baseline=baseline,
        baseline_name="torch.compile",
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
    )
