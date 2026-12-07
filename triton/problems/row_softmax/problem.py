import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(X, Y, rows, cols):
    torch.softmax(X, dim=-1, out=Y)


def _case(rows, cols, seed, name, low=-4.0, high=4.0):
    return {
        "_name": name,
        "X": cuda_rand(rows, cols, seed=seed, low=low, high=high),
        "Y": cuda_empty(rows, cols),
        "rows": rows,
        "cols": cols,
    }


def functional_cases():
    known = {
        "_name": "example",
        "X": cuda_tensor([1.0, 2.0, 3.0], (1, 3)),
        "Y": cuda_empty(1, 3),
        "rows": 1,
        "cols": 3,
    }
    shapes = [(1, 1), (1, 17), (4, 8), (8, 128)]
    random_cases = [
        _case(rows, cols, index + 1, f"{rows}x{cols}") for index, (rows, cols) in enumerate(shapes)
    ]
    # Rows that only a correct mask survives: every value negative and a width that is not a power of two
    # (a masked lane loaded as 0 would become the max), and values near +-1000 (exp overflows without the max).
    negative = _case(3, 1000, 11, "3x1000, all negative", low=-9.0, high=-1.0)
    huge = _case(2, 300, 12, "2x300, values near 1000", low=990.0, high=1010.0)
    tiny = _case(2, 300, 13, "2x300, values near -1000", low=-1010.0, high=-990.0)
    return [known] + random_cases + [negative, huge, tiny]


def performance_case(seed: int = 123):
    # 64 MiB in and out: large enough that the passes over memory, not kernel launches, set the time.
    return _case(4096, 4096, seed, "perf")


def traffic(case):
    return 2 * case["rows"] * case["cols"] * 4


_COMPILED = {}


def baseline(X, Y, rows, cols):
    """What this kernel is measured against: the same computation in PyTorch, compiled by torch.compile."""
    if "fn" not in _COMPILED:
        _COMPILED["fn"] = torch.compile(lambda X: torch.softmax(X, dim=-1))
    Y.copy_(_COMPILED["fn"](X))


def build() -> Problem:
    return Problem(
        slug="row_softmax",
        title="Row softmax",
        difficulty="medium",
        summary="A working three-kernel softmax, slower than torch.compile: climb the ladder until it is nearly 2x faster.",
        atol=1e-4,
        rtol=1e-4,
        params=[
            Param("X", "tensor"),
            Param("Y", "tensor", output=True),
            Param("rows", "int"),
            Param("cols", "int"),
        ],
        reference=reference,
        baseline=baseline,
        baseline_name="torch.compile",
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
        # The starter is a working three-kernel softmax, 1.25x torch.compile's time on a GB10 (the editorial's
        # one-pass kernel: 0.51x). "Solved" means the first rung of the ladder: torch.compile's time or better.
        speed_gate=1.0,
    )
