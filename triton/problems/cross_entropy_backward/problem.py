import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_randint, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(logits, targets, dlogits, rows, V):
    # The gradient of the mean cross-entropy over the rows, in float64.
    p = torch.softmax(logits.double(), dim=-1)
    p[torch.arange(rows, device=logits.device), targets.long()] -= 1.0
    dlogits.copy_((p / rows).float())


def _case(rows, V, seed, name, low=-4.0, high=4.0):
    return {
        "_name": name,
        "logits": cuda_rand(rows, V, seed=seed, low=low, high=high),
        "targets": cuda_randint(rows, seed=seed + 1, low=0, high=V),
        "dlogits": cuda_empty(rows, V),
        "rows": rows,
        "V": V,
    }


def functional_cases():
    known = {
        "_name": "example",
        "logits": cuda_tensor([0.0, 0.0, 0.0, 1.0, 2.0, 3.0], (2, 3)),
        "targets": cuda_tensor([1, 2], dtype=torch.int32),
        "dlogits": cuda_empty(2, 3),
        "rows": 2,
        "V": 3,
    }
    shapes = [(1, 1), (3, 10), (8, 1000), (17, 4099), (64, 32000)]
    cases = [known] + [_case(r, v, i + 1, f"{r}x{v}") for i, (r, v) in enumerate(shapes)]
    cases.append(_case(4, 5000, 50, "4x5000, logits near 1000", low=999.0, high=1001.0))
    return cases


def performance_case(seed: int = 123):
    return _case(4096, 50257, seed, "perf")


def traffic(case):
    rows, V = case["rows"], case["V"]
    return 2 * rows * V * 4 + rows * 4


_COMPILED = {}


def _eager(logits, targets):
    p = torch.softmax(logits, dim=-1)
    onehot = torch.nn.functional.one_hot(targets.long(), logits.shape[-1]).to(p.dtype)
    return (p - onehot) / logits.shape[0]


def baseline(logits, targets, dlogits, rows, V):
    """What this kernel is measured against: the same computation in PyTorch, compiled by torch.compile."""
    if "fn" not in _COMPILED:
        _COMPILED["fn"] = torch.compile(_eager)
    dlogits.copy_(_COMPILED["fn"](logits, targets))


def build() -> Problem:
    return Problem(
        slug="cross_entropy_backward",
        title="Cross-entropy backward",
        difficulty="medium",
        summary="The gradient of the mean loss with respect to the logits: softmax minus one-hot, over a large vocabulary.",
        atol=1e-7,
        rtol=1e-4,
        params=[
            Param("logits", "tensor"),
            Param("targets", "tensor", dtype="int32"),
            Param("dlogits", "tensor", output=True),
            Param("rows", "int"),
            Param("V", "int"),
        ],
        reference=reference,
        baseline=baseline,
        baseline_name="torch.compile",
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
    )
