import json
from pathlib import Path

from gymkit.spec import Problem

spec = json.loads(Path(__file__).with_name("grader.json").read_text())


def cases():
    return [{"_name": c.get("name", f"case {i}"), **c["args"]} for i, c in enumerate(spec["cases"], 1)]


def reference(x, grad_y):
    import torch

    t = torch.tensor(x, dtype=torch.float64)
    g = torch.tensor(grad_y, dtype=t.dtype)
    return torch.logsumexp(t, 1), t.softmax(1) * g[:, None]


def call(module, args):
    import torch

    cls = getattr(module, "LogSumExp", None)
    assert isinstance(cls, type) and issubclass(cls, torch.autograd.Function), (
        "Define LogSumExp as a torch.autograd.Function and implement forward and backward."
    )
    x, grad_y = args
    t = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    y = cls.apply(t)
    dx, = torch.autograd.grad(y, t, torch.tensor(grad_y, dtype=t.dtype))
    for actual, expected in zip((y, dx), reference(x, grad_y), strict=True):
        torch.testing.assert_close(actual, expected)
    if len(x) > 1:
        torch.autograd.gradcheck(cls.apply, (t,))
    result = module.solve(x, grad_y)
    assert all(isinstance(a, torch.Tensor) and not a.requires_grad for a in result), (
        "Return detached tensors from solve."
    )
    return result


def build():
    return Problem(
        slug=spec["slug"], title=spec["title"], difficulty=spec["difficulty"], summary=spec["summary"],
        params=spec["params"], reference=reference, functional_cases=cases, call=call,
    )
