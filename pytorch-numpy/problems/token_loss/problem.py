import json
from pathlib import Path

from gymkit.spec import Problem


def cases():
    return [
        {'_name': 'singleton', 'logits': [[[1, 0]]], 'targets': [[0]]},
        {'_name': 'padding', 'logits': [[[0, 1], [4, 0], [5, 9]], [[0, 2], [0, 0], [12, -3]], [[3, 7], [1, 5], [2, 9]]], 'targets': [[1, 1, -100], [1, 1, -100], [1, 1, 1]]},
        {'_name': 'empty row', 'logits': [[[0, 1000, 2]], [[0, 2, 3]]], 'targets': [[0], [-100]]},
        {'_name': 'all padding', 'logits': [[[8, 2], [7, -5]]], 'targets': [[-100, -100]]},
    ]


def reference(logits, targets):
    import torch

    x = torch.tensor(logits, dtype=torch.double)
    y = torch.tensor(targets)
    keep = y != -100
    if not keep.any():
        return x.new_zeros(())
    return -x[keep].log_softmax(-1).gather(1, y[keep][:, None]).mean()


def call(module, args):
    import torch

    x = torch.tensor(args[0], dtype=torch.double)
    y = torch.tensor(args[1])
    keep = y.ne(-100)
    want = reference(*args)
    grad = torch.zeros_like(x)
    if keep.any():
        hot = torch.nn.functional.one_hot(y[keep], x.size(-1))
        grad[keep] = (x[keep].softmax(-1) - hot) / keep.sum()
    for data in (x, torch.where(keep[..., None], x, torch.arange(x.size(-1)) * 1e4)):
        t = data.clone().requires_grad_()
        loss = module.solve(t, y.clone())
        torch.testing.assert_close(loss, want)
        assert loss.requires_grad, "The scalar loss must still be connected to logits."
        dx, = torch.autograd.grad(loss, t)
        assert not dx[~keep].count_nonzero(), "Padded positions must have zero gradient."
        torch.testing.assert_close(dx, grad)
    return loss.detach()


def build():
    here = Path(__file__).parent
    meta = json.loads((here / "problem.json").read_text())
    return Problem(
        slug=here.name, title=meta["title"], difficulty=meta["difficulty"], summary=meta["summary"],
        params=["logits", "targets"], reference=reference, functional_cases=cases, call=call,
    )
