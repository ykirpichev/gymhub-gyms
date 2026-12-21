import json
from pathlib import Path

from gymkit.spec import Problem


def cases():
    return [
        {'_name': 'seven, five, eight', 'initial': 0.8472978603872037, 'batches': [[[1, 1, -100], [1, 1, -100], [1, 1, 1]], [[0, 0, 0, 0, 0]], [[1, 1, 1, 1, 1, 1, 1, 1]]], 'lr': 0.1},
        {'_name': 'same data, new boundaries', 'initial': 0.8472978603872037, 'batches': [[[0, 0, 0, 0, 0, 1, 1]], [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]], 'lr': 0.1},
        {'_name': 'ignore empty groups', 'initial': -1.5, 'batches': [[[-100]], [[0, 1, 0], [1, -100, -100]]], 'lr': 0.2},
        {'_name': 'single token', 'initial': 0.0, 'batches': [[[0]]], 'lr': 0.03},
        {'_name': 'all padding', 'initial': 1.0, 'batches': [[[-100, -100]]], 'lr': 0.3},
    ]


def reference(initial, batches, lr):
    import torch

    y = torch.tensor([v for batch in batches for row in batch for v in row if v != -100])
    bias = torch.tensor(initial, dtype=torch.double, requires_grad=True)
    if not y.numel():
        return bias.detach()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(bias.expand_as(y), y.double())
    grad, = torch.autograd.grad(loss, bias)
    return bias.detach() - lr * grad


def call(module, args):
    import torch

    initial, batches, lr = args
    bias = torch.nn.Parameter(torch.tensor(initial, dtype=torch.double))
    bias.grad = bias.new_tensor(17.)
    optimizer = torch.optim.SGD([bias], lr=lr)
    steps, gradients = [], []
    optimizer.register_step_post_hook(lambda *a: steps.append(1))
    bias.register_hook(lambda g: gradients.append(g.detach().clone()))
    ys = [torch.tensor(y) for y in batches]
    active = sum(bool(y.ne(-100).any()) for y in ys)
    result = module.solve(bias, ys, optimizer)
    assert result is None, "Update the supplied bias in place."
    assert len(steps) == int(active > 0), "Step once for a nonempty update and skip all-padding updates."
    assert len(gradients) >= active, "Backpropagate each contributing microbatch separately."
    expected = reference(*args)
    if active:
        torch.testing.assert_close(bias.grad, (initial - expected) / lr)
    else:
        assert bias.grad is None or bias.grad.item() == 0, "Clear stale gradients."
    torch.testing.assert_close(bias.detach(), expected)
    return bias.detach()


def build():
    here = Path(__file__).parent
    meta = json.loads((here / "problem.json").read_text())
    return Problem(
        slug=here.name, title=meta["title"], difficulty=meta["difficulty"], summary=meta["summary"],
        params=["initial", "batches", "lr"], reference=reference, functional_cases=cases, call=call,
    )
