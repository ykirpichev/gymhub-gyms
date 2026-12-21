import json
from pathlib import Path

from gymkit.spec import Problem


def cases():
    return [
        {'_name': 'collision', 'ids': [[2, 2, 0]], 'weights': [[1, 4, 3]], 'k': 4},
        {'_name': 'independent rows', 'ids': [[0, 1, 1], [0, 0, 1]], 'weights': [[2, -1, 4], [3, 5, 2]], 'k': 3},
        {'_name': 'no votes', 'ids': [[], []], 'weights': [[], []], 'k': 2},
    ]


def reference(ids, weights, k):
    import torch

    result = torch.zeros((len(ids), k), dtype=torch.double)
    for i, row in enumerate(ids):
        for j, label in enumerate(row):
            result[i, label] += weights[i][j]
    return result


def call(module, args):
    import torch

    ids = torch.tensor(args[0], dtype=torch.long)
    w = torch.tensor(args[1], dtype=torch.double, requires_grad=True)
    out = module.solve(ids, w, args[2])
    torch.testing.assert_close(out, reference(*args))
    if w.numel():
        upstream = torch.arange(1, out.numel() + 1, dtype=w.dtype).reshape_as(out)
        grad, = torch.autograd.grad(out, w, upstream)
        torch.testing.assert_close(grad, upstream.gather(1, ids))
    return out.detach()


def build():
    here = Path(__file__).parent
    meta = json.loads((here / "problem.json").read_text())
    return Problem(
        slug=here.name, title=meta["title"], difficulty=meta["difficulty"], summary=meta["summary"],
        params=["ids", "weights", "k"], reference=reference, functional_cases=cases, call=call,
    )
