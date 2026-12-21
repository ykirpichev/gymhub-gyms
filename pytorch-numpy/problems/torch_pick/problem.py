import json
from pathlib import Path

from gymkit.spec import Problem


def cases():
    return [
        {'_name': 'example', 'logits': [[2, 0], [0, 0]], 'targets': [0, -100]},
        {'_name': 'singleton', 'logits': [[0, 1, 2]], 'targets': [1]},
        {'_name': 'tails', 'logits': [[1000, 0], [-1000, 0]], 'targets': [1, 0]},
        {'_name': 'all ignored', 'logits': [[1], [2]], 'targets': [-100, -100]},
        {'_name': 'group of seven', 'logits': [[0, 0.84729786]] * 7, 'targets': [1] * 7},
    ]


def reference(logits, targets):
    import torch

    x = torch.tensor(logits, dtype=torch.double)
    return -torch.nn.functional.cross_entropy(x, torch.tensor(targets), reduction="none")


def call(module, args):
    import torch

    x = torch.tensor(args[0], dtype=torch.double)
    result = module.solve(x, torch.tensor(args[1]))
    torch.testing.assert_close(result, reference(*args))
    return result


def build():
    here = Path(__file__).parent
    meta = json.loads((here / "problem.json").read_text())
    return Problem(
        slug=here.name, title=meta["title"], difficulty=meta["difficulty"], summary=meta["summary"],
        params=["logits", "targets"], reference=reference, functional_cases=cases, call=call,
    )
