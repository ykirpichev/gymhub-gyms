import json
from pathlib import Path

from gymkit.spec import Problem


def cases():
    return [
        {'_name': 'project run', 'seed': 7, 'lr': 0.1},
        {'_name': 'different order', 'seed': 21, 'lr': 0.2},
        {'_name': 'small step', 'seed': 101, 'lr': 0.01},
    ]


def trainer(seed, lr):
    import torch

    bias = torch.nn.Parameter(torch.tensor(0.8472978603872037, dtype=torch.double))
    optimizer = torch.optim.SGD([bias], lr=lr, momentum=0.9)
    return bias, optimizer, torch.Generator().manual_seed(seed)


def step(bias, optimizer, rng):
    import torch

    lengths, labels = [5, 2, 8, 3, 2], [0, 1, 1, 1, 1]
    ids = torch.randperm(5, generator=rng)[:2].tolist()
    y = bias.new_tensor([labels[i] for i in ids for _ in range(lengths[i])])
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(bias.expand_as(y), y)
    loss.backward()
    optimizer.step()
    return ids, loss.item(), bias.item()


def reference(seed, lr):
    run = trainer(seed, lr)
    step(*run)
    step(*run)
    return step(*run)


def call(module, args):
    run = trainer(*args)
    step(*run)
    step(*run)
    snapshot = module.solve(*run)
    assert isinstance(snapshot, dict), "Return a checkpoint dictionary."
    expected = step(*run)
    restarted = trainer(9999, 0.5)
    module.restore(snapshot, *restarted)
    got = step(*restarted)
    assert got[0] == expected[0], "The next examples differ. Restore the generator position."
    assert got[1] == expected[1], "The next loss differs. Check for a live reference to the bias."
    assert got[2] == expected[2], "The next bias differs. Restore optimizer settings and momentum."
    return got


def build():
    here = Path(__file__).parent
    meta = json.loads((here / "problem.json").read_text())
    return Problem(
        slug=here.name, title=meta["title"], difficulty=meta["difficulty"], summary=meta["summary"],
        params=["seed", "lr"], reference=reference, functional_cases=cases, call=call,
    )
