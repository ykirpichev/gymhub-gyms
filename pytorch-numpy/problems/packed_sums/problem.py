import json
from pathlib import Path

from gymkit.spec import Problem

spec = json.loads(Path(__file__).with_name("grader.json").read_text())


def cases():
    return [{"_name": c.get("name", f"case {i}"), **c["args"]} for i, c in enumerate(spec["cases"], 1)]


def reference(values, lengths):
    import torch

    result = []
    start = 0
    for size in lengths:
        result.append(sum(values[start:start + size]))
        start += size
    return torch.tensor(result, dtype=torch.long)


def call(module, args):
    import torch

    values, lengths = (torch.tensor(a, dtype=torch.long) for a in args)
    result = module.solve(values, lengths)
    assert isinstance(result, torch.Tensor), "Return a tensor. Keep the sums on the input device."
    assert result.device == values.device, "Match the input device."
    assert result.dtype == values.dtype, "Keep signed 64-bit sums."
    assert result.shape == lengths.shape, "Return one sum per length, including empty sequences."
    return result


def build():
    return Problem(
        slug=spec["slug"], title=spec["title"], difficulty=spec["difficulty"], summary=spec["summary"],
        params=spec["params"], reference=reference, functional_cases=cases, call=call,
    )
