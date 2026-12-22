import json
from pathlib import Path

from gymkit.spec import Problem

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "grader.json").read_text())


def reference(X, y, w0, b0, lr, steps):
    import torch

    # Check the autograd implementation against the analytical MSE gradient.
    features = torch.tensor(X, dtype=torch.float64)
    targets = torch.tensor(y, dtype=torch.float64)
    weights = torch.tensor(w0, dtype=torch.float64)
    bias = float(b0)
    losses = []
    for _ in range(steps):
        residual = features @ weights + bias - targets
        losses.append(residual.square().mean().item())
        weights -= (2 * lr / len(y)) * (features.T @ residual)
        bias -= 2 * lr * residual.mean().item()
    return weights, bias, losses


def functional_cases():
    return [{"_name": case.get("name") or f"case {index + 1}", **case["args"]} for index, case in enumerate(SPEC["cases"])]


def build() -> Problem:
    return Problem(
        slug=SPEC["slug"], title=SPEC["title"], difficulty=SPEC["difficulty"], summary=SPEC.get("summary", ""),
        params=SPEC["params"], reference=reference, functional_cases=functional_cases,
    )
