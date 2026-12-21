import copy
from typing import Any

import torch


def solve(bias: torch.Tensor, optimizer: torch.optim.Optimizer, rng: torch.Generator) -> dict[str, Any]:
    return {"bias": bias}


def restore(state: dict[str, Any], bias: torch.Tensor, optimizer: torch.optim.Optimizer, rng: torch.Generator) -> None:
    with torch.no_grad():
        bias.copy_(state["bias"])
