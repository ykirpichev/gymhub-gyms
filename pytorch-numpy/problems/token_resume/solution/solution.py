import copy
from typing import Any

import torch


def solve(bias: torch.Tensor, optimizer: torch.optim.Optimizer, rng: torch.Generator) -> dict[str, Any]:
    return {
        "bias": bias.detach().clone(),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "rng": rng.get_state().clone(),
    }


def restore(state: dict[str, Any], bias: torch.Tensor, optimizer: torch.optim.Optimizer, rng: torch.Generator) -> None:
    with torch.no_grad():
        bias.copy_(state["bias"])
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    rng.set_state(state["rng"])
