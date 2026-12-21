import copy
import torch


def save(bias: torch.Tensor, optimizer: torch.optim.Optimizer, rng: torch.Generator) -> dict:
    return {"bias": bias}


def restore(state: dict, bias: torch.Tensor, optimizer: torch.optim.Optimizer, rng: torch.Generator) -> None:
    with torch.no_grad():
        bias.copy_(state["bias"])
