import copy
import torch


def save(bias: torch.Tensor, optimizer: torch.optim.Optimizer, rng: torch.Generator) -> dict:
    return {
        "bias": bias.detach().clone(),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "rng": rng.get_state().clone(),
    }


def restore(state: dict, bias: torch.Tensor, optimizer: torch.optim.Optimizer, rng: torch.Generator) -> None:
    with torch.no_grad():
        bias.copy_(state["bias"])
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    rng.set_state(state["rng"])
