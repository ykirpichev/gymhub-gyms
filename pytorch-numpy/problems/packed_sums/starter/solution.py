import torch


def solve(values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Return one sum per sequence, including zeros for empty sequences."""
    raise NotImplementedError
