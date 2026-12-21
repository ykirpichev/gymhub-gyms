import torch


def solve(ids: torch.Tensor, weights: torch.Tensor, k: int) -> torch.Tensor:
    result = weights.new_zeros((len(ids), k))
    return result.scatter_(1, ids, weights)
