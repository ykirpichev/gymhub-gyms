import torch


def solve(values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    prefix = torch.cat([values.new_zeros(1), values.cumsum(0)])
    bounds = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
    return prefix[bounds].diff()
