import torch

def solve(values: list[int], lengths: list[int]) -> list[int]:
    x = torch.tensor(values, dtype=torch.long)
    n = torch.tensor(lengths, dtype=torch.long)
    p = torch.cat([x.new_zeros(1), x.cumsum(0)])
    bounds = torch.cat([n.new_zeros(1), n.cumsum(0)])
    return p[bounds].diff().tolist()
