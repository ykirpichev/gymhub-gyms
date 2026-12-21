import torch

def solve(values: list[int], lengths: list[int]) -> list[int]:
    x = torch.tensor(values, dtype=torch.long)
    n = torch.tensor(lengths, dtype=torch.long)
    pass
