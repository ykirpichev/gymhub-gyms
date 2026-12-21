import torch
from torch.nn import functional as F


def solve(bias: torch.Tensor, batches: list[torch.Tensor], optimizer: torch.optim.Optimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    count = sum(int(y.ne(-100).sum()) for y in batches)
    if not count:
        return
    for y in batches:
        logits = torch.stack([bias.new_zeros(()), bias]).expand(*y.shape, 2)
        total = F.cross_entropy(logits.reshape(-1, 2), y.flatten(), reduction="sum")
        (total / count).backward()
    optimizer.step()
