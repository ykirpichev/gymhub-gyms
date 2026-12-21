import torch
from torch.nn import functional as F


def solve(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    losses = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    return losses.mean().detach()
