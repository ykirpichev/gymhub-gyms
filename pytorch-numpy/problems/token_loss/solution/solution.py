import torch
from torch.nn import functional as F


def solve(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    total = F.cross_entropy(logits.transpose(1, 2), targets, reduction="sum", ignore_index=-100)
    return total / targets.ne(-100).sum().clamp_min(1)
