import torch


def solve(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    ignore = targets == -100
    safe = targets.masked_fill(ignore, 0)
    picked = logits.log_softmax(1).gather(1, safe[:, None]).squeeze(1)
    return picked.masked_fill(ignore, 0)
