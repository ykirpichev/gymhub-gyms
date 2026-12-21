import torch


def solve(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    scores = logits.softmax(1).log()
    return scores.gather(1, targets[:, None]).squeeze()
