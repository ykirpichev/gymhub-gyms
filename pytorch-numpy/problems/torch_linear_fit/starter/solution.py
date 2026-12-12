import torch


def solve(
    X: list[list[float]],
    y: list[float],
    w0: list[float],
    b0: float,
    lr: float,
    steps: int,
) -> tuple[torch.Tensor, float, list[float]]:
    """Return (w, b, losses) after `steps` steps of full-batch SGD on the MSE."""
    pass
