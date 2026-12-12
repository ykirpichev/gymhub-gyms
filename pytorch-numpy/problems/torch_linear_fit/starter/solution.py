import torch


def solve(
    X: list[list[float]],
    y: list[float],
    w0: list[float],
    b0: float,
    lr: float,
    steps: int,
) -> tuple[torch.Tensor, float, list[float]]:
    """X (N, D), y (N,). Return weights (D,), scalar bias and one pre-update loss per step."""
    raise NotImplementedError
