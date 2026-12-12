import torch
from torch.autograd.function import FunctionCtx


class LogSumExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        pass

    @staticmethod
    def backward(ctx: FunctionCtx, grad_y: torch.Tensor) -> torch.Tensor:
        pass


def solve(x: list[list[float]], grad_y: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (logsumexp over the last axis, gradient with respect to x)."""
    pass
