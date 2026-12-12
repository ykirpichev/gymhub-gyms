import torch
from torch.autograd.function import BackwardCFunction, FunctionCtx


class LogSumExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @staticmethod
    def backward(ctx: BackwardCFunction, grad_y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def solve(x: list[list[float]], grad_y: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    """x (N, C), grad_y (N,). Return detached float64 tensors y (N,) and dx (N, C)."""
    raise NotImplementedError
