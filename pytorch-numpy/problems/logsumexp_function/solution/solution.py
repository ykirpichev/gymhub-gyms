import torch
from torch.autograd.function import BackwardCFunction, FunctionCtx


class LogSumExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        m = x.max(dim=-1, keepdim=True).values
        y = (m + torch.log(torch.exp(x - m).sum(dim=-1, keepdim=True))).squeeze(-1)
        ctx.save_for_backward(x, y)
        return y

    @staticmethod
    def backward(ctx: BackwardCFunction, grad_y: torch.Tensor) -> torch.Tensor:
        saved: tuple[torch.Tensor, ...] = ctx.saved_tensors
        x, y = saved
        return grad_y.unsqueeze(-1) * torch.exp(x - y.unsqueeze(-1))


def solve(x: list[list[float]], grad_y: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    y = LogSumExp.apply(t)
    y.backward(torch.tensor(grad_y, dtype=torch.float64))
    assert t.grad is not None
    return (y.detach(), t.grad.detach())
