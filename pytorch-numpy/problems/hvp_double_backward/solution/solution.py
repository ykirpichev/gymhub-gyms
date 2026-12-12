import torch


def solve(
    A: list[list[float]],
    x: list[float],
    v: list[float],
) -> tuple[float, list[float], list[float]]:
    matrix = torch.tensor(A, dtype=torch.float64)
    point = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    direction = torch.tensor(v, dtype=torch.float64)
    f = torch.tanh(matrix @ point).sum()
    (g,) = torch.autograd.grad(f, point, create_graph=True)
    (hv,) = torch.autograd.grad((g * direction).sum(), point)
    return (f.item(), g.detach().tolist(), hv.tolist())
