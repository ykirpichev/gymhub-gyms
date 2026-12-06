import torch


def solve(A, x, v):
    A = torch.tensor(A, dtype=torch.float64)
    x = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    v = torch.tensor(v, dtype=torch.float64)
    f = torch.tanh(A @ x).sum()
    (g,) = torch.autograd.grad(f, x, create_graph=True)
    (hv,) = torch.autograd.grad((g * v).sum(), x)
    return (f.item(), g.detach().tolist(), hv.tolist())
