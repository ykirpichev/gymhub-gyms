import torch


def solve(
    X: list[list[float]],
    y: list[float],
    w0: list[float],
    b0: float,
    lr: float,
    steps: int,
) -> tuple[torch.Tensor, float, list[float]]:
    features = torch.tensor(X, dtype=torch.float64)
    targets = torch.tensor(y, dtype=torch.float64)
    w = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(float(b0), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.SGD([w, b], lr=lr)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = ((features @ w + b - targets) ** 2).mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return (w.detach(), b.item(), losses)
