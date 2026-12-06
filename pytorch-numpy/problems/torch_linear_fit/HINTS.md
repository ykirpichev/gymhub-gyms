## Hint 1

Make `w` and `b` float64 tensors with `requires_grad=True`, and build `torch.optim.SGD([w, b], lr=lr)`.

## Hint 2

Record `loss.item()` before calling `optimizer.step()`.
