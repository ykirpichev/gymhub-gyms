## Hint 1

`x = torch.tensor(x, dtype=torch.float64, requires_grad=True)`, then `(g,) = torch.autograd.grad(f, x, create_graph=True)`.

## Hint 2

`(hv,) = torch.autograd.grad((g * v).sum(), x)` with `v` a float64 tensor.
