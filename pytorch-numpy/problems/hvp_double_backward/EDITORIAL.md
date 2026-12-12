#### The idea
`torch.autograd.grad(f, x, create_graph=True)` returns $\nabla f$ as a tensor that is itself the output of a graph.
Then $g \cdot v$ is a scalar function of `x` (with `v` held constant), and its gradient is
$\nabla (g \cdot v) = H v$.

#### A solution
```python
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
```

#### Checking it
Here the Hessian has a closed form: with $u = Ax$ and $t = \tanh u$,
$\nabla f = A^\top (1 - t^2)$ and $H = A^\top \operatorname{diag}(-2t(1 - t^2)) A$. At `x = 0` every $t$ is 0,
so the Hessian is zero, as in the example.

#### Pitfalls
- Forgetting `create_graph=True`: the second call fails because `g` has no `grad_fn`.
- Calling `.backward()` instead of `torch.autograd.grad`: it accumulates into `x.grad`, mixing the gradient and
  the Hessian-vector product.
