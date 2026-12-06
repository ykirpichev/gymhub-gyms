# Hessian-vector product

For a matrix `A` (`M × N`) and vectors `x` and `v` (length `N`), let

$$f(x) = \sum_i \tanh\big((A x)_i\big).$$

Write `solve(A, x, v)` with PyTorch autograd (in float64) that returns `(f, grad, hvp)`:

- `f`: the value, a float.
- `grad`: $\nabla f(x)$, a list of `N` floats.
- `hvp`: $H v$, where $H$ is the Hessian of `f` at `x`, a list of `N` floats.

Use `torch.autograd.grad` twice: once with `create_graph=True` to get a gradient you can differentiate, then once more on `grad · v`. Don't build `H`, and don't write the derivatives of `tanh` by hand.

```
solve([[1, 0], [0, 2]], [0, 0], [1, 1])  ->  (0.0, [1.0, 2.0], [0.0, 0.0])
```

#### What interviewers look for

- `create_graph=True` on the first call, and knowing why: without it the gradient is a constant with no history.
- The identity $\nabla(\nabla f \cdot v) = H v$ for a constant `v`.
- The cost: about two backward passes, against `N` of them for the full Hessian.

#### Follow-ups

- Where are Hessian-vector products used? (Newton-CG and other second-order methods, sharpness measures, influence functions.)
- How would `torch.func.jvp` over `torch.func.grad` compute the same thing with forward mode?
- What does `create_graph=True` cost in memory?
