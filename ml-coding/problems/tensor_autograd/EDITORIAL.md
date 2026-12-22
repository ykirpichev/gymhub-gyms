#### Approach

Each operation creates a `Tensor` that remembers its parents and `pull`, a function from the output's gradient to the parents' gradients. All calculus is in the `pull` functions; `backward` only orders them.

A reverse topological order guarantees that a node's gradient is complete before it is pulled. Depth-first search gives that order: a node is appended after everything it depends on. With an explicit stack, a graph of 20,000 operations is no problem, while Python's recursion limit is 1,000.

`unbroadcast` covers every case of stretching, including a batch dimension that only one side of `@` has.

#### A solution

```python
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray


Floats = NDArray[np.float64]


def unbroadcast(grad: Floats, shape: tuple[int, ...]) -> Floats:
    grad = grad.sum(axis=tuple(range(grad.ndim - len(shape))))
    stretched = tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1)
    return grad.sum(axis=stretched, keepdims=True)


class Tensor:
    data: Floats
    grad: Floats

    def __init__(self, data: ArrayLike) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self.parents: tuple[Tensor, ...] = ()
        self.pull: Callable[[Floats], tuple[Floats, ...]] | None = None

    @staticmethod
    def record(data: Floats, parents: tuple[Tensor, ...], pull: Callable[[Floats], tuple[Floats, ...]]) -> Tensor:
        """Wrap a result. `pull` maps its gradient to one gradient per parent."""
        out = Tensor(data)
        out.parents, out.pull = parents, pull
        return out

    @staticmethod
    def wrap(value: Tensor | float) -> Tensor:
        return value if isinstance(value, Tensor) else Tensor(value)

    def __add__(self, other: Tensor | float) -> Tensor:
        a, b = self, Tensor.wrap(other)
        return Tensor.record(a.data + b.data, (a, b), lambda g: (unbroadcast(g, a.data.shape), unbroadcast(g, b.data.shape)))

    def __mul__(self, other: Tensor | float) -> Tensor:
        a, b = self, Tensor.wrap(other)
        return Tensor.record(
            a.data * b.data,
            (a, b),
            lambda g: (unbroadcast(g * b.data, a.data.shape), unbroadcast(g * a.data, b.data.shape)),
        )

    __radd__, __rmul__ = __add__, __mul__

    def __sub__(self, other: Tensor | float) -> Tensor:
        return self + Tensor.wrap(other) * -1.0

    def __rsub__(self, other: float) -> Tensor:
        return self * -1.0 + other

    def __matmul__(self, other: Tensor) -> Tensor:
        a, b = self, other
        return Tensor.record(
            a.data @ b.data,
            (a, b),
            lambda g: (
                unbroadcast(g @ b.data.swapaxes(-1, -2), a.data.shape),
                unbroadcast(a.data.swapaxes(-1, -2) @ g, b.data.shape),
            ),
        )

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        shape = self.data.shape

        def pull(g: Floats) -> tuple[Floats]:
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, shape),)

        return Tensor.record(self.data.sum(axis=axis, keepdims=keepdims), (self,), pull)

    def reshape(self, shape: tuple[int, ...]) -> Tensor:
        return Tensor.record(self.data.reshape(shape), (self,), lambda g: (g.reshape(self.data.shape),))

    def transpose(self, axes: tuple[int, ...]) -> Tensor:
        return Tensor.record(self.data.transpose(axes), (self,), lambda g: (g.transpose(np.argsort(axes)),))

    def exp(self) -> Tensor:
        value = np.exp(self.data)
        return Tensor.record(value, (self,), lambda g: (g * value,))

    def log(self) -> Tensor:
        return Tensor.record(np.log(self.data), (self,), lambda g: (g / self.data,))

    def tanh(self) -> Tensor:
        value = np.tanh(self.data)
        return Tensor.record(value, (self,), lambda g: (g * (1 - value**2),))

    def relu(self) -> Tensor:
        return Tensor.record(np.maximum(self.data, 0), (self,), lambda g: (g * (self.data > 0),))

    def backward(self) -> None:
        order: list[Tensor] = []
        seen: set[int] = set()
        stack = [(self, False)]
        while stack:
            node, children_done = stack.pop()
            if children_done:
                order.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                stack.append((node, True))
                stack.extend((parent, False) for parent in node.parents)

        self.grad = self.grad + np.ones_like(self.data)
        for node in reversed(order):
            if node.pull is not None:
                for parent, grad in zip(node.parents, node.pull(node.grad)):
                    parent.grad = parent.grad + grad
```

`parent.grad = parent.grad + grad` allocates a new array each time. An in-place `+=` is faster, but unsafe while `pull` may return the upstream array itself, as `+` does: two tensors would then share one gradient buffer.

#### Pitfalls

- Visiting nodes breadth-first from the output. A node reached by a short and a long path is pulled before the long path has contributed.
- Marking nodes as seen by value. Two tensors with equal data are different nodes, so use `id`.
- `g.T` in `matmul`. With batch dimensions it reverses all axes; swap only the last two.
- `np.argsort(axes)` forgotten in `transpose`. Applying `axes` again is correct only when the permutation is its own inverse, which hides the bug in 2-D.

#### Follow-up answers

- **Softmax cross-entropy.** As one operation. Built from `exp`, `sum` and `log` it overflows for large logits and saves four arrays. As a single node the forward pass can shift by the row maximum and the gradient is `(p - onehot) / N`.
- **Memory.** Whatever the `pull` closures capture: both factors of `*` and `@`, the outputs of `exp` and `tanh`, the input of `log`. `+`, `sum`, `reshape` and `transpose` need only shapes. PyTorch frees the captured arrays after `backward()` unless you ask it to keep the graph.
- **Checking.** Build random programs from these operations and compare every leaf gradient with central differences in float64. Include a shape of 1, a missing axis, a reused tensor and a 3-D transpose with a permutation that is not its own inverse.
