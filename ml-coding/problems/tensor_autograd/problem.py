"""Grader for tensor_autograd. Private: learners see PROBLEM.md, HINTS.md and the starter only.

`program` names an expression below. Expected gradients come from a separate tape engine.
"""

import numpy as np

from gymkit.runner import default_compare
from gymkit.spec import Problem


class _T:
    """Reference: every operation appends its backward closure to one global tape."""

    tape = []

    def __init__(self, data):
        self.data = np.array(data, float)
        self.grad = np.zeros(self.data.shape)

    def _give(self, g):
        while g.ndim > self.data.ndim:
            g = g.sum(0)
        for i, n in enumerate(self.data.shape):
            if n == 1:
                g = g.sum(i, keepdims=True)
        self.grad += g

    def _out(self, data, back):
        out = _T(data)
        _T.tape.append(lambda: back(out.grad))
        return out

    def _pair(self, other):
        return other if isinstance(other, _T) else _T(other)

    def __add__(self, o):
        o = self._pair(o)
        return self._out(self.data + o.data, lambda g: (self._give(g), o._give(g)))

    def __mul__(self, o):
        o = self._pair(o)
        return self._out(self.data * o.data, lambda g: (self._give(g * o.data), o._give(g * self.data)))

    def __sub__(self, o):
        o = self._pair(o)
        return self._out(self.data - o.data, lambda g: (self._give(g), o._give(-g)))

    __radd__, __rmul__ = __add__, __mul__

    def __rsub__(self, o):
        return self._pair(o) - self

    def __matmul__(self, o):
        flip = lambda m: np.swapaxes(m, -1, -2)  # noqa: E731
        return self._out(self.data @ o.data, lambda g: (self._give(g @ flip(o.data)), o._give(flip(self.data) @ g)))

    def sum(self, axis=None, keepdims=False):
        kept = self.data.sum(axis=axis, keepdims=True)
        return self._out(self.data.sum(axis=axis, keepdims=keepdims),
                         lambda g: self._give(g.reshape(kept.shape) * np.ones(self.data.shape)))

    def reshape(self, shape):
        return self._out(self.data.reshape(shape), lambda g: self._give(g.reshape(self.data.shape)))

    def transpose(self, axes):
        back = [axes.index(i) for i in range(len(axes))]
        return self._out(self.data.transpose(axes), lambda g: self._give(g.transpose(back)))

    def exp(self):
        return self._out(np.exp(self.data), lambda g: self._give(g * np.exp(self.data)))

    def log(self):
        return self._out(np.log(self.data), lambda g: self._give(g / self.data))

    def tanh(self):
        return self._out(np.tanh(self.data), lambda g: self._give(g * (1 - np.tanh(self.data) ** 2)))

    def relu(self):
        return self._out(np.where(self.data > 0, self.data, 0), lambda g: self._give(np.where(self.data > 0, g, 0)))

    def backward(self):
        self.grad += 1
        for step in reversed(_T.tape):
            step()
        _T.tape.clear()


def _mean_square(t):
    return (t * t).sum()


def _attention(x, wq, wk, wv):
    t, d = x.data.shape
    split = lambda m: (x @ m).reshape((t, 2, d // 2)).transpose((1, 0, 2))  # noqa: E731
    q, k, v = split(wq), split(wk), split(wv)
    e = (q @ k.transpose((0, 2, 1)) * (d // 2) ** -0.5).exp()
    p = e * (e.sum(-1, keepdims=True).log() * -1.0).exp()
    return _mean_square((p @ v).transpose((1, 0, 2)).reshape((t, d)))


def _mlp(x, w1, b1, w2, b2, onehot):
    logits = (x @ w1 + b1).relu() @ w2 + b2
    log_p = logits - logits.exp().sum(axis=1, keepdims=True).log()
    return (log_p * onehot).sum() * (-1.0 / x.data.shape[0])


def _deep(x):
    y = x
    for _ in range(10_000):
        y = y * 0.999 + 0.001
    return y.sum()


def _diamond(x):
    a = x * x
    long = ((a + 1.0) * 2.0).tanh() + a
    return (long * a + a).sum()


PROGRAMS = {
    "example": lambda x, b: ((x * b) + b).sum(),
    "numbers": lambda x: (3.0 - (2.0 * x + 1.0) * x - 0.5).sum(),
    "functions": lambda x, y: (x.exp() * y.log() + (x * y).tanh() - x.relu()).sum(),
    "broadcast": lambda a, b, c: _mean_square(a * b - c + a),
    "matmul": lambda a, b: _mean_square(a @ b),
    "sum_axis": lambda a, b: _mean_square(a.sum(axis=1) * b) + _mean_square(a.sum(axis=(-1, 0), keepdims=True) * 0.5)
    + _mean_square(a.sum(axis=(0, 2))),
    "views": lambda a, b: _mean_square(a.transpose((1, 2, 0)) * b) + _mean_square(a.reshape((6, 4)).transpose((1, 0)).exp()),
    "diamond": _diamond,
    "same_twice": lambda x: (x @ x).sum() + (x - x).sum() + (x * x).sum(),
    "one_element": lambda x: x * x * 3.0,
    "deep": _deep,
    "mlp": _mlp,
    "attention": _attention,
}


def _run(cls, program, leaves, calls):
    tensors = [cls(np.array(a, float)) for a in leaves]
    values = []
    for _ in range(calls):
        out = PROGRAMS[program](*tensors)
        out.backward()
        values.append(np.array(out.data, float))
    return {"value": np.array(values), "grads": [np.array(t.grad) for t in tensors]}


def reference(program, leaves, calls):
    _T.tape.clear()
    return _run(_T, program, leaves, calls)


def call(module, args):
    return _run(module.Tensor, *args)


def compare(got, want, case):
    default_compare(got["value"], want["value"], 1e-9, 1e-8, "value")
    for i, (a, b) in enumerate(zip(got["grads"], want["grads"])):
        default_compare(a, b, 1e-9, 1e-7, f"gradient of leaf {i}")


def functional_cases():
    rng = np.random.default_rng(0)
    r = lambda *shape: rng.normal(size=shape).round(3).tolist()  # noqa: E731
    onehot = np.eye(3)[[0, 2, 1, 1, 0]].tolist()
    cases = [
        ("example", "example", [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [1.0, 0.0, -1.0]], 1),
        ("numbers on either side", "numbers", [r(3)], 1),
        ("functions, relu at 0", "functions", [[-1.0, 0.0, 0.7], [0.5, 2.0, 3.0]], 1),
        ("broadcast: missing and stretched axes", "broadcast", [r(2, 3, 4), r(3, 1), r(1, 1, 4)], 1),
        ("broadcast: a scalar leaf", "broadcast", [r(2, 2), 1.5, r(2)], 1),
        ("matmul", "matmul", [r(3, 4), r(4, 2)], 1),
        ("batched matmul", "matmul", [r(5, 3, 4), r(5, 4, 2)], 1),
        ("matmul: one side has no batch", "matmul", [r(5, 3, 4), r(4, 2)], 1),
        ("matmul: batch axes broadcast both ways", "matmul", [r(2, 1, 3, 4), r(5, 4, 2)], 1),
        ("sums over axes", "sum_axis", [r(2, 3, 4), r(2, 1)], 1),
        ("reshape and a cyclic transpose", "views", [r(2, 3, 4), r(4, 1)], 1),
        ("paths of different lengths", "diamond", [r(3, 2)], 1),
        ("the same tensor on both sides", "same_twice", [r(3, 3)], 1),
        ("one element, not a scalar shape", "one_element", [[[2.0]]], 1),
        ("two backward passes add up", "diamond", [r(3)], 2),
        ("20,000 operations deep", "deep", [r(2)], 1),
        ("an MLP with cross-entropy", "mlp", [r(5, 4), r(4, 6), r(6), r(6, 3), r(3), onehot], 1),
        ("two-head attention", "attention", [r(4, 6), r(6, 6), r(6, 6), r(6, 6)], 1),
    ]
    return [{"_name": n, "program": p, "leaves": a, "calls": c} for n, p, a, c in cases]


def build() -> Problem:
    return Problem(
        slug="tensor_autograd", title="A tensor autograd engine", difficulty="hard",
        summary="Extend reverse mode to arrays: broadcasting, matrix products, reductions and very deep graphs.",
        params=["program", "leaves", "calls"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
