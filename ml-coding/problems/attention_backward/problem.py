"""Grader for attention_backward. Private: learners see PROBLEM.md, HINTS.md and the starter only."""

import numpy as np

from gymkit.runner import default_compare
from gymkit.spec import Problem


class _T:
    """A small tape engine. Expected gradients come from it, not from hand-written formulas."""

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

    def __add__(self, o):
        o = o if isinstance(o, _T) else _T(o)
        return self._out(self.data + o.data, lambda g: (self._give(g), o._give(g)))

    def __mul__(self, o):
        o = o if isinstance(o, _T) else _T(o)
        return self._out(self.data * o.data, lambda g: (self._give(g * o.data), o._give(g * self.data)))

    def __matmul__(self, o):
        flip = lambda m: np.swapaxes(m, -1, -2)  # noqa: E731
        return self._out(self.data @ o.data, lambda g: (self._give(g @ flip(o.data)), o._give(flip(self.data) @ g)))

    def sum(self, axis):
        return self._out(self.data.sum(axis, keepdims=True), lambda g: self._give(g * np.ones(self.data.shape)))

    def reshape(self, shape):
        return self._out(self.data.reshape(shape), lambda g: self._give(g.reshape(self.data.shape)))

    def swap(self, a, b):
        return self._out(self.data.swapaxes(a, b), lambda g: self._give(g.swapaxes(a, b)))

    def exp(self):
        return self._out(np.exp(self.data), lambda g: self._give(g * np.exp(self.data)))

    def log(self):
        return self._out(np.log(self.data), lambda g: self._give(g / self.data))

    def tanh(self):
        return self._out(np.tanh(self.data), lambda g: self._give(g * (1 - np.tanh(self.data) ** 2)))

    def log_softmax(self):
        """Over the last axis. The shift by the maximum is a constant: it cancels."""
        z = self + -self.data.max(-1, keepdims=True)
        return z + z.exp().sum(-1).log() * -1.0

    @staticmethod
    def backward():
        for step in reversed(_T.tape):
            step()
        _T.tape.clear()


def _attention(x, wq, wk, wv, wo, heads):
    """Causal self-attention on (..., T, D)."""
    *batch, t, d = x.data.shape
    split = lambda m: (x @ m).reshape((*batch, t, heads, d // heads)).swap(-2, -3)  # noqa: E731
    q, k, v = split(wq), split(wk), split(wv)
    blocked = np.where(np.tri(t, dtype=bool), 0.0, -1e30)
    p = ((q @ k.swap(-1, -2)) * (d // heads) ** -0.5 + blocked).log_softmax().exp()
    return (p @ v).swap(-2, -3).reshape((*batch, t, d)) @ wo


_NAMES = ("x", "wq", "wk", "wv", "wo")


def reference(x, wq, wk, wv, wo, n_heads, grad_out):
    _T.tape.clear()
    leaves = [_T(a) for a in (x, wq, wk, wv, wo)]
    out = _attention(*leaves, n_heads)
    out.grad += np.asarray(grad_out, float)
    _T.backward()
    return out.data, {name: t.grad for name, t in zip(_NAMES, leaves)}


def compare(got, want, case):
    if not isinstance(got, (tuple, list)) or len(got) != 2 or not isinstance(got[1], dict):
        raise AssertionError("return (out, grads) with grads a dict")
    if set(got[1]) != set(_NAMES):
        raise AssertionError(f"grads has the keys {sorted(got[1])}, expected {sorted(_NAMES)}")
    default_compare(got[0], want[0], 1e-8, 1e-6, "out")
    for name in ("wo", "wv", "wk", "wq", "x"):
        default_compare(got[1][name], want[1][name], 1e-8, 1e-6, f'grads["{name}"]')


def _random(name, seed, t, d, heads, scale=1.0):
    rng = np.random.default_rng(seed)
    draw = lambda *shape: rng.normal(size=shape).round(3)  # noqa: E731
    return {"_name": name, "x": (draw(t, d) * scale).tolist(), "wq": draw(d, d).tolist(), "wk": draw(d, d).tolist(),
            "wv": draw(d, d).tolist(), "wo": draw(d, d).tolist(), "n_heads": heads, "grad_out": draw(t, d).tolist()}


def functional_cases():
    one = [[1.0, 0.0], [0.0, 1.0]]
    return [
        {"_name": "example", "x": one, "wq": one, "wk": one, "wv": one, "wo": one, "n_heads": 1, "grad_out": one},
        _random("one token: no gradient for queries and keys", 1, 1, 4, 2),
        _random("one head", 2, 4, 3, 1),
        _random("two heads", 3, 3, 4, 2),
        _random("heads of width 1", 4, 5, 3, 3),
        _random("T = H = d: a wrong reshape still fits", 5, 3, 9, 3),
        _random("scores in the thousands", 6, 5, 6, 2, scale=60.0),
        _random("40 tokens, 4 heads", 7, 40, 32, 4, scale=0.3),
    ]


def build() -> Problem:
    return Problem(
        slug="attention_backward", title="Backpropagate through causal attention", difficulty="hard",
        summary="Derive the gradients of multi-head causal attention for its input and all four projections.",
        params=["x", "wq", "wk", "wv", "wo", "n_heads", "grad_out"],
        reference=reference, functional_cases=functional_cases, compare=compare,
    )
