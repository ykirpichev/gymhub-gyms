"""Grader for gpt_train_step. Private: learners see PROBLEM.md, HINTS.md and the starter only."""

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


def _layernorm(x, g, b):
    n = x.data.shape[-1]
    c = x + x.sum(-1) * (-1.0 / n)
    return c * (((c * c).sum(-1) * (1.0 / n) + 1e-5).log() * -0.5).exp() * g + b


def _gelu(z):
    return z * 0.5 * (((z + z * z * z * 0.044715) * np.sqrt(2 / np.pi)).tanh() + 1.0)


def reference(tokens, w, n_heads):
    _T.tape.clear()
    ids = np.array(tokens)
    b, t = ids.shape
    leaf = {k: _T(v) for k, v in w.items() if k != "blocks"}
    blocks = [{k: _T(v) for k, v in block.items()} for block in w["blocks"]]
    one = np.eye(len(w["wte"]))
    x = _T(one[ids]) @ leaf["wte"] + _T(np.eye(len(w["wpe"]))[:t]) @ leaf["wpe"]
    for p in blocks:
        x = x + _attention(_layernorm(x, p["ln1_g"], p["ln1_b"]), p["wq"], p["wk"], p["wv"], p["wo"], n_heads)
        x = x + (_gelu(_layernorm(x, p["ln2_g"], p["ln2_b"]) @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"])
    logits = _layernorm(x, leaf["lnf_g"], leaf["lnf_b"]) @ leaf["wte"].swap(0, 1)
    target = np.zeros((b, t, len(one)))
    target[:, :-1] = one[ids[:, 1:]] / (b * (t - 1))
    loss = (logits.log_softmax() * -target).sum((0, 1, 2))
    loss.grad += 1
    _T.backward()
    return float(loss.data.item()), {**{k: v.grad for k, v in leaf.items()}, "blocks": [{k: v.grad for k, v in p.items()} for p in blocks]}


def compare(got, want, case):
    if not isinstance(got, (tuple, list)) or len(got) != 2 or not isinstance(got[1], dict):
        raise AssertionError("return (loss, grads) with grads nested like w")
    default_compare(got[0], want[0], 1e-9, 1e-7, "loss")
    a, b = got[1], want[1]
    if set(a) != set(b) or len(a["blocks"]) != len(b["blocks"]):
        raise AssertionError("grads does not have the same keys and number of blocks as w")
    for name in ("lnf_b", "lnf_g"):
        default_compare(a[name], b[name], 1e-9, 1e-6, name)
    for i in reversed(range(len(b["blocks"]))):
        if set(a["blocks"][i]) != set(b["blocks"][i]):
            raise AssertionError(f"blocks[{i}] has the keys {sorted(a['blocks'][i])}")
        for name in ("b2", "w2", "b1", "w1", "ln2_b", "ln2_g", "wo", "wv", "wk", "wq", "ln1_b", "ln1_g"):
            default_compare(a["blocks"][i][name], b["blocks"][i][name], 1e-9, 1e-6, f"blocks[{i}].{name}")
    for name in ("wpe", "wte"):
        default_compare(a[name], b[name], 1e-9, 1e-6, name)


def _model(name, seed, batch, t, tmax, v, d, f, heads, layers, scale=0.5, tokens=None):
    rng = np.random.default_rng(seed)
    r = lambda *shape: (rng.normal(size=shape) * scale).round(4).tolist()  # noqa: E731
    g = lambda: (1 + rng.normal(size=d) * 0.2).round(4).tolist()  # noqa: E731
    blocks = [{"ln1_g": g(), "ln1_b": r(d), "wq": r(d, d), "wk": r(d, d), "wv": r(d, d), "wo": r(d, d), "ln2_g": g(),
               "ln2_b": r(d), "w1": r(d, f), "b1": r(f), "w2": r(f, d), "b2": r(d)} for _ in range(layers)]
    tokens = tokens or rng.integers(0, v, (batch, t)).tolist()
    return {"_name": name, "tokens": tokens, "n_heads": heads,
            "w": {"wte": r(v, d), "wpe": r(tmax, d), "lnf_g": g(), "lnf_b": r(d), "blocks": blocks}}


def functional_cases():
    return [
        _model("no blocks: embedding, norm, loss", 1, 1, 3, 3, 5, 4, 4, 1, 0),
        _model("no blocks: a repeated token", 2, 2, 4, 6, 6, 3, 3, 1, 0, tokens=[[1, 1, 1, 4], [1, 0, 1, 1]]),
        _model("one block, one head", 3, 1, 4, 4, 5, 4, 6, 1, 1),
        _model("one block, a batch, unused positions", 4, 3, 5, 8, 7, 6, 8, 3, 1),
        _model("two blocks", 5, 2, 4, 5, 6, 4, 8, 2, 2),
        _model("two tokens", 6, 2, 2, 2, 4, 4, 5, 2, 1),
        _model("large weights", 7, 2, 5, 5, 6, 4, 8, 2, 2, scale=4.0),
        _model("three blocks", 8, 4, 12, 16, 20, 16, 32, 4, 3, scale=0.2),
    ]


def build() -> Problem:
    return Problem(
        slug="gpt_train_step", title="Every gradient of a small GPT", difficulty="hard",
        summary="Compute the next-token loss of a GPT and the gradient of every parameter by hand.",
        params=["tokens", "w", "n_heads"],
        reference=reference, functional_cases=functional_cases, compare=compare,
    )
