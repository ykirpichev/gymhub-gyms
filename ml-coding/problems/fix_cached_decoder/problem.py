"""Grader for fix_cached_decoder. Private: learners see PROBLEM.md, HINTS.md and the starter only.

An op is ["feed", tokens] or ["truncate", n].
"""

import math

import numpy as np

from gymkit.runner import default_compare
from gymkit.spec import Problem


def _full(w, tokens, heads, kv, base):
    """Logits of the whole sequence, straight from the statement: one head and one query at a time."""
    w = {k: np.array(v, float) for k, v in w.items()}
    x = w["wte"][tokens]
    d = w["wq"].shape[1] // heads

    def rotate(v, m):
        out = v.copy()
        for i in range(d // 2):
            a = m * base ** (-2 * i / d)
            out[2 * i] = v[2 * i] * math.cos(a) - v[2 * i + 1] * math.sin(a)
            out[2 * i + 1] = v[2 * i] * math.sin(a) + v[2 * i + 1] * math.cos(a)
        return out

    q, k, v = x @ w["wq"], x @ w["wk"], x @ w["wv"]
    out = np.zeros((len(tokens), heads * d))
    for h in range(heads):
        g = h // (heads // kv)
        mine, theirs = slice(h * d, (h + 1) * d), slice(g * d, (g + 1) * d)
        keys = [rotate(k[t, theirs], t) for t in range(len(tokens))]
        for t in range(len(tokens)):
            s = np.array([rotate(q[t, mine], t) @ keys[j] for j in range(t + 1)]) / math.sqrt(d)
            p = np.exp(s - s.max())
            out[t, mine] = p / p.sum() @ v[:t + 1, theirs]
    return (x + out @ w["wo"]) @ w["wte"].T


def reference(w, n_heads, n_kv_heads, max_len, base, ops):
    seen, results = [], []
    for kind, value in ops:
        if kind == "truncate":
            seen = seen[:value]
        else:
            seen = seen + value
            results.append(_full(w, seen, n_heads, n_kv_heads, base)[-len(value):])
    return results


def call(module, args):
    w, n_heads, n_kv_heads, max_len, base, ops = args
    decoder, results = module.Decoder(w, n_heads, n_kv_heads, max_len, base), []
    for kind, value in ops:
        if kind == "truncate":
            decoder.truncate(value)
        else:
            results.append(decoder.feed(value))
    return results


def compare(got, want, case):
    feeds = [i for i, op in enumerate(case["ops"]) if op[0] == "feed"]
    for i, a, b in zip(feeds, got, want, strict=True):
        a = np.asarray(a, float)
        if a.shape != b.shape:
            raise AssertionError(f"ops[{i}]: logits of shape {a.shape}, expected {b.shape}")
        off = np.abs(a - b) > 1e-6 * np.maximum(np.abs(b), 1)
        if off.any() or np.isnan(a).any():
            row = int(np.argwhere(off | np.isnan(a))[0][0])
            raise AssertionError(f"ops[{i}] feed{tuple(case['ops'][i][1])}: the logits of token {row} of this chunk are wrong, "
                                 f"largest error {np.abs(a - b).max():.2g}")
        default_compare(a, b, 1e-6, 1e-6, f"ops[{i}]")


def _case(name, seed, heads, kv, d, chunks, D=6, V=9, base=10000.0, ops=None):
    rng = np.random.default_rng(seed)
    r = lambda *shape: rng.normal(size=shape).round(3).tolist()  # noqa: E731
    w = {"wte": r(V, D), "wq": r(D, heads * d), "wk": r(D, kv * d), "wv": r(D, kv * d), "wo": r(heads * d, D)}
    ops = ops or [["feed", rng.integers(0, V, n).tolist()] for n in chunks]
    return {"_name": name, "w": w, "n_heads": heads, "n_kv_heads": kv, "max_len": 40, "base": base, "ops": ops}


def functional_cases():
    return [
        _case("one chunk", 1, 2, 2, 4, [6]),
        _case("one chunk, shared key heads", 2, 4, 2, 4, [6]),
        _case("one chunk, one key head", 3, 3, 1, 2, [5]),
        _case("one token at a time", 4, 2, 2, 4, [1] * 6),
        _case("prefill, then tokens", 5, 4, 2, 2, [4, 1, 1, 1]),
        _case("chunks of different sizes", 6, 2, 1, 6, [2, 3, 1, 4]),
        _case("another base", 7, 2, 2, 4, [3, 2, 2], base=100.0),
        _case("truncate, then continue", 8, 4, 2, 4, None,
              ops=[["feed", [1, 2, 3, 4]], ["feed", [5, 6]], ["truncate", 3], ["feed", [7]], ["feed", [8, 0]]]),
        _case("truncate to nothing", 9, 2, 1, 2, None, ops=[["feed", [1, 2]], ["truncate", 0], ["feed", [3, 4]], ["feed", [5]]]),
        _case("the cache fills up", 10, 4, 4, 2, [30, 5, 4, 1]),
    ]


def build() -> Problem:
    return Problem(
        slug="fix_cached_decoder", title="Repair a decoder with a KV cache", difficulty="hard",
        summary="Find the bugs that make cached generation drift from a full forward pass.",
        params=["w", "n_heads", "n_kv_heads", "max_len", "base", "ops"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
