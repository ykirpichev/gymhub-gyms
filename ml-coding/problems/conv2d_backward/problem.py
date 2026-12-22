"""Grader for conv2d_backward. Private: learners see PROBLEM.md, HINTS.md and the starter only."""

import signal

import numpy as np

from gymkit.runner import default_compare
from gymkit.spec import Problem

LIMIT_S = 10


def reference(x, weight, bias, stride, padding, grad_y):
    """Gather windows by index and scatter with np.add.at."""
    x, w, g = np.asarray(x, float), np.asarray(weight, float), np.asarray(grad_y, float)
    n, cin, height, width = x.shape
    kh, kw = w.shape[2:]
    rows = np.arange(g.shape[2])[:, None] * stride + np.arange(kh)
    cols = np.arange(g.shape[3])[:, None] * stride + np.arange(kw)
    xp = np.zeros((n, cin, height + 2 * padding, width + 2 * padding))
    xp[:, :, padding:padding + height, padding:padding + width] = x
    r, c = rows[:, None, :, None], cols[None, :, None, :]
    windows = xp[:, :, r, c]  # N, Cin, Ho, Wo, kh, kw
    dw = np.einsum("noij,ncijuv->ocuv", g, windows, optimize=True)
    share = np.einsum("noij,ocuv->ncijuv", g, w, optimize=True)
    dxp = np.zeros_like(xp)
    np.add.at(dxp, (slice(None), slice(None), r, c), share)
    return dxp[:, :, padding:padding + height, padding:padding + width], dw, g.sum((0, 2, 3))


class _Slow(Exception):
    pass


def call(module, args):
    def stop(_signum, _frame):
        raise _Slow

    before = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, LIMIT_S)
    try:
        return module.solve(*args)
    except _Slow:
        raise AssertionError(f"still running after {LIMIT_S} s: handle all images and channels of an output position together") from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def compare(got, want, case):
    if not isinstance(got, (tuple, list)) or len(got) != 3:
        raise AssertionError("return (dx, dweight, dbias)")
    for name, a, b in zip(("dx", "dweight", "dbias"), got, want):
        default_compare(a, b, 1e-8, 1e-7, name)


def _random(name, seed, n, cin, cout, h, w, kh, kw, stride, padding):
    rng = np.random.default_rng(seed)
    out = (n, cout, (h + 2 * padding - kh) // stride + 1, (w + 2 * padding - kw) // stride + 1)
    draw = lambda *shape: rng.normal(size=shape).round(3).tolist()  # noqa: E731
    return {"_name": name, "x": draw(n, cin, h, w), "weight": draw(cout, cin, kh, kw), "bias": draw(cout),
            "stride": stride, "padding": padding, "grad_y": draw(*out)}


def functional_cases():
    return [
        {"_name": "example", "x": [[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], "weight": [[[[1, 2], [3, 4]]]], "bias": [0],
         "stride": 1, "padding": 0, "grad_y": [[[[1, 0], [0, 2]]]]},
        _random("one window", 1, 1, 2, 3, 2, 3, 2, 3, 1, 0),
        _random("padding", 2, 2, 2, 3, 4, 4, 3, 3, 1, 1),
        _random("stride leaves a column unread", 3, 2, 1, 2, 6, 7, 3, 2, 2, 0),
        _random("stride 3, padding 2", 4, 3, 2, 2, 7, 5, 3, 3, 3, 2),
        _random("stride larger than the filter", 5, 2, 2, 2, 7, 7, 1, 2, 3, 0),
        _random("rectangular filter", 6, 2, 3, 4, 5, 8, 1, 4, 1, 1),
        _random("32 images, 64 channels", 7, 32, 16, 64, 16, 16, 3, 3, 1, 1),
    ]


def build() -> Problem:
    return Problem(
        slug="conv2d_backward", title="Backpropagate through a convolution", difficulty="hard",
        summary="Compute input, filter and bias gradients for a strided, padded batch convolution.",
        params=["x", "weight", "bias", "stride", "padding", "grad_y"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
