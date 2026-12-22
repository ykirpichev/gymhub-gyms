import math

import torch

from gpu_gym.inputs import cuda_empty, cuda_rand
from gpu_gym.spec import Param, Problem

EPS = 1e-5


def _norm(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight


def _rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


def _block(x, norm1, norm2, Wq, Wk, Wv, Wo, Wg, Wu, Wd, cos, sin, T, D, H):
    n = _norm(x, norm1)
    q, k, v = ((n @ W).view(T, H, D // H).transpose(0, 1) for W in (Wq, Wk, Wv))
    a = torch.nn.functional.scaled_dot_product_attention(_rotate(q, cos, sin), _rotate(k, cos, sin), v, is_causal=True)
    h = x + a.transpose(0, 1).reshape(T, D) @ Wo
    n = _norm(h, norm2)
    return h + (torch.nn.functional.silu(n @ Wg) * (n @ Wu)) @ Wd


def reference(x, norm1, norm2, Wq, Wk, Wv, Wo, Wg, Wu, Wd, cos, sin, y, T, D, H, F):
    # float64 so the reference adds no rounding error of its own.
    tensors = [t.double() for t in (x, norm1, norm2, Wq, Wk, Wv, Wo, Wg, Wu, Wd, cos, sin)]
    y.copy_(_block(*tensors, T, D, H).float())


def baseline(x, norm1, norm2, Wq, Wk, Wv, Wo, Wg, Wu, Wd, cos, sin, y, T, D, H, F):
    """What the benchmark times a solution against: the same block in FP32 PyTorch, with its fused attention."""
    y.copy_(_block(x, norm1, norm2, Wq, Wk, Wv, Wo, Wg, Wu, Wd, cos, sin, T, D, H))


def _case(t, d, h, f, seed, name):
    def weight(rows, cols, k):
        r = math.sqrt(3.0 / rows)  # keeps values near 1 through every layer
        return cuda_rand(rows, cols, seed=seed + k, low=-r, high=r)

    half = d // h // 2
    angle = torch.arange(t).double().unsqueeze(1) * 10000.0 ** (-torch.arange(half).double() / half)
    return {
        "_name": name,
        "x": cuda_rand(t, d, seed=seed, low=-2.0, high=2.0),
        "norm1": cuda_rand(d, seed=seed + 1, low=0.5, high=1.5),
        "norm2": cuda_rand(d, seed=seed + 2, low=0.5, high=1.5),
        "Wq": weight(d, d, 3), "Wk": weight(d, d, 4), "Wv": weight(d, d, 5), "Wo": weight(d, d, 6),
        "Wg": weight(d, f, 7), "Wu": weight(d, f, 8), "Wd": weight(f, d, 9),
        "cos": angle.cos().float().cuda(), "sin": angle.sin().float().cuda(),
        "y": cuda_empty(t, d),
        "T": t, "D": d, "H": h, "F": f,
    }


def functional_cases():
    shapes = [(1, 4, 1, 8), (2, 8, 2, 16), (7, 32, 4, 48), (33, 64, 2, 100), (100, 256, 4, 680), (300, 512, 8, 1376)]
    return [_case(*s, index + 1, "T={},D={},H={},F={}".format(*s)) for index, s in enumerate(shapes)]


def performance_case(seed: int = 123):
    return _case(1024, 768, 12, 2048, seed, "perf")


def traffic(case):
    t, d, f = case["T"], case["D"], case["F"]
    return (2 * t * d + 4 * d * d + 3 * d * f) * 4


def flops(case):
    # Four D x D and three D x F projections, and attention over the lower triangle.
    t, d, f = case["T"], case["D"], case["F"]
    return 2 * t * (4 * d * d + 3 * d * f) + 2 * t * t * d


def build() -> Problem:
    inputs = ["x", "norm1", "norm2", "Wq", "Wk", "Wv", "Wo", "Wg", "Wu", "Wd", "cos", "sin"]
    return Problem(
        slug="llama_block", title="Final project: a Llama block", difficulty="hard",
        summary="One whole transformer layer from your own kernels: RMSNorm, RoPE, causal attention and SwiGLU.",
        atol=1e-3, rtol=1e-3,
        params=[Param(name, "tensor") for name in inputs] + [Param("y", "tensor", output=True)]
        + [Param(name, "int") for name in ("T", "D", "H", "F")],
        reference=reference, baseline=baseline, baseline_name="PyTorch (FP32, fused attention)",
        functional_cases=functional_cases, performance_case=performance_case, traffic_bytes=traffic, flops=flops,
    )
