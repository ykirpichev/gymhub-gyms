import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(logits, weights, ids, T, E):
    # Top-2 experts per token, largest first, and their softmax renormalized over the two.
    top, index = torch.topk(logits.double(), 2, dim=-1)
    ids.copy_(index.to(torch.int32))
    weights.copy_(torch.softmax(top, dim=-1).float())


def _case(T, E, seed, name):
    # A random permutation per row keeps the logits distinct, so the top two are never tied.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    ranks = torch.argsort(torch.rand(T, E, generator=generator), dim=-1).float()
    noise = cuda_rand(T, E, seed=seed + 1, low=0.0, high=0.5)
    return {
        "_name": name,
        "logits": (ranks.to(noise.device) * 0.75 + noise - E * 0.4).contiguous(),
        "weights": cuda_empty(T, 2),
        "ids": cuda_empty(T, 2, dtype=torch.int32),
        "T": T,
        "E": E,
    }


def functional_cases():
    known = {
        "_name": "example",
        "logits": cuda_tensor([0.5, 2.0, -1.0, 1.0, 3.0, 0.0, 0.0, 1.0], (2, 4)),
        "weights": cuda_empty(2, 2),
        "ids": cuda_empty(2, 2, dtype=torch.int32),
        "T": 2,
        "E": 4,
    }
    shapes = [(1, 2), (3, 5), (17, 8), (100, 16), (1000, 64), (333, 128), (4096, 8)]
    return [known] + [_case(t, e, i + 1, f"T={t},E={e}") for i, (t, e) in enumerate(shapes)]


def performance_case(seed: int = 123):
    return _case(65536, 64, seed, "perf")


def traffic(case):
    return case["T"] * case["E"] * 4 + case["T"] * 2 * 8


_COMPILED = {}


def _eager(logits):
    top, index = torch.topk(logits, 2, dim=-1)
    return torch.softmax(top, dim=-1), index.to(torch.int32)


def baseline(logits, weights, ids, T, E):
    """What this kernel is measured against: the same computation in PyTorch, compiled by torch.compile."""
    if "fn" not in _COMPILED:
        _COMPILED["fn"] = torch.compile(_eager)
    w, i = _COMPILED["fn"](logits)
    weights.copy_(w)
    ids.copy_(i)


def build() -> Problem:
    return Problem(
        slug="moe_router",
        title="Top-2 MoE router",
        difficulty="medium",
        summary="For each token pick its two highest-scoring experts and their gate weights, in one pass over the logits.",
        atol=1e-5,
        rtol=1e-5,
        params=[
            Param("logits", "tensor"),
            Param("weights", "tensor", output=True),
            Param("ids", "tensor", dtype="int32", output=True),
            Param("T", "int"),
            Param("E", "int"),
        ],
        reference=reference,
        baseline=baseline,
        baseline_name="torch.compile",
        functional_cases=functional_cases,
        performance_case=performance_case,
        traffic_bytes=traffic,
    )
