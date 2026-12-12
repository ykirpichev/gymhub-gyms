from typing import Literal, TypedDict


class ModelConfig(TypedDict):
    vocab: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    mlp: Literal["swiglu", "gelu"]
    tied: bool


def solve(cfg: ModelConfig) -> int:
    d = cfg["d_model"]
    hd = d // cfg["n_heads"]
    kv = cfg["n_kv_heads"] * hd
    attn = 2 * d * d + 2 * d * kv
    mlp = (3 if cfg["mlp"] == "swiglu" else 2) * d * cfg["d_ff"]
    layer = attn + mlp + 2 * d
    emb = cfg["vocab"] * d * (1 if cfg["tied"] else 2)
    return cfg["n_layers"] * layer + emb + d
