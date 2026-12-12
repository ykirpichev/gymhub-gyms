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
    pass
