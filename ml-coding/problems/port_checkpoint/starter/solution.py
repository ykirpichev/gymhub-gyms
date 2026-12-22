from typing import Any, TypedDict


class Config(TypedDict):
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden: int
    vocab_size: int


def solve(ckpt: dict[str, list], config: Config) -> dict[str, Any]:
    """Return {"wte", "g_final", "head", "blocks"} as float64 arrays."""
    raise NotImplementedError
