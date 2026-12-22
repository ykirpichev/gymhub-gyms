from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray


class Config(TypedDict):
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden: int
    vocab_size: int


def solve(ckpt: dict[str, list], config: Config) -> dict[str, Any]:
    D, d, F, V = config["d_model"], config["head_dim"], config["hidden"], config["vocab_size"]
    used: set[str] = set()

    def take(name: str, *shape: int | None) -> NDArray[np.float64]:
        """The tensor, after checking its shape. None allows any size."""
        if name not in ckpt:
            raise ValueError(f"missing: {name}")
        used.add(name)
        value = np.array(ckpt[name], dtype=np.float64)
        if value.ndim != len(shape) or any(n is not None and n != m for n, m in zip(shape, value.shape)):
            raise ValueError(f"{name}: shape {value.shape}, expected {shape}")
        return value

    def table(name: str) -> NDArray[np.float64]:
        rows = take(name, None, D)
        if len(rows) < V:
            raise ValueError(f"{name}: {len(rows)} rows for a vocabulary of {V}")
        return rows[:V]

    def rotated(name: str, heads: int) -> NDArray[np.float64]:
        rows = take(name, heads * d, D).reshape(heads, 2, d // 2, D)
        return rows.swapaxes(1, 2).reshape(heads * d, D).T

    blocks = []
    for i in range(config["n_layers"]):
        at = f"model.layers.{i}."
        gate_up = take(at + "mlp.gate_up_proj.weight", 2 * F, D)
        blocks.append({
            "g1": take(at + "input_layernorm.weight", D),
            "g2": take(at + "post_attention_layernorm.weight", D),
            "wq": rotated(at + "self_attn.q_proj.weight", config["n_heads"]),
            "wk": rotated(at + "self_attn.k_proj.weight", config["n_kv_heads"]),
            "wv": take(at + "self_attn.v_proj.weight", config["n_kv_heads"] * d, D).T,
            "wo": take(at + "self_attn.o_proj.weight", D, config["n_heads"] * d).T,
            "w_gate": gate_up[:F].T,
            "w_up": gate_up[F:].T,
            "w_down": take(at + "mlp.down_proj.weight", D, F).T,
        })
    wte = table("model.embed_tokens.weight")
    head = table("lm_head.weight") if "lm_head.weight" in ckpt else wte
    result = {"wte": wte, "g_final": take("model.norm.weight", D), "head": head.T, "blocks": blocks}

    unknown = [name for name in ckpt if name not in used and not name.endswith("rotary_emb.inv_freq")]
    if unknown:
        raise ValueError(f"unknown: {sorted(unknown)}")
    return result
