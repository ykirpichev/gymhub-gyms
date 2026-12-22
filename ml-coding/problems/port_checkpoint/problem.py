"""Grader for port_checkpoint. Private: learners see PROBLEM.md, HINTS.md and the starter only."""

import numpy as np

from gymkit.runner import default_compare
from gymkit.spec import Problem


def reference(ckpt, config):
    D, H, G, d, F, V = (config[k] for k in ("d_model", "n_heads", "n_kv_heads", "head_dim", "hidden", "vocab_size"))
    layer = {"input_layernorm": (D,), "post_attention_layernorm": (D,), "self_attn.q_proj": (H * d, D),
             "self_attn.k_proj": (G * d, D), "self_attn.v_proj": (G * d, D), "self_attn.o_proj": (D, H * d),
             "mlp.gate_up_proj": (2 * F, D), "mlp.down_proj": (D, F)}
    shapes = {f"model.layers.{i}.{k}.weight": s for i in range(config["n_layers"]) for k, s in layer.items()}
    shapes["model.norm.weight"] = (D,)
    c = {k: np.array(v, float) for k, v in ckpt.items() if not k.endswith("rotary_emb.inv_freq")}
    tables = {"model.embed_tokens.weight", "lm_head.weight"}
    if set(c) - tables != set(shapes) or "model.embed_tokens.weight" not in c:
        return "ValueError"
    if any(c[k].shape != s for k, s in shapes.items()):
        return "ValueError"
    if any(k in c and (c[k].ndim != 2 or c[k].shape[1] != D or len(c[k]) < V) for k in tables):
        return "ValueError"

    def reorder(m, heads):
        out = np.zeros((D, heads * d))
        for h in range(heads):
            for j in range(d // 2):
                out[:, h * d + 2 * j] = m[h * d + j]
                out[:, h * d + 2 * j + 1] = m[h * d + j + d // 2]
        return out

    blocks = []
    for i in range(config["n_layers"]):
        g = lambda name: c[f"model.layers.{i}.{name}.weight"]  # noqa: B023, E731
        blocks.append({"g1": g("input_layernorm"), "g2": g("post_attention_layernorm"),
                       "wq": reorder(g("self_attn.q_proj"), H), "wk": reorder(g("self_attn.k_proj"), G),
                       "wv": g("self_attn.v_proj").T, "wo": g("self_attn.o_proj").T,
                       "w_gate": g("mlp.gate_up_proj")[:F].T, "w_up": g("mlp.gate_up_proj")[F:].T,
                       "w_down": g("mlp.down_proj").T})
    wte = c["model.embed_tokens.weight"][:V]
    return {"wte": wte, "g_final": c["model.norm.weight"], "head": c.get("lm_head.weight", wte)[:V].T, "blocks": blocks}


def call(module, args):
    try:
        return module.solve(*args)
    except ValueError:
        return "ValueError"


def compare(got, want, case):
    if isinstance(want, str) or isinstance(got, str):
        if not isinstance(got, str) or got != want:
            raise AssertionError("expected ValueError for this checkpoint" if isinstance(want, str)
                                 else "raised ValueError for a valid checkpoint")
        return
    if not isinstance(got, dict) or set(got) != set(want):
        raise AssertionError(f"return a dict with the keys {sorted(want)}")
    if len(got["blocks"]) != len(want["blocks"]):
        raise AssertionError(f"{len(got['blocks'])} blocks, expected {len(want['blocks'])}")
    for name in ("wte", "g_final", "head"):
        default_compare(got[name], want[name], 1e-9, 1e-9, name)
    for i, (a, b) in enumerate(zip(got["blocks"], want["blocks"])):
        if set(a) != set(b):
            raise AssertionError(f"blocks[{i}] has the keys {sorted(a)}, expected {sorted(b)}")
        for name in b:
            default_compare(a[name], b[name], 1e-9, 1e-9, f"blocks[{i}].{name}")


def _make(name, seed, layers, D, H, G, d, F, V, padded, tied=False, edit=None):
    rng = np.random.default_rng(seed)
    r = lambda *shape: rng.normal(size=shape).round(3).tolist()  # noqa: E731
    ckpt = {"model.embed_tokens.weight": r(padded, D)}
    for i in range(layers):
        at = f"model.layers.{i}."
        ckpt |= {at + "self_attn.q_proj.weight": r(H * d, D), at + "self_attn.k_proj.weight": r(G * d, D),
                 at + "self_attn.v_proj.weight": r(G * d, D), at + "self_attn.o_proj.weight": r(D, H * d),
                 at + "self_attn.rotary_emb.inv_freq": r(d // 2),
                 at + "mlp.gate_up_proj.weight": r(2 * F, D), at + "mlp.down_proj.weight": r(D, F),
                 at + "input_layernorm.weight": r(D), at + "post_attention_layernorm.weight": r(D)}
    ckpt["model.norm.weight"] = r(D)
    if not tied:
        ckpt["lm_head.weight"] = r(padded, D)
    if edit:
        edit(ckpt)
    return {"_name": name, "ckpt": ckpt, "config": {"n_layers": layers, "d_model": D, "n_heads": H, "n_kv_heads": G,
                                                    "head_dim": d, "hidden": F, "vocab_size": V}}


def functional_cases():
    q = "model.layers.0.self_attn.q_proj.weight"

    def transpose(c):
        c[q] = np.array(c[q]).T.tolist()

    return [
        _make("one head of width 4", 1, 1, 4, 1, 1, 4, 3, 5, 5),
        _make("d = 8: the order matters", 2, 1, 8, 1, 1, 8, 5, 6, 6),
        _make("grouped keys, two layers", 3, 2, 24, 4, 2, 6, 10, 7, 7),
        _make("head_dim is not D / H", 4, 1, 6, 2, 1, 8, 4, 5, 5),
        _make("square matrices hide a missing transpose", 5, 1, 8, 1, 1, 8, 4, 8, 8),
        _make("padded vocabulary", 6, 1, 4, 2, 1, 2, 3, 5, 8),
        _make("tied output", 7, 1, 4, 2, 2, 2, 3, 5, 8, tied=True),
        _make("no layers", 8, 0, 4, 2, 2, 2, 3, 5, 5),
        _make("a missing tensor", 9, 1, 4, 2, 2, 2, 3, 5, 5, edit=lambda c: c.pop("model.layers.0.mlp.down_proj.weight")),
        _make("a bias your model does not have", 10, 1, 4, 2, 2, 2, 3, 5, 5,
              edit=lambda c: c.update({"model.layers.0.self_attn.q_proj.bias": [0.0] * 4})),
        _make("more layers than the config", 11, 2, 4, 2, 2, 2, 3, 5, 5,
              edit=lambda c: [c.pop(k) for k in list(c) if ".layers.0." in k and "norm" in k] and None),
        _make("already transposed", 12, 1, 6, 2, 1, 2, 3, 5, 5, edit=transpose),
        _make("a vocabulary that is too small", 13, 1, 4, 2, 2, 2, 3, 9, 8),
    ]


def build() -> Problem:
    return Problem(
        slug="port_checkpoint", title="Port a checkpoint to your own model", difficulty="hard",
        summary="Convert published weights: transposes, fused matrices, tied embeddings and a different rotary layout.",
        params=["ckpt", "config"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
