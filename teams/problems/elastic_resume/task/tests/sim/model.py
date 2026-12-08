"""The toy model and data: a linear model in fixed point (1.0 = 65536), integer gradients, so a run is
exactly reproducible and any change of world size gives bit-identical weights when the parts are right."""
import random

ONE = 65536
LAYOUT = [["embed.weight", 7], ["block0.norm.weight", 3], ["block0.attn.weight", 11], ["block0.attn.bias", 2],
          ["block1.norm.bias", 2], ["block1.mlp.weight", 9], ["head.weight", 5], ["head.bias", 1]]
TOTAL = sum(n for _name, n in LAYOUT)


def samples(seed, n):
    r = random.Random(f"data:{seed}")
    true_w = [r.randrange(-3, 4) for _ in range(TOTAL)]
    out = []
    for _ in range(n):
        x = [r.randrange(-2, 3) for _ in range(TOTAL)]
        out.append({"x": x, "y": sum(a * b for a, b in zip(true_w, x)) + r.randrange(-1, 2)})
    return out


def init_params(seed):
    r = random.Random(f"init:{seed}")
    return [r.randrange(-ONE // 4, ONE // 4) for _ in range(TOTAL)]


def grad_sum(params, batch):
    """Sum over the samples of err * x (fixed point), err = prediction - y."""
    g = [0] * len(params)
    for s in batch:
        err = sum(w * x for w, x in zip(params, s["x"])) - s["y"] * ONE
        for i, x in enumerate(s["x"]):
            g[i] += err * x
    return g
