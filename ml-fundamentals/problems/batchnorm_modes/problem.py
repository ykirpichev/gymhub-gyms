import numpy as np

from gymkit.spec import Problem


def reference(steps, gamma, beta, momentum, eps):
    gamma, beta = (np.asarray(v, float).reshape(1, -1, 1, 1) for v in (gamma, beta))
    running_mean, running_var = np.zeros(gamma.size), np.ones(gamma.size)
    outputs = []
    for mode, x in steps:
        x = np.asarray(x, float)
        if mode == "train":
            mean, var = x.mean(axis=(0, 2, 3)), x.var(axis=(0, 2, 3))
            n = x.size / x.shape[1]
            running_mean = (1 - momentum) * running_mean + momentum * mean
            running_var = (1 - momentum) * running_var + momentum * var * n / (n - 1)
        else:
            mean, var = running_mean, running_var
        scaled = (x - mean.reshape(1, -1, 1, 1)) / np.sqrt(var.reshape(1, -1, 1, 1) + eps)
        outputs.append((gamma * scaled + beta).tolist())
    return [outputs, running_mean.tolist(), running_var.tolist()]


def case(name, seed, shapes, momentum=0.1, eps=1e-5):
    rng = np.random.default_rng(seed)
    channels = shapes[0][1][1]
    center, scale = rng.uniform(-5, 5, channels), rng.uniform(0.5, 4, channels)
    steps = [[mode, (rng.normal(size=shape) * scale.reshape(1, -1, 1, 1) + center.reshape(1, -1, 1, 1)).round(3).tolist()]
             for mode, shape in shapes]
    return {"_name": name, "steps": steps, "gamma": rng.uniform(0.5, 2, channels).round(3).tolist(),
            "beta": rng.uniform(-1, 1, channels).round(3).tolist(), "momentum": momentum, "eps": eps}


def cases():
    return [
        {"_name": "one channel, two pixels", "steps": [["train", [[[[1.0]]], [[[3.0]]]]]], "gamma": [1.0], "beta": [0.0],
         "momentum": 0.1, "eps": 0.0},
        {"_name": "eval before any training", "steps": [["eval", [[[[2.0, 4.0]]]]]], "gamma": [2.0], "beta": [1.0],
         "momentum": 0.1, "eps": 0.0},
        case("train, then one image in eval mode", 1, [("train", (4, 2, 3, 3)), ("eval", (1, 2, 3, 3))]),
        case("eval in the middle changes nothing", 2,
             [("train", (4, 3, 2, 2)), ("eval", (2, 3, 2, 2)), ("train", (3, 3, 2, 2)), ("eval", (2, 3, 2, 2))]),
        case("momentum 0.5 and a large eps", 3, [("train", (6, 4, 2, 3))] * 3 + [("eval", (2, 4, 2, 3))], 0.5, 0.1),
    ]


def build():
    return Problem(slug="batchnorm_modes", title="Implement BatchNorm in both modes", difficulty="medium",
                   summary="BatchNorm for images with running statistics, as in PyTorch.",
                   params=["steps", "gamma", "beta", "momentum", "eps"], reference=reference, functional_cases=cases,
                   atol=1e-7, rtol=1e-6)
