import numpy as np


def solve(steps, gamma, beta, momentum, eps):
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
