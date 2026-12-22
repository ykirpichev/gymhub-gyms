import numpy as np


def solve(scores, labels, live):
    knots, index = np.unique(np.asarray(scores, float), return_inverse=True)
    weight = np.bincount(index).tolist()
    total = np.bincount(index, weights=labels).tolist()
    stack = []
    for s, w in zip(total, weight):
        size = 1
        while stack and stack[-1][0] * w >= s * stack[-1][1]:
            s0, w0, size0 = stack.pop()
            s, w, size = s + s0, w + w0, size + size0
        stack.append((s, w, size))
    fitted = np.repeat([s / w for s, w, _ in stack], [size for _, _, size in stack])
    return np.interp(live, knots, fitted).tolist()
