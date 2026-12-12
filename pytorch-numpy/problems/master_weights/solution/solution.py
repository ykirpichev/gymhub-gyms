import numpy as np


def solve(w0: float, grads: list[float], lr: float) -> list[float]:
    w16 = np.float16(w0)
    w32 = np.float32(w0)
    for g in grads:
        w16 = np.float16(w16 - np.float16(lr * g))
        w32 = np.float32(w32 - np.float32(lr * g))
    return [float(w16), float(w32), float(np.float16(w32))]
