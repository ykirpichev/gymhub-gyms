import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(
    param: ArrayLike,
    grad: ArrayLike,
    m: ArrayLike,
    v: ArrayLike,
    t: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    p = np.asarray(param, dtype=np.float64)
    g = np.asarray(grad, dtype=np.float64)
    first = beta1 * np.asarray(m, dtype=np.float64) + (1 - beta1) * g
    second = beta2 * np.asarray(v, dtype=np.float64) + (1 - beta2) * g * g
    m_hat = first / (1 - beta1 ** t)
    v_hat = second / (1 - beta2 ** t)
    p = p - lr * weight_decay * p
    p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
    return (p, first, second)
