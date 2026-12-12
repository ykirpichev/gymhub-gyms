import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def _normalize(x: FloatArray) -> FloatArray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _cross_entropy_diagonal(logits: FloatArray) -> float:
    m = logits.max(axis=1, keepdims=True)
    shifted = logits - m
    return float(np.mean(np.log(np.exp(shifted).sum(axis=1)) - np.diag(shifted)))


def solve(img: list[list[float]], txt: list[list[float]], temperature: float) -> float:
    images = np.asarray(img, dtype=np.float64)
    texts = np.asarray(txt, dtype=np.float64)
    if images.ndim != 2 or images.shape != texts.shape or not temperature > 0:
        raise ValueError("img and txt must both be N x d, and temperature must be positive")
    logits = _normalize(images) @ _normalize(texts).T / temperature
    return (_cross_entropy_diagonal(logits) + _cross_entropy_diagonal(logits.T)) / 2
