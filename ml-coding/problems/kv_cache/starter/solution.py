import numpy as np
from numpy.typing import ArrayLike, NDArray


class KVCache:
    def __init__(self, capacity: int) -> None:
        """Fixed-capacity cache for keys and values of shape (heads, T, d)."""
        raise NotImplementedError

    def prefill(self, K: ArrayLike, V: ArrayLike) -> None:
        """Store a prompt. K and V have shape (heads, T, d). The cache must be empty."""
        raise NotImplementedError

    def append(self, k: ArrayLike, v: ArrayLike) -> None:
        """Append one time step. k and v have shape (heads, d)."""
        raise NotImplementedError

    def get(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return (K, V) for the filled prefix, each of shape (heads, T, d)."""
        raise NotImplementedError

    def attention(self, query: ArrayLike) -> NDArray[np.float64]:
        """Attend with one query per head, shape (heads, d). Return shape (heads, d)."""
        raise NotImplementedError

    @staticmethod
    def memory_bytes(layers: int, heads: int, dim: int, seq: int, batch: int, dtype: str) -> int:
        """Bytes used by stacked key and value caches."""
        raise NotImplementedError
