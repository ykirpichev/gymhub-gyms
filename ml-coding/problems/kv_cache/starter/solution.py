import numpy as np
from numpy.typing import ArrayLike, NDArray


class KVCache:
    def __init__(self, capacity: int) -> None:
        """Fixed-capacity cache for keys and values of shape (heads, T, d)."""
        pass

    def prefill(self, K: ArrayLike, V: ArrayLike) -> None:
        """Store a prompt. K and V have shape (heads, T, d). The cache must be empty."""
        pass

    def append(self, k: ArrayLike, v: ArrayLike) -> None:
        """Append one time step. k and v have shape (heads, d)."""
        pass

    def get(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return (K, V) for the filled prefix, each of shape (heads, T, d)."""
        pass

    def attention(self, query: ArrayLike) -> NDArray[np.float64]:
        """Attend with one query per head, shape (heads, d). Return shape (heads, d)."""
        pass

    @staticmethod
    def memory_bytes(layers: int, heads: int, dim: int, seq: int, batch: int, dtype: str) -> int:
        """Bytes used by stacked key and value caches."""
        pass
