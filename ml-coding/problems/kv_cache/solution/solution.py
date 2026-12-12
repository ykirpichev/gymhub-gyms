import numpy as np
from numpy.typing import ArrayLike, NDArray


class KVCache:
    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be a positive int")
        self.capacity = capacity
        self.k: NDArray[np.float64]
        self.v: NDArray[np.float64]
        self.t = 0

    def _allocate(self, heads: int, dim: int) -> None:
        self.k = np.zeros((heads, self.capacity, dim))
        self.v = np.zeros((heads, self.capacity, dim))

    def prefill(self, K: ArrayLike, V: ArrayLike) -> None:
        keys, values = np.asarray(K, dtype=np.float64), np.asarray(V, dtype=np.float64)
        if self.t or keys.ndim != 3 or keys.shape != values.shape:
            raise ValueError("prefill needs an empty cache and K, V of shape (heads, T, d)")
        heads, steps, dim = keys.shape
        if heads < 1 or dim < 1 or not 1 <= steps <= self.capacity:
            raise ValueError("prefill exceeds capacity or is empty")
        self._allocate(heads, dim)
        self.k[:, :steps], self.v[:, :steps] = keys, values
        self.t = steps

    def append(self, k: ArrayLike, v: ArrayLike) -> None:
        key, value = np.asarray(k, dtype=np.float64), np.asarray(v, dtype=np.float64)
        if key.ndim != 2 or key.shape != value.shape or min(key.shape) < 1:
            raise ValueError("k and v must share shape (heads, d)")
        if self.t == 0:
            self._allocate(*key.shape)
        elif key.shape != (self.k.shape[0], self.k.shape[2]):
            raise ValueError("k and v must match the cache heads and d")
        if self.t + 1 > self.capacity:
            raise ValueError("capacity exceeded")
        self.k[:, self.t], self.v[:, self.t] = key, value
        self.t += 1

    def get(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self.t == 0:
            raise ValueError("empty cache")
        return self.k[:, :self.t].copy(), self.v[:, :self.t].copy()

    def attention(self, query: ArrayLike) -> NDArray[np.float64]:
        if self.t == 0:
            raise ValueError("empty cache")
        q = np.asarray(query, dtype=np.float64)
        heads, _, dim = self.k.shape
        if q.shape != (heads, dim):
            raise ValueError("query must have shape (heads, d)")
        keys, values = self.k[:, :self.t], self.v[:, :self.t]
        scores = np.einsum("hd,htd->ht", q, keys) / np.sqrt(dim)
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        return np.einsum("ht,htd->hd", weights, values)

    @staticmethod
    def memory_bytes(layers: int, heads: int, dim: int, seq: int, batch: int, dtype: str) -> int:
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in (layers, heads, dim, seq, batch)):
            raise ValueError("sizes must be non-negative ints")
        try:
            itemsize = np.dtype(dtype).itemsize
        except TypeError:
            raise ValueError(f"unknown dtype {dtype!r}") from None
        return 2 * layers * heads * dim * seq * batch * int(itemsize)
