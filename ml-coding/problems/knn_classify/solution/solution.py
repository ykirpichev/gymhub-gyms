import numpy as np
from numpy.typing import NDArray


def solve(
    X_train: list[list[float]],
    y_train: list[int],
    X_test: list[list[float]],
    k: int,
) -> NDArray[np.int64]:
    A = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.intp)  # np.bincount takes intp (int32 in a browser's 32-bit Python)
    B = np.asarray(X_test, dtype=np.float64)
    if not 1 <= k <= len(A):
        raise ValueError("k must be between 1 and the number of training points")
    # Squared distances, M x N, without an M x N x D intermediate.
    d2 = (B ** 2).sum(axis=1)[:, None] + (A ** 2).sum(axis=1)[None, :] - 2.0 * B @ A.T
    # A stable sort keeps the lower training index first among equal distances.
    nearest = np.argsort(d2, axis=1, kind="stable")[:, :k]
    votes = y[nearest]
    n_labels = int(y.max()) + 1
    # argmax over the counts returns the smallest label among those with the most votes.
    return np.array([np.bincount(row, minlength=n_labels).argmax() for row in votes], dtype=np.int64)
