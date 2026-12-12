import math
from collections import Counter


def solve(
    train_docs: list[list[str]],
    train_labels: list[str],
    test_docs: list[list[str]],
    alpha: float,
) -> tuple[list[str], list[list[float]]]:
    """Return (predictions, scores) from multinomial Naive Bayes with add-alpha smoothing."""
    raise NotImplementedError
