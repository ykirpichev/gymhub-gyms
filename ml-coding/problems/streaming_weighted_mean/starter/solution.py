class StreamingWeightedMean:
    def __init__(self) -> None:
        """Empty aggregator. result() is None until the total weight is positive."""
        raise NotImplementedError

    def update(self, values: list[float], weights: list[float]) -> None:
        """Add one batch. Raise ValueError on a negative weight or a length mismatch."""
        raise NotImplementedError

    def merge(self, other: "StreamingWeightedMean") -> None:
        """Add other's count, weight sum and weighted sum into this aggregator."""
        raise NotImplementedError

    def result(self) -> float | None:
        """The weighted mean, or None when the total weight is 0."""
        raise NotImplementedError
