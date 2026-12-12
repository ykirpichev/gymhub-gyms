def solve(
    sizes_mb: list[float],
    ready_ms: list[float],
    cap_mb: float,
    mb_per_ms: float,
) -> list[float | list[list[int]]]:
    """Return [buckets, finish time of the last all-reduce, exposed communication time]."""
    raise NotImplementedError
