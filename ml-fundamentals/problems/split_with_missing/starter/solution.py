def solve(
    X: list[list[float | None]],
    g: list[float],
    h: list[float],
    lam: float,
    gamma: float,
    min_child: float,
) -> list[int | float | bool] | None:
    """Return [feature, threshold, missing_left, gain] or None."""
    raise NotImplementedError
