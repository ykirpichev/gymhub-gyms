def solve(
    overflow: list[bool],
    init_scale: float,
    growth_factor: float,
    backoff_factor: float,
    growth_interval: int,
) -> list[list[float] | list[int] | float]:
    """Return [scales used per step, indices of skipped steps, final scale]."""
    raise NotImplementedError
