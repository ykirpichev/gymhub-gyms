def solve(
    overflow: list[bool],
    init_scale: float,
    growth_factor: float,
    backoff_factor: float,
    growth_interval: int,
) -> list[list[float] | list[int] | float]:
    scale = float(init_scale)
    good = 0
    scales, skipped = [], []
    for i, bad in enumerate(overflow):
        scales.append(scale)
        if bad:
            skipped.append(i)
            scale *= backoff_factor
            good = 0
        else:
            good += 1
            if good == growth_interval:
                scale *= growth_factor
                good = 0
    return [scales, skipped, scale]
