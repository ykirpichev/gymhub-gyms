def solve(n_params: float, gpus: int, stage: int) -> float:
    w, g, o = 2.0, 2.0, 12.0
    if stage >= 1:
        o /= gpus
    if stage >= 2:
        g /= gpus
    if stage >= 3:
        w /= gpus
    return n_params * (w + g + o) / 1e9
