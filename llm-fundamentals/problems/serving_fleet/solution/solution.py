import math


def solve(
    rps: float,
    prompt: int,
    output: int,
    prefill_tps: float,
    decode_tps: float,
    headroom: float,
) -> list[int]:
    pre = math.ceil(rps * prompt / (prefill_tps * headroom))
    dec = math.ceil(rps * output / (decode_tps * headroom))
    return [pre, dec, pre + dec]
