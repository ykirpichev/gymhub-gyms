import math


def solve(rps, prompt, output, prefill_tps, decode_tps, headroom):
    pre = math.ceil(rps * prompt / (prefill_tps * headroom))
    dec = math.ceil(rps * output / (decode_tps * headroom))
    return [pre, dec, pre + dec]
