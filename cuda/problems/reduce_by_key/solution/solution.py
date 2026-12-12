def solve(keys: list[int], values: list[int], sort_first: bool) -> list[list[int]]:
    if sort_first:
        order = sorted(range(len(keys)), key=lambda i: keys[i])
        keys = [keys[i] for i in order]
        values = [values[i] for i in order]
    out_keys, out_sums = [], []
    for k, v in zip(keys, values):
        if out_keys and out_keys[-1] == k:
            out_sums[-1] += v
        else:
            out_keys.append(k)
            out_sums.append(v)
    return [out_keys, out_sums]
