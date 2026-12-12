def solve(n: int, nbytes: int, ops: list[str]) -> list[int]:
    size = n
    eager_kernels = eager_bytes = 0
    for op in ops:
        if op == "pointwise":
            eager_kernels += 1
            eager_bytes += 2 * size * nbytes
        elif op == "reduce":
            eager_kernels += 1
            eager_bytes += size * nbytes + nbytes
            size = 1
    groups: list[list[str]] = []
    current: list[str] = []
    for op in ops:
        if op == "break":
            if current:
                groups.append(current)
            current = []
        else:
            current.append(op)
    if current:
        groups.append(current)
    size = n
    fused_bytes = 0
    for group in groups:
        fused_bytes += size * nbytes
        for op in group:
            if op == "reduce":
                size = 1
        fused_bytes += size * nbytes
    return [eager_kernels, eager_bytes, len(groups), fused_bytes]
