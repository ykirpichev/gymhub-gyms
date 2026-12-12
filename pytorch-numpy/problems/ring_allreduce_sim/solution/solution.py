def solve(data: list[list[float]], steps: int) -> list[list[float]]:
    p = len(data)
    buf = [[float(v) for v in row] for row in data]
    if p == 0:
        return buf
    c = len(buf[0]) // p
    for s in range(steps):
        sends = []
        for r in range(p):
            k = (r - s) % p if s < p - 1 else (r + 1 - (s - (p - 1))) % p
            sends.append(((r + 1) % p, k, buf[r][k * c:(k + 1) * c]))
        for dst, k, values in sends:
            for j, v in enumerate(values):
                if s < p - 1:
                    buf[dst][k * c + j] += v
                else:
                    buf[dst][k * c + j] = v
    return buf
