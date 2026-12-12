def solve(
    draft: list[int],
    p: list[list[float]],
    q: list[list[float]],
    u: list[float],
    r: float,
) -> list[int]:
    def sample(f):
        total = 0.0
        for j, x in enumerate(f):
            total += x
            if total > r:
                return j
        return len(f) - 1

    out = []
    for i, x in enumerate(draft):
        if u[i] < q[i][x] / p[i][x]:
            out.append(x)
            continue
        res = [max(0.0, a - b) for a, b in zip(q[i], p[i])]
        z = sum(res)
        out.append(sample([v / z for v in res]))
        return out
    out.append(sample(q[len(draft)]))
    return out
