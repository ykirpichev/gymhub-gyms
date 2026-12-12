def solve(history: list[list[int | str]]) -> bool:
    ops = [tuple(op) for op in history]
    n = len(ops)
    full = (1 << n) - 1
    seen = set()

    def search(done, value):
        if done == full:
            return True
        if (done, value) in seen:
            return False
        seen.add((done, value))
        rest = [i for i in range(n) if not done >> i & 1]
        first_end = min(ops[i][4] for i in rest)
        for i in rest:
            _, kind, v, start, _ = ops[i]
            if start > first_end:
                continue
            if kind == "write":
                if search(done | 1 << i, v):
                    return True
            elif v == value and search(done | 1 << i, value):
                return True
        return False

    return search(0, 0)
